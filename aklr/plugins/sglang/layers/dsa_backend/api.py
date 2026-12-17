# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.dsa_backend.contract import (
    DSA_KV_STORE_FP8,
    DSA_SPARSE_MLA_DECODE,
    DSA_SPARSE_MLA_PREFILL,
    DSA_TOPK_TRANSFORM,
)

__all__ = [
    "dcp_size",
    "dsa_kv_store_fp8",
    "dsa_sparse_mla_decode",
    "dsa_sparse_mla_prefill",
    "dsa_topk_transform",
]

# sglang's short-sequence path in triton_sparse_mla_fwd
_SGLANG_SHORT_TOPK = 512


@api(DSA_SPARSE_MLA_DECODE)
def dsa_sparse_mla_decode(q, kv_cache, topk_indices, sm_scale, native="triton"): ...


@api(DSA_SPARSE_MLA_PREFILL)
def dsa_sparse_mla_prefill(q, kv_cache, topk_indices, sm_scale, native="triton"): ...


@api(DSA_TOPK_TRANSFORM)
def dsa_topk_transform(score, lengths, page_table_size_1, cu_seqlens_q, out_page_indices): ...


# _forward_triton_decode, not forward_decode: sglang still picks the DSA decode
# implementation (triton, HIP's default), and this is the one the baseline measures.
@sglang_route(
    "sglang.srt.layers.attention.dsa_backend.DeepseekSparseAttnBackend._forward_triton_decode",
    versions=("0.5.23", "1.0.0"),
)
def _forward_triton_decode(self, q_nope, q_rope, kv_cache, v_head_dim, page_table_1, sm_scale):
    """The decode's attention as one op call on the whole q, returned as sglang returns it,
    [tokens, heads, v_head_dim]; v_head_dim is q_nope's width, as sglang's kernel asserts."""
    q = _whole_query(q_nope, q_rope)
    # speculative decoding's draft steps are decodes too, a query per sequence over its own
    # top-k; a decode context parallel rank holds every dcp_size-th slot under global indices
    if q is None or dcp_size(self) > 1:
        return FallbackReason.OUT_OF_CONTRACT
    return dsa_sparse_mla_decode(
        q=q,
        kv_cache=kv_cache.view(-1, kv_cache.shape[-1]),
        topk_indices=page_table_1,
        sm_scale=sm_scale,
    )


# HIP's DSA top-k: sglang turns the v2 paged top-k off there for DSA models
@sglang_route("sgl_kernel.top_k.fast_topk_transform_fused", versions=("0.5.22", "0.5.23", "1.0.0"))
def _fast_topk_transform_fused(score, lengths, page_table_size_1, cu_seqlens_q, topk, row_starts=None):
    """The DSA indexer's paged top-k as one op call, into the [rows, topk] int32 tensor
    sgl_kernel allocates; a ragged row_starts stays on sgl_kernel."""
    import torch

    if row_starts is not None:
        return FallbackReason.OUT_OF_CONTRACT
    return dsa_topk_transform(
        score=score,
        lengths=lengths,
        page_table_size_1=page_table_size_1,
        cu_seqlens_q=cu_seqlens_q,
        out_page_indices=score.new_empty((score.shape[0], topk), dtype=torch.int32),
    )


# HIP's DSA prefill, and with speculative decoding its target_verify and draft_extend_v2;
# forward_extend imports it at each call.
@sglang_route(
    "sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd",
    versions=("1.0.0",),
)
def _triton_sparse_mla_fwd(
    q_nope,
    q_rope,
    kv,
    indices,
    sm_scale,
    d_v=512,
    topk_length=None,
    max_topk_length=None,
    return_lse=False,
    bf16_dot=False,
):
    """New sequences' prefill as one op call; any other call as sparse_mla_verify's, a query per
    token over that token's own top-k. A call for the LSE too (the DCP Triton extend's) or for
    dots in bf16 on a raw fp8 pool stays on sglang."""
    import torch
    from sglang.srt.runtime_context import get_spec

    if return_lse or bf16_dot:
        return FallbackReason.OUT_OF_CONTRACT
    q = _whole_query(q_nope, q_rope)
    if q is None or d_v != q_nope.shape[-1] or topk_length is not None:
        return FallbackReason.OUT_OF_CONTRACT
    if (
        get_spec().speculative_algorithm is None
        and (max_topk_length is None or max_topk_length > _SGLANG_SHORT_TOPK)
        and not torch.cuda.is_current_stream_capturing()
        and _is_new_sequences(q.shape[0])
    ):
        output = dsa_sparse_mla_prefill(
            q=q,
            kv_cache=kv.view(-1, kv.shape[-1]),
            topk_indices=indices.squeeze(1),
            sm_scale=sm_scale,
        )
        if not isinstance(output, FallbackReason):
            return output.unsqueeze(0)
    from aklr.plugins.sglang.layers.sparse_mla.api import triton_sparse_mla_verify

    return triton_sparse_mla_verify(q, kv, indices, sm_scale, max_topk_length)


def dcp_size(backend):
    """The DSA backend's decode context parallel ranks: its dcp_size, or attn_dcp_size, as sglang
    0.5.23.dev20261120 names it; 1 for a backend with neither."""
    for name in ("dcp_size", "attn_dcp_size"):
        size = getattr(backend, name, None)
        if size is not None:
            return size
    return 1


def _is_new_sequences(tokens):
    """Whether this forward's sequences have no cached prefix (host lengths, no device sync)."""
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
    from sglang.srt.model_executor.forward_context import get_attn_backend, has_forward_context

    if not has_forward_context():
        return False
    backend = get_attn_backend()
    if not isinstance(backend, DeepseekSparseAttnBackend):
        return False
    metadata = backend.forward_metadata
    return metadata.seq_lens_sum == sum(metadata.dsa_extend_seq_lens_list) == tokens


def _whole_query(q_nope, q_rope):
    """The [tokens, heads, latent + rope] q whose two views forward_decode passes; None for two
    tensors apart."""
    tokens, heads, latent = q_nope.shape
    width = latent + q_rope.shape[-1]
    if not (
        q_rope.dtype == q_nope.dtype
        and q_rope.shape[:2] == q_nope.shape[:2]
        and q_nope.stride() == q_rope.stride() == (heads * width, width, 1)
        and q_rope.untyped_storage().data_ptr() == q_nope.untyped_storage().data_ptr()
        and q_rope.storage_offset() == q_nope.storage_offset() + latent
    ):
        return None
    return q_nope.as_strided((tokens, heads, width), q_nope.stride())


@api(DSA_KV_STORE_FP8)
def dsa_kv_store_fp8(
    k_nope, k_rope, loc, kv_buffer, cp_world_size=8, storage="row_major", rank=0, no_values=None
): ...


@sglang_route("sglang.srt.mem_cache.memory_pool.MLATokenToKVPool._write_mla_kv_buffer", versions=("1.0.0",))
def _write_mla_kv_buffer(self, dst_buffer, loc, cache_k_nope, cache_k_rope):
    """_write_mla_kv_buffer's fp8_ds_mla branch with power-of-two scales (Kimi-K3.1) as the op: the quantization
    and the scatter at this rank's rows in one call. The raw FP8 layout, the cast-on-store and the bf16 layouts,
    scales that are not powers of two, and any other shapes stay with sglang."""
    import torch
    from sglang.srt.runtime_context import get_parallel

    from aklr.plugins.sglang.layers.dsa_backend.reference import KV_ROW_BYTES

    if not (
        self.dsa_kv_cache_store_fp8
        and self.kv_scale_ue8m0
        and isinstance(cache_k_rope, torch.Tensor)
        and dst_buffer.element_size() == 1
        and dst_buffer.is_contiguous()
        and dst_buffer.shape[-1] == KV_ROW_BYTES
    ):
        return FallbackReason.OUT_OF_CONTRACT
    n_tokens = loc.shape[0]
    k_nope, k_rope = (_token_rows(t, n_tokens) for t in (cache_k_nope, cache_k_rope))
    if k_nope is None or k_rope is None:
        return FallbackReason.OUT_OF_CONTRACT
    # as _scatter_mla_rows picks its kernel's owner rule
    world = self._write_loc_dcp_span
    rank = get_parallel().attn_dcp_rank if world > 1 else 0
    out = dsa_kv_store_fp8(
        k_nope=k_nope,
        k_rope=k_rope,
        loc=loc,
        kv_buffer=dst_buffer.view(torch.uint8).reshape(-1, KV_ROW_BYTES),
        cp_world_size=world,
        # rows any distance apart, the one layout a kernel serves (dense rows are such rows too)
        storage="strided_rows",
        rank=rank,
    )
    # _write_mla_kv_buffer returns nothing
    return out if isinstance(out, FallbackReason) else None


def _token_rows(t, n_tokens):
    """t as [tokens, 1, width], a view whose rows are any distance apart: sglang passes [tokens, width] or
    [tokens, 1, width], columns of a wider projection; None for other shapes."""
    if t.dim() == 3 and t.shape[:2] == (n_tokens, 1):
        t = t[:, 0]
    if t.dim() == 2 and t.shape[0] == n_tokens:
        return t.unsqueeze(1)
    return None
