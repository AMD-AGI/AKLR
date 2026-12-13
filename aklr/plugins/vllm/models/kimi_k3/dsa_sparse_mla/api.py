# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA sparse MLA's api and its vLLM route.

vLLM 0.35.0's sparse MLA under decode context parallelism (``ROCMAiterMLASparseImpl.forward_mqa``) takes a step with
prefills (Kimi-K3.1's mixed steps: a prefill chunk beside the decode rows) as two launches over every row of the
step: ``triton_filter_and_convert_dcp_index``, then aiter's sparse MLA over all topk entries of every row, the ones
another rank holds masked. The route takes the stretch to the op, which reads only this rank's KV rows. Decode-only
steps (the merged scores' path), steps without DCP and every call the contract does not state stay vLLM's."""

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.kimi_k3.dsa_sparse_mla.baseline import RECORD_BYTES
from aklr.plugins.vllm.models.kimi_k3.dsa_sparse_mla.contract import KIMI_K3_VLLM_DSA_SPARSE_MLA
from aklr.plugins.vllm.models.kimi_k3.dsa_sparse_mla.reference import KV_LORA_RANK, QK_ROPE_HEAD_DIM

__all__ = ["HEADS", "kimi_k3_vllm_dsa_sparse_mla"]

_LOGGER = logging.getLogger(__name__)
_SPARSE = "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse"
_SEEN: set[str] = set()
_QK = KV_LORA_RANK + QK_ROPE_HEAD_DIM
HEADS = 96  # Kimi-K3.1-Pro's query heads: 12 a rank of the TP group, every rank's after the DCP query gather
# the record's parts in its float32 and bf16 words
_SCALE_WORDS = slice(KV_LORA_RANK // 4, KV_LORA_RANK // 4 + KV_LORA_RANK // 128)
_ROPE_WORDS = slice((RECORD_BYTES - 2 * QK_ROPE_HEAD_DIM) // 2, RECORD_BYTES // 2)


@api(KIMI_K3_VLLM_DSA_SPARSE_MLA)
def kimi_k3_vllm_dsa_sparse_mla(
    q,
    kv_latent,
    kv_scale,
    kv_rope,
    topk_indices,
    req_id,
    block_table,
    dcp_size=8,
    cp_interleave=1,
    storage="row_major",
    dcp_rank=0,
    block_size=1024,
    block_stride=8192,
    sm_scale=0.07216878235340118,
    out=None,
    lse=None,
): ...


def _once(message: str) -> None:
    """Log each distinct reason or shape once per process."""
    if message not in _SEEN:
        _SEEN.add(message)
        _LOGGER.warning("aklr DSA sparse MLA route: %s", message)


def _is_k31(self, q, kv_cache, attn_metadata) -> bool:
    """Whether the call is Kimi-K3.1's DSA under DCP in a step with prefills: DCP, fp8_ds_mla, no sinks, the
    latent 512 and the rope 64, a bf16 query of the 96 gathered heads, a step with prefills and no ShardQ. Reads
    attributes and shapes only."""
    return (
        getattr(self, "dcp_world_size", 1) > 1
        and getattr(self, "kv_cache_dtype", None) == "fp8_ds_mla"
        and getattr(self, "sinks", None) is None
        and getattr(self, "kv_lora_rank", None) == KV_LORA_RANK
        and getattr(self, "qk_rope_head_dim", None) == QK_ROPE_HEAD_DIM
        and torch.is_tensor(q)
        and q.dim() == 3
        and q.dtype == torch.bfloat16
        and tuple(q.shape[1:]) == (HEADS, _QK)
        and getattr(attn_metadata, "num_prefills", 0) > 0
        and getattr(attn_metadata, "shardq", None) is None
        and torch.is_tensor(kv_cache)
    )


def _unserved(self, q, kv_cache, attn_metadata) -> str | None:
    """Why a Kimi-K3.1 call is outside the contract as vLLM holds its tensors, else None. Reads attributes, shapes,
    strides and addresses only."""
    topk = self.topk_indices_buffer
    table = attn_metadata.block_table
    checks = (
        ("output dtype", attn_metadata.attn_out_dtype != torch.bfloat16),
        ("query rows", q.stride(2) != 1 or q.stride(1) != _QK),
        (
            "KV records",
            kv_cache.dim() != 3
            or kv_cache.element_size() != 1
            or tuple(kv_cache.stride()[1:]) != (RECORD_BYTES, 1)
            or kv_cache.shape[2] != RECORD_BYTES
            or kv_cache.stride(0) % RECORD_BYTES
            or kv_cache.data_ptr() % 16,
        ),
        (
            "top-k buffer",
            topk is None
            or topk.dtype != torch.int32
            or topk.dim() != 2
            or topk.shape[0] < q.shape[0]
            or topk.shape[1] != attn_metadata.topk_tokens
            or not topk.is_contiguous(),
        ),
        ("block table", table.dtype != torch.int32 or not table.is_contiguous()),
    )
    failed = [name for name, bad in checks if bad]
    return f"out of contract ({', '.join(failed)})" if failed else None


def _record_parts(kv_cache, block_size):
    """(latent, scales, rope, block_stride): views of vLLM's fp8_ds_mla pool [blocks, block_size, 656] as rows,
    block b's row j at b * block_stride + j (vLLM's flat_kv_row_view), no copy."""
    block_stride = kv_cache.stride(0) // RECORD_BYTES
    n_rows = (kv_cache.shape[0] - 1) * block_stride + block_size
    rows = kv_cache.view(torch.uint8).as_strided((n_rows, RECORD_BYTES), (RECORD_BYTES, 1))
    latent = rows[:, :KV_LORA_RANK].view(torch.float8_e4m3fn)
    scales = rows.view(torch.float32)[:, _SCALE_WORDS]
    rope = rows.view(torch.bfloat16)[:, _ROPE_WORDS]
    return latent, scales, rope, block_stride


@vllm_route(
    "vllm.model_executor.layers.attention.mla_attention.MLAAttention.forward_impl",
    f"{_SPARSE}.ROCMAiterMLASparseImpl.forward_mqa",
    versions=("0.35.0",),
)
def _forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
    """vLLM's sparse MLA of Kimi-K3.1's steps with prefills under DCP: the op in place of the DCP index filter and
    aiter's sparse MLA, returning what vLLM's does, (out [rows, 96, 512], lse [rows, 96]). Every condition is
    checked before anything is made: any other call (another model's heads or cache, a decode-only step, no DCP)
    goes back to vLLM with no tensor allocated, and the op allocates its outputs only when it serves."""
    if not _is_k31(self, q, kv_c_and_k_pe_cache, attn_metadata):
        return FallbackReason.OUT_OF_CONTRACT
    reason = _unserved(self, q, kv_c_and_k_pe_cache, attn_metadata)
    if reason is not None:
        _once(reason)
        return FallbackReason.OUT_OF_CONTRACT
    latent, scales, rope, block_stride = _record_parts(kv_c_and_k_pe_cache, attn_metadata.block_size)
    n_tokens = q.shape[0]
    result = kimi_k3_vllm_dsa_sparse_mla(
        q,
        latent,
        scales,
        rope,
        self.topk_indices_buffer[:n_tokens],
        attn_metadata.req_id_per_token[:n_tokens],
        attn_metadata.block_table,
        dcp_size=self.dcp_world_size,
        cp_interleave=attn_metadata.cp_kv_cache_interleave_size,
        storage="strided_rows",
        dcp_rank=self.dcp_rank,
        block_size=attn_metadata.block_size,
        block_stride=block_stride,
        sm_scale=self.scale,
    )
    if isinstance(result, FallbackReason):
        _once(f"{result.value}: {n_tokens} rows")
        return result
    _once(f"serves: block size {attn_metadata.block_size}, block stride {block_stride}")
    out, lse = result
    return out, lse
