# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs for the stretch (``ROCMAiterMLASparseImpl.forward_mqa``'s DCP branch of a step with
prefills), call for call: ``triton_filter_and_convert_dcp_index`` writes each row's KV rows on this rank (-1 for the
positions it does not hold, padding included), a uniform row pointer of topk entries a row, then aiter's sparse MLA
(``rocm_aiter_ops.triton_sparse_mla_fwd``, ``has_invalid``, ``return_lse``) over the 656-byte fp8_ds_mla records.

vLLM hands aiter its KV cache as one record a row: the latent's 512 fp8 bytes, its four float32 scales, the rope's 64
bf16 values. The op takes the three parts as views; where they are views of one such record buffer (vLLM's) the
baseline hands that buffer over, else it packs a copy once per pool (by the tensors' identity, not in a timed
call)."""

import weakref

import torch

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_sparse_mla.reference import KV_LORA_RANK, QK_ROPE_HEAD_DIM

__all__ = ["RECORD_BYTES", "KimiK3VllmDsaSparseMlaBaseline", "records_of"]

RECORD_BYTES = KV_LORA_RANK + 4 * (KV_LORA_RANK // 128) + 2 * QK_ROPE_HEAD_DIM  # 656
_SCALE_OFFSET, _ROPE_OFFSET = KV_LORA_RANK, KV_LORA_RANK + 4 * (KV_LORA_RANK // 128)
# a packed copy of a pool the op was handed in three buffers, by the three tensors' ids, with weak references to them
# (an id is reused once a tensor is freed)
_PACKED: dict = {}


def records_of(kv_latent, kv_scale, kv_rope):
    """The [n_rows, 656] uint8 record view the three parts are views of, else None."""
    pitch = kv_latent.stride(0)
    base = kv_latent.data_ptr()
    if (
        kv_latent.element_size() != 1
        or pitch != RECORD_BYTES
        or kv_scale.stride(0) * 4 != RECORD_BYTES
        or kv_rope.stride(0) * 2 != RECORD_BYTES
        or kv_scale.data_ptr() != base + _SCALE_OFFSET
        or kv_rope.data_ptr() != base + _ROPE_OFFSET
        or kv_latent.untyped_storage().data_ptr() != kv_rope.untyped_storage().data_ptr()
    ):
        return None
    return kv_latent.view(torch.uint8).as_strided((kv_latent.shape[0], RECORD_BYTES), (RECORD_BYTES, 1))


def _records(kv_latent, kv_scale, kv_rope):
    view = records_of(kv_latent, kv_scale, kv_rope)
    if view is not None:
        return view
    key = (id(kv_latent), id(kv_scale), id(kv_rope))
    held = _PACKED.get(key)
    parts = (kv_latent, kv_scale, kv_rope)
    if held is None or any(ref() is not t for ref, t in zip(held[0], parts, strict=True)):
        n_rows = kv_latent.shape[0]
        packed = torch.empty((n_rows, RECORD_BYTES), dtype=torch.uint8, device=kv_latent.device)
        packed[:, :_SCALE_OFFSET] = kv_latent.view(torch.uint8)
        packed[:, _SCALE_OFFSET:_ROPE_OFFSET] = kv_scale.contiguous().view(torch.uint8).view(n_rows, -1)
        packed[:, _ROPE_OFFSET:] = kv_rope.contiguous().view(torch.uint8).view(n_rows, -1)
        held = _PACKED[key] = (tuple(weakref.ref(t) for t in parts), packed)
    return held[1]


class KimiK3VllmDsaSparseMlaBaseline(OpBaseline):
    def baseline(
        self,
        *,
        q,
        kv_latent,
        kv_scale,
        kv_rope,
        topk_indices,
        req_id,
        block_table,
        dcp_rank=0,
        block_size=1024,
        block_stride=8192,
        sm_scale=1.0,
        dcp_size=8,
        cp_interleave=1,
        storage="row_major",
        out=None,
        lse=None,
    ):
        try:
            from vllm._aiter_ops import rocm_aiter_ops
            from vllm.v1.attention.backends.mla.sparse_utils import triton_filter_and_convert_dcp_index
        except ImportError as e:
            raise NotImplementedError(
                "the DSA sparse MLA's baseline is vLLM 0.35.0's forward_mqa stretch"
            ) from e
        n_tokens, topk = topk_indices.shape
        records = _records(kv_latent, kv_scale, kv_rope)
        indices = triton_filter_and_convert_dcp_index(
            req_id,
            block_table,
            topk_indices,
            dcp_size,
            int(dcp_rank),
            cp_interleave,
            BLOCK_SIZE=int(block_size),
            BLOCK_STRIDE_ROWS=int(block_stride),
            NUM_TOPK_TOKENS=topk,
            compact_valid_to_front=False,
        )
        indptr = torch.arange(n_tokens + 1, dtype=torch.int32, device=q.device) * topk
        if out is None:
            out = torch.empty((n_tokens, q.shape[1], KV_LORA_RANK), dtype=torch.bfloat16, device=q.device)
        got = rocm_aiter_ops.triton_sparse_mla_fwd(
            q,
            records.unsqueeze(1),
            out,
            float(sm_scale),
            indptr,
            indices.flatten(),
            kv_lora_rank=KV_LORA_RANK,
            qk_rope_head_dim=QK_ROPE_HEAD_DIM,
            has_invalid=True,
            return_lse=True,
        )
        # aiter allocates the lse it returns, as in vLLM: a given lse buffer is not written
        return {"out": out, "lse": got}
