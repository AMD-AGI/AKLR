# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs for the stretch (``ROCMAiterMLASparseImpl.forward_mqa``'s DCP branch of a step with
prefills), call for call: ``triton_filter_and_convert_dcp_index`` writes each row's KV rows on this rank (-1 for the
positions it does not hold, padding included), a uniform row pointer of topk entries a row, then aiter's sparse MLA
(``rocm_aiter_ops.triton_sparse_mla_fwd``, ``has_invalid``, ``return_lse``) over the 656-byte fp8_ds_mla records.

vLLM hands aiter its KV cache as one record a row: the latent's 512 fp8 bytes, its four float32 scales, the rope's 64
bf16 values. The op takes the three parts as views; the baseline packs them into one such buffer once a pool (the last
pool seen, by the tensors' identity: not in a timed call)."""

import weakref

import torch

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_sparse_mla.reference import KV_LORA_RANK, QK_ROPE_HEAD_DIM

__all__ = ["RECORD_BYTES", "KimiK3VllmDsaSparseMlaBaseline"]

RECORD_BYTES = KV_LORA_RANK + 4 * (KV_LORA_RANK // 128) + 2 * QK_ROPE_HEAD_DIM  # 656
_SCALE_OFFSET, _ROPE_OFFSET = KV_LORA_RANK, KV_LORA_RANK + 4 * (KV_LORA_RANK // 128)
# the packed copy of the last pool handed over in three buffers: weak references to them, and the copy
_PACKED: list = []


def _records(kv_latent, kv_scale, kv_rope):
    """The [n_rows, 656] uint8 records of the three parts, packed once a pool."""
    parts = (kv_latent, kv_scale, kv_rope)
    if not _PACKED or any(ref() is not t for ref, t in zip(_PACKED[0], parts, strict=True)):
        n_rows = kv_latent.shape[0]
        packed = torch.empty((n_rows, RECORD_BYTES), dtype=torch.uint8, device=kv_latent.device)
        packed[:, :_SCALE_OFFSET] = kv_latent.view(torch.uint8)
        packed[:, _SCALE_OFFSET:_ROPE_OFFSET] = kv_scale.contiguous().view(torch.uint8).view(n_rows, -1)
        packed[:, _ROPE_OFFSET:] = kv_rope.contiguous().view(torch.uint8).view(n_rows, -1)
        _PACKED[:] = [tuple(weakref.ref(t) for t in parts), packed]
    return _PACKED[1]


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
