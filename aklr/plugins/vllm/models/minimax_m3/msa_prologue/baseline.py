# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs for MiniMax-M3's MSA prologue on ROCm with the AITER sparse attend: one
``rocm_aiter_ops.fused_qknorm_idxrqknorm`` call with the arguments ``MiniMaxM3SparseAttention.forward`` passes (the fp8
KV cache's key and value views with their static scales, the fp8 index cache and an fp8 index query)."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MiniMaxM3MsaPrologueBaseline"]

_ROTARY_DIM = 64


class MiniMaxM3MsaPrologueBaseline(OpBaseline):
    def baseline(self, *, qkv, q_norm_weight, k_norm_weight, index_q_norm_weight, index_k_norm_weight,
                 cos_sin_cache, positions, slot_mapping, index_slot_mapping, kv_cache, index_k_cache,
                 k_scale, v_scale, eps=1e-6, q=None, index_q=None):  # fmt: skip
        """vLLM's call, its q a [rows, heads * head_dim] buffer and index_q one in the index cache's dtype."""
        import torch
        from vllm._aiter_ops import rocm_aiter_ops

        n_tokens, head_dim = qkv.shape[0], index_k_cache.shape[-1]
        heads = qkv.shape[1] // head_dim - 4
        # vLLM's views of the cache: 16-token pages, a block's values 8 pages past its keys
        pages = kv_cache.shape[0] * 2 * kv_cache.shape[2] // 16
        k_cache = kv_cache.view(pages, 1, head_dim // 16, 16, 16)
        v_cache = kv_cache.view(pages, 1, 1, head_dim, 16)[kv_cache.shape[2] // 16 :]
        if q is None:
            q = qkv.new_empty((n_tokens, heads, head_dim))
        if index_q is None:
            index_q = torch.empty((n_tokens, head_dim), dtype=index_k_cache.dtype, device=qkv.device)
        rocm_aiter_ops.fused_qknorm_idxrqknorm(
            qkv,
            q_norm_weight,
            k_norm_weight,
            cos_sin_cache,
            positions,
            heads,
            1,
            _ROTARY_DIM,
            eps,
            slot_mapping,
            k_cache,
            v_cache,
            q.view(n_tokens, heads * head_dim),
            "fp8",
            k_scale,
            v_scale,
            index_q_norm_weight,
            index_k_norm_weight,
            1,
            index_k_cache,
            index_q,
            index_slot_mapping,
        )
        return {"q": q, "index_q": index_q}
