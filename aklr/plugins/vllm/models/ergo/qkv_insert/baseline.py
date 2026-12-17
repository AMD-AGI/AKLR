# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM's Ergo path runs for the same rows (models/ergo/amd, route attn_qkv_fused): amd_kernels' one launch
writing q, k and v side by side into a [rows, 1280] output and K / V into the cache; on a global layer the verify
attention then copies the query out of it (AiterFlashAttentionImpl.akr_decode: q.contiguous()). The image of Ergo
ships amd_kernels; AKLR's CI image has none."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["ErgoQkvInsertBaseline"]


class ErgoQkvInsertBaseline(OpBaseline):
    def baseline(
        self,
        *,
        x,
        weight,
        positions,
        slots,
        cos_sin_cache,
        q_norm_weight,
        k_norm_weight,
        eps,
        kv_cache,
        k_scale,
        v_scale,
        storage="row_major",
        q=None,
    ):
        """amd_kernels' launch on the call (weight packed as vLLM holds it), then the global layer's copy."""
        from amd_kernels.attention import bf16_qkv_norm_rope_insert

        q_cols = q_norm_weight.shape[0] * (weight.shape[0] // q_norm_weight.shape[0] - 2)
        out = x.new_empty((x.shape[0], weight.shape[0]))
        # vLLM's _split_kv_cache: the (blocks, block_size, heads, head_dim) k and v halves of the cache's rows
        key_cache, value_cache = kv_cache.transpose(1, 2).split(kv_cache.shape[-1] // 2, dim=-1)
        bf16_qkv_norm_rope_insert(
            x,
            weight,
            out,
            positions,
            slots,
            cos_sin_cache,
            q_norm_weight,
            k_norm_weight,
            eps,
            key_cache,
            value_cache,
            k_scale,
            v_scale,
            sliding=cos_sin_cache is not None,
        )
        query = out[:, :q_cols]
        return {"q": query if cos_sin_cache is not None else query.contiguous()}
