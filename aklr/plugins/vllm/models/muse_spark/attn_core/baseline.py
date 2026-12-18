# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.34.0 runs on gfx950 between MuseSparkAttention's QKV projection and its output gate: its
fused QK-norm + RoPE + KV-cache insert (``vllm._custom_ops``, one launch, on ``qkv`` and the layer's cache as
they are), then aiter's Triton unified_attention as the ROCM_AITER_FA backend calls it for a multi-token
decode (two launches) on the query columns of ``qkv`` and the two halves of the cache."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MuseSparkAttnCoreBaseline"]


class MuseSparkAttnCoreBaseline(OpBaseline):
    def baseline(
        self,
        *,
        qkv,
        kv_cache,
        cu_seqlens_q,
        seqused_k,
        block_table,
        slot_mapping,
        positions,
        cos_sin,
        softmax_scale,
        max_seqlen_q,
        window_size=(-1, -1),
        rope=True,
        eps=1e-5,
        out_dtype=None,
        out=None,
    ):
        """vLLM's two calls, no copy between them: its op rewrites the q and k columns of ``qkv`` in place
        (the contract's op does not: nothing reads them after the attention) and writes ``kv_cache``; the
        attention reads the block table's width as max_seqlen_k, what vLLM passes when it captures a CUDA
        graph (its max_model_len)."""
        from aiter.ops.triton.attention.unified_attention import unified_attention
        from vllm import _custom_ops as ops

        rows = qkv.shape[0]
        n_kv_heads, block_size, head_dim = kv_cache.shape[1], kv_cache.shape[2], kv_cache.shape[3] // 2
        n_heads = (qkv.shape[1] // head_dim - 2 * n_kv_heads) // 2
        ops.fused_muse_spark_qknorm_rope_kv_insert(
            qkv,
            positions,
            n_heads,
            n_kv_heads,
            head_dim,
            eps,
            cos_sin_cache=cos_sin if rope else None,
            rotary_dim=head_dim if rope else 0,
            slot_mapping=slot_mapping,
            kv_cache=kv_cache,
            block_size=block_size,
            kv_cache_dtype="auto",
        )
        # ROCM_AITER_FA's _split_kv_cache: blocks, block size, kv heads, head_dim, each half a view
        key_cache, value_cache = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
        if out is None:
            out = torch.empty((rows, n_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
        unified_attention(
            qkv[:, : n_heads * head_dim].view(rows, n_heads, head_dim),
            key_cache,
            value_cache,
            out,
            cu_seqlens_q,
            max_seqlen_q,
            seqused_k,
            block_table.shape[1] * block_size,
            softmax_scale,
            True,
            window_size,
            block_table,
            0.0,
            None,
            None,
            None,
        )
        return {"out": out}
