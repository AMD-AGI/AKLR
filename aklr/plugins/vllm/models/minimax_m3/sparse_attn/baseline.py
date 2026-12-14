# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What vLLM 0.34.0 and 0.35.0 run on ROCm: its block-sparse GQA prefill kernel (``models/minimax_m3/amd/ops/sparse_attn.py``),
one launch per call with gfx950's launch configuration (copied in ``_triton``, so the baseline runs without vLLM)."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MinimaxM3SparseAttnBaseline"]


class MinimaxM3SparseAttnBaseline(OpBaseline):
    def baseline(
        self, *, q, kv_cache, topk_indices, block_table, cu_seqlens, seq_lens, k_scale, v_scale, sm_scale,
        max_query_len, output=None,
    ):  # fmt: skip
        """vLLM's kernel on the call's tensors. vLLM's metadata also holds each sequence's prefix (its
        context_lens), seq_lens less the query length: made here, one elementwise launch."""
        import torch

        from aklr.plugins.vllm.models.minimax_m3.sparse_attn._triton import minimax_m3_sparse_attn

        prefix_lens = seq_lens - cu_seqlens.diff()
        if output is None:
            output = torch.empty_like(q)
        minimax_m3_sparse_attn(
            q,
            kv_cache,
            topk_indices,
            block_table,
            cu_seqlens,
            seq_lens,
            prefix_lens,
            int(max_query_len),
            kv_cache.shape[1],
            float(sm_scale),
            output,
            k_scale=k_scale,
            v_scale=v_scale,
        )
        return {"output": output}
