# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What vLLM 0.34.0 and 0.35.0 run on ROCm: its indexer's prefill block-score kernel (``minimax_m3_index_score``,
``models/minimax_m3/amd/ops/index_topk.py``), one launch (copied in ``_triton``, so the baseline runs without
vLLM)."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MinimaxM3IndexScoreBaseline"]


class MinimaxM3IndexScoreBaseline(OpBaseline):
    def baseline(self, *, q, index_cache, block_table, cu_seqlens, seq_lens, max_query_len, score=None):
        """vLLM's launcher on the call's tensors: it allocates the score and writes each row's blocks up to its
        last, leaving the rest as allocated. vLLM's metadata also holds each sequence's prefix (its context_lens),
        seq_lens less the query length: made here, one elementwise launch; max_seq_len, which sizes vLLM's score,
        is the one score_blocks rounds up, and vLLM's score rows, padded to 16 blocks, are read to score_blocks."""
        from aklr.plugins.vllm.models.minimax_m3.index_score._triton import minimax_m3_index_score

        prefix_lens = seq_lens - cu_seqlens.diff()
        score_blocks = (
            score.shape[-1] if score is not None else -(-int(seq_lens.max()) // index_cache.shape[1])
        )
        max_seq_len = score_blocks * index_cache.shape[1]
        scored = minimax_m3_index_score(
            q,
            index_cache,
            block_table,
            cu_seqlens,
            seq_lens,
            prefix_lens,
            int(max_query_len),
            max_seq_len,
            q.shape[1],
        )
        return {"score": scored[..., :score_blocks]}
