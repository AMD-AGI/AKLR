# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.minimax_m3.index_score.contract import MINIMAX_M3_INDEX_SCORE

__all__ = ["minimax_m3_index_score"]

_PAGE_SIZE = 128


@api(MINIMAX_M3_INDEX_SCORE)
def minimax_m3_index_score(
    q, index_cache, block_table, cu_seqlens, seq_lens, max_query_len=1, score=None
): ...


@vllm_route(
    "vllm.models.minimax_m3.common.indexer.MiniMaxM3IndexerTritonImpl.forward",
    "vllm.models.minimax_m3.common.indexer.minimax_m3_index_score",
    versions=("0.34.0", "0.35.0"),
)
@vllm_route(
    "vllm.models.minimax_m3.amd.indexer_context_parallel.MiniMaxM3IndexerTritonCPImpl.forward",
    "vllm.models.minimax_m3.amd.indexer_context_parallel.minimax_m3_index_score",
    versions=("0.34.0", "0.35.0"),
)
def _index_score(
    idx_q,
    index_kv_cache,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    max_query_len,
    max_seq_len,
    num_kv_heads,
):
    """The prefill rows' block scores, in a score tensor as vLLM allocates it: a row per index head and token, its
    blocks padded to a multiple of 16. vLLM's prefix_lens are seq_lens less the query rows (its context_lens), which
    the op reads from seq_lens."""
    if idx_q.shape[1] != num_kv_heads:
        return FallbackReason.OUT_OF_CONTRACT
    blocks = -(-max_seq_len // _PAGE_SIZE)
    score = torch.empty(
        (idx_q.shape[1], idx_q.shape[0], -(-blocks // 16) * 16), dtype=torch.float32, device=idx_q.device
    )
    scored = minimax_m3_index_score(
        idx_q, index_kv_cache, block_table, cu_seqlens_q, seq_lens, max_query_len=max_query_len, score=score
    )
    if isinstance(scored, FallbackReason):
        return scored
    return score
