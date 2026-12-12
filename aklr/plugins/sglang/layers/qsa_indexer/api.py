# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.qsa_indexer.contract import QSA_INDEXER_DECODE_TOPK, QSA_INDEXER_PREFILL_TOPK

__all__ = ["qsa_indexer_decode_topk", "qsa_indexer_prefill_topk"]


@api(QSA_INDEXER_DECODE_TOPK)
def qsa_indexer_decode_topk(q, k_cache, page_table, lengths, positions, seq_lens, n_index_heads, out): ...


@api(QSA_INDEXER_PREFILL_TOPK)
def qsa_indexer_prefill_topk(
    q, keys, row_starts, row_ends, positions, seq_lens, max_row_keys, n_index_heads, out
): ...


def _selects_like_qwen38(indexer):
    """The selection the ops hold: 512 blocks of four tokens (indexer_budget 2048, compress ratio 4), outside
    sglang's batch-invariant mode."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    return (
        indexer.block_topk == 512
        and indexer.compress_ratio == 4
        and indexer.token_topk == 2048
        and not is_batch_invariant_mode_enabled()
    )


@sglang_route(
    "sglang.srt.layers.attention.qsa.qsa_indexer.QSAIndexer.select_decode_tokens",
    versions=("0.5.23", "1.0.0"),
)
def _select_decode_tokens(
    self,
    q,
    compressed_cache,
    compressed_page_table,
    compressed_lengths,
    max_model_len,
    query_positions,
    sequence_lengths,
    defer_expansion=False,
):
    """Scoring, top-512 and (unless deferred) the expansion as one op call: [rows, 512] blocks when deferred, else
    [rows, 2051] tokens, as sglang returns them."""
    import torch

    if (
        not _selects_like_qwen38(self)
        or max_model_len != compressed_page_table.shape[1] * compressed_cache.shape[1]
    ):
        return FallbackReason.OUT_OF_CONTRACT
    width = self.block_topk if defer_expansion else self.token_topk + self.compress_ratio - 1
    return qsa_indexer_decode_topk(
        q=q,
        k_cache=compressed_cache,
        page_table=compressed_page_table,
        lengths=compressed_lengths,
        positions=query_positions,
        seq_lens=sequence_lengths,
        n_index_heads=self.index_n_heads,
        out=q.new_empty((q.shape[0], width), dtype=torch.int32),
    )


@sglang_route(
    "sglang.srt.layers.attention.qsa.qsa_indexer.QSAIndexer.select_prefill_tokens",
    versions=("0.5.23", "1.0.0"),
)
def _select_prefill_tokens(
    self,
    q,
    compressed_keys,
    row_starts,
    row_ends,
    query_positions,
    sequence_lengths_for_rows,
    max_row_keys=None,
):
    """Every row's scoring, top-512 and expansion as one op call, no row chunks: [rows, 2051] tokens."""
    import torch

    if not _selects_like_qwen38(self):
        return FallbackReason.OUT_OF_CONTRACT
    return qsa_indexer_prefill_topk(
        q=q,
        keys=compressed_keys,
        row_starts=row_starts,
        row_ends=row_ends,
        positions=query_positions,
        seq_lens=sequence_lengths_for_rows,
        # sglang's bound on a row's keys when it has one, else every key of the batch
        max_row_keys=int(max_row_keys) if max_row_keys else compressed_keys.shape[0],
        n_index_heads=self.index_n_heads,
        out=q.new_empty((q.shape[0], self.token_topk + self.compress_ratio - 1), dtype=torch.int32),
    )
