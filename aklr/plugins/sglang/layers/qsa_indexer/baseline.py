# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.23 runs: QSAIndexer.select_decode_tokens (TileLang paged MQA logits into a [rows, max_model_len]
fp32 buffer, the JIT fast_topk 512, and when not deferred the Triton block expansion) and select_prefill_tokens
(the request-relative TileLang logits a row chunk at a time, fast_topk 512 and the expansion per chunk), each called
on a stand-in for the indexer with Qwen3.8's selection sizes."""

from types import SimpleNamespace

from aklr.core.contract.baseline import OpBaseline

__all__ = ["QsaIndexerDecodeTopkBaseline", "QsaIndexerPrefillTopkBaseline"]

# what select_*_tokens reads of the indexer: indexer_budget 2048, indexer_compress_ratio 4
_INDEXER = SimpleNamespace(token_topk=2048, compress_ratio=4, block_topk=512)


def _indexer(q, n_index_heads):
    if q.shape[1] != n_index_heads and q.shape[1] != (n_index_heads + 7) // 8 * 8:
        raise NotImplementedError(
            "sglang passes q with the index heads, padded to a multiple of 8 for decode"
        )
    return _INDEXER


class QsaIndexerDecodeTopkBaseline(OpBaseline):
    def baseline(self, *, q, k_cache, page_table, lengths, positions, seq_lens, n_index_heads, out):
        """select_decode_tokens with max_model_len the page table's span, deferring the expansion for a 512-wide
        out."""
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

        result = QSAIndexer.select_decode_tokens(
            _indexer(q, n_index_heads),
            q,
            k_cache,
            page_table,
            lengths,
            page_table.shape[1] * k_cache.shape[1],
            positions,
            seq_lens,
            defer_expansion=out.shape[1] == _INDEXER.block_topk,
        )
        return {"out": result}


class QsaIndexerPrefillTopkBaseline(OpBaseline):
    def baseline(
        self, *, q, keys, row_starts, row_ends, positions, seq_lens, max_row_keys, n_index_heads, out
    ):
        """select_prefill_tokens with sglang's max_row_keys, which sglang takes as its longest request's key count:
        its logits hold max_row_keys keys a row, so it is run only where no row has more."""
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

        result = QSAIndexer.select_prefill_tokens(
            _indexer(q, n_index_heads),
            q,
            keys,
            row_starts,
            row_ends,
            positions,
            seq_lens,
            max_row_keys=int(max_row_keys),
        )
        return {"out": result}
