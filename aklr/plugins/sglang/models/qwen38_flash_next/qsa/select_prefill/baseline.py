# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace

import torch

from aklr.core.operator import Baseline


class Qwen38QsaSelectPrefillBaseline(Baseline):
    """QSAIndexer.select_prefill_tokens: TileLang's scores, fast_topk and the blocks' expansion, for as many
    rows at a time as 128 MB of scores hold.
    """

    def run(
        self,
        q: torch.Tensor,
        compressed_keys: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        query_positions: torch.Tensor,
        sequence_lengths_for_rows: torch.Tensor,
        max_row_keys: int,
        token_topk: int,
        compress_ratio: int,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

        # what the method reads of the indexer, which is built from a server's settings
        indexer = SimpleNamespace(
            token_topk=token_topk, compress_ratio=compress_ratio, block_topk=token_topk // compress_ratio
        )
        return QSAIndexer.select_prefill_tokens(
            indexer,
            q,
            compressed_keys,
            row_starts,
            row_ends,
            query_positions,
            sequence_lengths_for_rows,
            max_row_keys=max_row_keys,
        )
