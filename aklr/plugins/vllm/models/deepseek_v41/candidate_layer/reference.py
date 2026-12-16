# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in float32: deepseek_v41_mono_compress_index_layer's reference at ratio 1 (vLLM's
compressor unpooled: each live row's projection, RMSNorm, the V4 record and the index key at its own position), and
the candidate pool each row's selection publishes.

The pool is checked on the launch's own keys' scores: a row of 2048 blocks or fewer exactly (every block in order),
a longer one as a set, its newest block in it and every block's score at least the 2048-th's less a near tie's
width."""

import torch
import torch.nn.functional as F

from aklr.plugins.vllm.models.deepseek_v41.compress_index_layer.reference import CompressIndexLayerReference
from aklr.plugins.vllm.models.deepseek_v41.index_layer.reference import (
    _SELECT_WIDTH,
    CANDIDATE_BLOCK,
    CANDIDATES,
    MAX_KEYS,
)

__all__ = ["CANDIDATE_BLOCK", "CANDIDATES", "INDEX_PAGE", "MAX_KEYS", "CandidateLayerReference"]

INDEX_PAGE = 128  # keys an index-K page at ratio 1


def _pool_failure(got, scores, lens):
    """Why ``got`` [rows, CANDIDATES], the rows' candidate blocks, is not their pool, or None: row t (``lens[t]``
    keys, scored ``scores[t]``) holds every block in order, -1 past them, where it has CANDIDATES or fewer; else
    CANDIDATES distinct blocks, its newest among them, each scoring (its keys' max) at least the CANDIDATES-th
    highest less the near tie's width."""
    for t, n in enumerate(lens):
        nblk = -(-n // CANDIDATE_BLOCK)
        row = got[t].long()
        if nblk <= CANDIDATES:
            want = torch.full_like(row, -1)
            want[:nblk] = torch.arange(nblk, device=row.device)
            if not torch.equal(row, want):
                return f"row {t}: not its {nblk} blocks in order"
            continue
        if (row < 0).any() or (row >= nblk).any() or row.unique().numel() != CANDIDATES:
            return f"row {t}: not {CANDIDATES} distinct blocks of its {nblk}"
        if not (row == nblk - 1).any():
            return f"row {t}: its newest block not in the pool"
        keys = F.pad(scores[t, :n], (0, nblk * CANDIDATE_BLOCK - n), value=float("-inf"))
        blocks = keys.view(nblk, CANDIDATE_BLOCK).amax(-1)
        blocks[-1] = float("inf")
        floor = blocks.topk(CANDIDATES).values[-1] - _SELECT_WIDTH * scores[t, :n].abs().max()
        if not (blocks[row] >= floor).all():
            return f"row {t}: a block below the near tie"
    return None


class CandidateLayerReference(CompressIndexLayerReference):
    """deepseek_v41_mono_compress_index_layer's reference at ratio 1, the pool its output too."""

    ratio = 1

    def reference(self, calls, rank):
        # the source scores every key it sees: its pool is its output, not a mask
        dense = [{n: v for n, v in c.items() if n != "candidates"} for c in calls]
        expected = super().reference(dense, rank)
        lens = (calls[rank]["positions"].long() + 1).tolist()
        return expected | {"lens": lens}

    def pool_failure(self, outputs, scores, expected):
        return _pool_failure(outputs["candidates"].to(scores.device), scores, expected["lens"])

    def check(self, outputs, expected, schema):
        # the pool is checked above (``pool_failure``), on the launch's own keys
        return super().check(outputs, expected | {"candidates": outputs["candidates"]}, schema)
