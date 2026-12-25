# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from collections.abc import Iterator
from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import EqualCriterion
from aklr.core.operator.reference import Correctness

SCORES_AT_ONCE = 2**28  # 1 GB


class Qwen38QsaSelectPrefillReference(Reference):
    """The selection from fp32 scores, a row's blocks from the highest score down, the earlier first among
    equals.

    A list is right in any order of its blocks, and with another block in the place of one the reference took
    only where fp32 sums can rank the two either way: a score is known to within _margins.
    """

    criteria = {"output": {torch.int32: EqualCriterion()}}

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
        blocks = torch.empty((q.shape[0], token_topk // compress_ratio), dtype=torch.int64, device=q.device)
        for some, scores, _, counts in _scored(q, compressed_keys, row_starts, row_ends):
            blocks[some] = _highest(scores, counts, blocks.shape[1])
        return _expanded(blocks, query_positions, compress_ratio)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """The rows of the output that are wrong: not laid out as a list is, or not its highest blocks."""
        output, right = actual["output"], expected["output"]
        kind = [(str(x.dtype), tuple(x.shape), str(x.device)) for x in (output, right)]
        if kind[0] != kind[1]:
            return Correctness(metrics={}, failures={"output": f"{kind[0]}, expected {kind[1]}"})
        ratio, topk = expected["compress_ratio"], expected["token_topk"]
        blocks = output[:, :topk:ratio].long() // ratio
        taken = (expected["row_ends"] - expected["row_starts"])[:, None]  # the tail's tokens come after them
        blocks = torch.where(torch.arange(blocks.shape[1], device=blocks.device) < taken, blocks, -1)
        wrong = (_expanded(blocks, expected["query_positions"], ratio) != output).any(1)
        names = ("q", "compressed_keys", "row_starts", "row_ends")
        for some, scores, margins, counts in _scored(*(expected[name] for name in names)):
            wrong[some] |= _not_highest(blocks[some], scores, margins, counts)
        failures = (
            {"output": f"rows {wrong.nonzero().flatten()[:8].tolist()} and more"} if wrong.any() else {}
        )
        return Correctness(metrics={"output": int(wrong.sum())}, failures=failures)


def _scored(
    q: torch.Tensor, keys: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor
) -> Iterator[tuple[torch.Tensor, ...]]:
    """Some rows of a request at a time: the rows, their scores [n, most keys of them], -inf past a row's own,
    how far fp32 sums may be from them, and how many keys each has.
    """
    # a sum of n products is off by n * 2^-24 of its magnitudes at the most, the kernel's and this one's
    margin = 2 * (q.shape[-1] + q.shape[1]) * 2.0**-24
    for start in starts.unique().tolist():
        rows = (starts == start).nonzero().flatten()
        its = keys[start : int(ends[rows].max()), 0].float()
        if not len(its):  # a request shorter than a block: one key, past the end of every row
            its = torch.zeros(1, keys.shape[-1], device=q.device)
        for some in rows.split(max(1, SCORES_AT_ONCE // len(its))):
            queries, counts = q[some].float(), (ends[some] - start).long().clamp(min=0)
            scores = torch.zeros(len(some), len(its), device=q.device)
            for head in range(q.shape[1]):
                scores += (queries[:, head] @ its.T).relu_()
            margins = margin * queries.norm(dim=-1).sum(1, keepdim=True) * its.norm(dim=-1)
            past = torch.arange(len(its), device=q.device) >= counts[:, None]
            yield some, scores.masked_fill(past, -math.inf), margins, counts


def _highest(scores: torch.Tensor, counts: torch.Tensor, topk: int) -> torch.Tensor:
    """A row's topk blocks [n, topk], -1 past the ones it has."""
    order = scores.sort(dim=1, descending=True, stable=True).indices[:, :topk]
    order = torch.nn.functional.pad(order, (0, topk - order.shape[1]))
    return torch.where(torch.arange(topk, device=scores.device) < counts[:, None], order, -1)


def _expanded(blocks: torch.Tensor, positions: torch.Tensor, ratio: int) -> torch.Tensor:
    """Rows' blocks, -1 after the last, as lists of tokens [n, topk * ratio + ratio - 1]."""
    offsets = torch.arange(ratio, device=blocks.device)
    taken = (blocks >= 0).sum(1, keepdim=True) * ratio
    seen = positions.long()[:, None] + 1
    tokens = (blocks[:, :, None] * ratio + offsets).flatten(1)
    column = torch.arange(tokens.shape[1] + ratio - 1, device=blocks.device)
    after = seen // ratio * ratio + column - taken  # the tail's token at a column
    after = torch.where(after < seen, after, -1)
    return torch.where(column < taken, torch.nn.functional.pad(tokens, (0, ratio - 1)), after).int()


def _not_highest(
    blocks: torch.Tensor, scores: torch.Tensor, margins: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """Whether a row's blocks [n, topk] are not all it has or topk of them, each once, none lower than one
    left out by more than their margins.
    """
    listed = blocks >= 0
    taken = torch.zeros_like(scores, dtype=torch.int32)
    outside = (listed & (blocks >= counts[:, None])).any(1)
    taken.scatter_add_(1, blocks.clamp(0, scores.shape[1] - 1), listed.int())
    lowest = (scores + margins).masked_fill(taken == 0, math.inf).amin(1)
    best_left = (scores - margins).masked_fill(taken > 0, -math.inf).amax(1)
    fewer = listed.sum(1) != counts.clamp(max=blocks.shape[1])
    return outside | fewer | (taken > 1).any(1) | (lowest < best_left)
