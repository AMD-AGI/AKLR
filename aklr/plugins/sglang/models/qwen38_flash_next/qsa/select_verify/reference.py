# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, Reference
from aklr.core.operator.criteria import EqualCriterion

FP32_ULP = 2**-24


class Qwen38QsaSelectVerifyReference(Reference):
    """Each row's candidates scored in fp32, the block_topk highest taken, among equals the lower block."""

    criteria = {"blocks": {torch.int32: EqualCriterion()}}  # by check's rule: a row is a set of blocks

    def run(
        self,
        index_query: torch.Tensor,
        index_keys: torch.Tensor,
        page_table: torch.Tensor,
        block_counts: torch.Tensor,
        block_topk: int,
    ) -> torch.Tensor:
        blocks = torch.full((len(index_query), block_topk), -1, dtype=torch.int32)
        page = index_keys.shape[1]
        for row, count in enumerate(block_counts.tolist()):
            keys = index_keys[page_table[row, : -(-count // page)].long()].flatten(0, 2)[:count].float()
            scores = (index_query[row].float() @ keys.T).relu().sum(0)
            taken = scores.sort(descending=True, stable=True).indices[:block_topk]
            blocks[row, : len(taken)] = taken
        return blocks

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """A row is right when it holds as many blocks as the reference's, each a candidate and once, before
        any -1, and their scores, the highest first, are the reference's within what fp32 rounding can swap:
        two sums of a score's products differ by up to 2 (d + h) ulps of |query| |key|, and an order by either
        by twice that. The metric is the count of the rows that are wrong.
        """
        got, want = actual["blocks"], expected["blocks"]
        if not isinstance(got, torch.Tensor) or (got.shape, got.dtype) != (want.shape, want.dtype):
            return super().check(actual, expected)
        query = expected["index_query"].float()
        counts = expected["block_counts"][:, None]
        ordered = got.sort(dim=1).values
        in_form = (
            ((got >= 0) == (want >= 0)).all(1)
            & (got < counts.clamp(min=1)).all(1)
            & (got >= -1).all(1)
            & ((ordered[:, 1:] > ordered[:, :-1]) | (ordered[:, 1:] < 0)).all(1)
        )
        largest_key = _keys(expected, want).norm(dim=-1).amax(1)
        width = 4 * sum(query.shape[1:]) * FP32_ULP * query.norm(dim=-1).sum(1) * largest_key
        got = torch.where(in_form[:, None], got, want)
        near = (_scores(expected, got) - _scores(expected, want)).abs().amax(1) <= width
        wrong = int((~(in_form & near)).sum())
        rows = (~(in_form & near)).nonzero().flatten()[:4].tolist()
        failures = {"blocks": f"{wrong} rows of {len(got)}, such as {rows}"} if wrong else {}
        return Correctness(metrics={"blocks": wrong}, failures=failures)


def _keys(inputs: dict[str, Any], blocks: torch.Tensor) -> torch.Tensor:
    """The key [m, topk, d] of each block selected, 0 for -1."""
    pool, page = inputs["index_keys"], inputs["index_keys"].shape[1]
    of = blocks.clamp(min=0).long()
    keys = pool[inputs["page_table"].gather(1, of // page).long(), of % page, 0].float()
    return keys * (blocks >= 0)[:, :, None]


def _scores(inputs: dict[str, Any], blocks: torch.Tensor) -> torch.Tensor:
    """The scores [m, topk] of the blocks selected, the highest first."""
    scores = torch.einsum("mhd,mtd->mth", inputs["index_query"].float(), _keys(inputs, blocks))
    return scores.relu().sum(-1).sort(dim=1, descending=True).values
