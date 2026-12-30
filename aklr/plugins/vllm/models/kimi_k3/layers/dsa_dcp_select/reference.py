# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import EqualCriterion
from aklr.core.operator.reference import Correctness


class KimiK3DSADCPSelectReference(Reference):
    """A stable sort of each row's scores, so that equal scores stay in the order of the ranks."""

    criteria = {"staging": {torch.int32: EqualCriterion()}, "counts": {torch.int32: EqualCriterion()}}

    def run(
        self,
        scores: torch.Tensor,
        local_indices: torch.Tensor,
        page_table: torch.Tensor,
        rank: int,
        page_size: int,
        block_stride_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, topk = local_indices.shape
        order = _order_keys(scores).flatten(1).argsort(dim=1, descending=True, stable=True)[:, :topk]
        is_kept = torch.zeros(rows, scores.shape[1] * topk, dtype=torch.bool, device=scores.device)
        is_kept.scatter_(1, order, True)
        is_mine = is_kept[:, rank * topk : (rank + 1) * topk] & (local_indices >= 0)
        local = local_indices.clamp_min(0).long()
        kv_rows = page_table.long().gather(1, local // page_size) * block_stride_rows + local % page_size
        # the kept ones to the front, in their order
        front = (~is_mine).int().argsort(dim=1, stable=True)
        staging = torch.where(is_mine, kv_rows, -1).gather(1, front)
        return staging.int(), is_mine.sum(1).int()

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """A row's staging as far as the Reference's count goes."""
        after = torch.arange(expected["staging"].shape[1]) >= expected["counts"][:, None]
        read = {"staging": actual["staging"].masked_fill(after, -1)}
        return super().check(actual | read, expected)


def _order_keys(scores: torch.Tensor) -> torch.Tensor:
    """Integers in the order of the scores: -0.0 below 0.0, NaN below -inf."""
    bits = scores.contiguous().view(torch.int32)
    return torch.where(scores.isnan(), -(2**31), bits ^ ((bits >> 31) & 0x7FFFFFFF))
