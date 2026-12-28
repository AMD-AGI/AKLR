# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, Reference
from aklr.core.operator.criteria import EqualCriterion
from aklr.core.operator.reference import Correctness

NONE = torch.iinfo(torch.int64).min  # a key that is no candidate


class KimiK3DSATopkMergeReference(DistReference):
    """Every rank's candidates as keys that order as their scores do, then the largest of them all."""

    criteria = {"ids": {torch.int32: EqualCriterion()}}

    def run(self, logits: torch.Tensor, topk_indices: torch.Tensor, row_starts: torch.Tensor) -> torch.Tensor:
        ranks = dist.get_world_size()
        local = topk_indices.long()
        column = local + row_starts.long()[:, None]
        is_there = (local >= 0) & (column < logits.shape[1])
        # a column more to read where there is no candidate: a rank may hold no keys at all
        score = torch.nn.functional.pad(logits, (0, 1)).gather(1, column.where(is_there, 0))
        is_there &= score.isfinite()
        bits = (score + 0.0).view(torch.int32).long()  # -0.0 is 0.0
        order = torch.where(bits < 0, -(bits & 0x7FFFFFFF) - 1, bits)
        position = local * ranks + dist.get_rank()
        keys = ((order << 32) | (0xFFFFFFFF - position)).where(is_there, NONE)
        parts = [torch.empty_like(keys) for _ in range(ranks)]
        dist.all_gather(parts, keys)
        return _select(torch.cat(parts, dim=1), topk_indices.shape[1])

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """The ids of a row in any order."""
        return super().check(_sorted(actual), _sorted(expected))


class KimiK3DSATopkSelectReference(Reference):
    """The largest keys by torch.topk."""

    criteria = {"ids": {torch.int32: EqualCriterion()}}

    def run(self, keys: torch.Tensor, topk: int) -> torch.Tensor:
        return _select(keys, topk)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """The ids of a row in any order."""
        return super().check(_sorted(actual), _sorted(expected))


def _select(keys: torch.Tensor, topk: int) -> torch.Tensor:
    kept = keys.topk(topk, dim=1).values
    return (0xFFFFFFFF - (kept & 0xFFFFFFFF)).where(kept != NONE, -1).int()


def _sorted(outputs: dict[str, Any]) -> dict[str, Any]:
    return outputs | {"ids": outputs["ids"].sort(dim=1).values}
