# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference
from aklr.core.operator.criteria import BF16_SNR
from aklr.core.operator.reference import Correctness


class KimiK3AllReduceReference(DistReference):
    """The sum in float32 in the ranks' order, rounded to bf16 once."""

    criteria = {"out": {torch.bfloat16: BF16_SNR}}

    def run(self, partial: torch.Tensor) -> torch.Tensor:
        parts = [torch.empty_like(partial) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, partial.contiguous())
        total = parts[0].float()
        for part in parts[1:]:
            total = total + part.float()
        return total.to(partial.dtype)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """Also that every rank's out is the first rank's to the bit: ranks apart by a bit go on to route
        or to sample apart.
        """
        judged = super().check(actual, expected)
        mine = actual["out"].contiguous().view(torch.uint8)
        first = mine.clone()
        dist.broadcast(first, src=0)
        differ = (mine != first).any().int()
        dist.all_reduce(differ, op=dist.ReduceOp.MAX)
        if not differ.item():
            return judged
        failures = {"out": "the ranks return different values"} | judged.failures
        return Correctness(metrics=judged.metrics, failures=failures)
