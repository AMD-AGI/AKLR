# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference
from aklr.core.operator.criteria import BF16_SNR
from aklr.core.operator.reference import Correctness


class MuseSparkMoETailReference(DistReference):
    """The finalize, the sum over the ranks and the unpooler in float32, each rounded to bf16."""

    criteria = {"out": {torch.bfloat16: BF16_SNR}}

    def run(
        self,
        routed: torch.Tensor,
        topk_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        unpooler_weight: torch.Tensor,
        eps: float,
        gain_center: float,
    ) -> torch.Tensor:
        y = routed.float() * (norm_weight.float() + gain_center)
        scale = torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * topk_weights.unsqueeze(-1)
        pooled = _sum_over_ranks((y * scale).sum(1).to(routed.dtype))
        return (pooled.float() @ unpooler_weight.float().T).to(routed.dtype)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        return _check_on_every_rank(super().check(actual, expected), actual, ("out",))


def _sum_over_ranks(partial: torch.Tensor) -> torch.Tensor:
    """The ranks' partials summed in float32 and rounded to their dtype, the same bits on every rank."""
    total = partial.float()
    dist.all_reduce(total)
    return total.to(partial.dtype)


def _check_on_every_rank(judged: Correctness, actual: dict[str, Any], names: tuple[str, ...]) -> Correctness:
    """judged, and that every rank's outputs of these names are the first rank's to the bit: ranks apart by a
    bit go on to route or to sample apart. Every rank calls this at once.
    """
    failures = dict(judged.failures)
    for name in names:
        mine = actual[name].contiguous().view(torch.uint8)
        first = mine.clone()
        dist.broadcast(first, src=0)
        differ = (mine != first).any().int()
        dist.all_reduce(differ, op=dist.ReduceOp.MAX)
        if differ.item():
            failures.setdefault(name, "the ranks return different values")
    return Correctness(metrics=judged.metrics, failures=failures)
