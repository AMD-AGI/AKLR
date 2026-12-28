# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference
from aklr.core.operator.criteria import BF16_SNR
from aklr.core.operator.reference import Correctness


class MuseSparkAttentionTailReference(DistReference):
    """The tail in float32, rounded where vLLM rounds: the gated heads, each rank's projection and their sum
    to bf16, the outputs to their dtypes.
    """

    # new_stream too: a value of the sum two right kernels round apart in bf16 is in it
    criteria = {
        "attn": {torch.bfloat16: BF16_SNR},
        "out": {torch.bfloat16: BF16_SNR},
        "new_stream": {torch.float32: BF16_SNR},
    }

    def run(
        self,
        attn: torch.Tensor,
        gate: torch.Tensor,
        stream: torch.Tensor,
        o_weight: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
        o_eps: float,
        post_eps: float,
        pre_eps: float,
        pre_gain_center: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn.copy_(_rms(attn.float(), o_eps) * gate.float().sigmoid())
        partial = (attn.flatten(1).float() @ o_weight.float().T).to(attn.dtype)
        branch = _sum_over_ranks(partial).float()
        new_stream = alpha * stream + beta * _rms(branch, post_eps)
        out = _rms(new_stream, pre_eps) * (pre_weight.float() + pre_gain_center)
        return out.to(attn.dtype), new_stream

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        return _check_on_every_rank(super().check(actual, expected), actual, ("out", "new_stream"))


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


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
