# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, Reference
from aklr.core.operator.criteria import BF16_SNR
from aklr.core.operator.reference import Correctness


class KimiK3LatentMoETailReference(DistReference):
    """The norm and the projection in float32, rounded to bf16 where vLLM rounds: each sum over the ranks, the
    normed rows and the shared experts' rows with the projection added.
    """

    criteria = {
        "out": {torch.bfloat16: BF16_SNR},
        "shared_output": {torch.bfloat16: BF16_SNR},
    }

    def run(
        self,
        fused_output: torch.Tensor,
        shared_output: torch.Tensor,
        up_weight: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        columns = len(up_weight)
        _up_project(
            _sum_over_ranks(fused_output),
            shared_output.narrow(-1, dist.get_rank() * columns, columns),
            up_weight,
            norm_weight,
            eps,
        )
        return _sum_over_ranks(shared_output)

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


class KimiK3LatentUpProjReference(Reference):
    """The norm and the projection in float32, the normed rows and the sum rounded to bf16."""

    criteria = {
        "normed": {torch.bfloat16: BF16_SNR},
        "hidden_shard": {torch.bfloat16: BF16_SNR},
    }

    def run(
        self,
        latent: torch.Tensor,
        hidden_shard: torch.Tensor,
        up_weight: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        return _up_project(latent, hidden_shard, up_weight, norm_weight, eps)


def _up_project(
    latent: torch.Tensor,
    hidden_shard: torch.Tensor,
    up_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """The normed rows; their projection is added into hidden_shard."""
    rows = latent.float()
    rstd = (rows.square().mean(-1, keepdim=True) + eps).rsqrt()
    normed = (rows * rstd * norm_weight.float()).to(latent.dtype)
    hidden_shard.copy_(hidden_shard.float() + normed.float() @ up_weight.float().T)
    return normed


def _sum_over_ranks(partial: torch.Tensor) -> torch.Tensor:
    """The ranks' partials summed in float32 in the ranks' order and rounded to their dtype."""
    parts = [torch.empty_like(partial) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, partial.contiguous())
    total = parts[0].float()
    for part in parts[1:]:
        total = total + part.float()
    return total.to(partial.dtype)
