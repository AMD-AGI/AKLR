# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, SNRCriterion

EPS = 1e-20  # the last norm's


class DeepseekV41FinalReference(DistReference):
    """Each step sums in fp32 and rounds to bf16 where sglang does: the sum over the ranks, in rank order, the
    streams it is added to, their weighted sum, and the norm.
    """

    # sglang's own functions add the products of a sum in another order: at least 87 dB on MI355X, at 1, 5, 6
    # and 16 rows. The ranks' sum left in fp32 is at 56, a rank left out at 12.
    criteria = {
        "hidden_states": {torch.bfloat16: SNRCriterion(min_db=60)},
        "streams": {torch.bfloat16: SNRCriterion(min_db=60)},
    }

    def run(
        self,
        mlp_out: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        norm_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        of_ranks = [torch.empty_like(mlp_out) for _ in range(dist.get_world_size())]
        dist.all_gather(of_ranks, mlp_out)
        y = _bf16(torch.stack(of_ranks).float().sum(0))
        streams = _bf16(post[:, :, None] * y[:, None] + comb.mT @ residual.float())
        x = _bf16((pre[:, :, None] * streams).sum(1))
        if norm_weight is not None:
            x = x * (x.square().mean(-1, keepdim=True) + EPS).rsqrt() * norm_weight.float()
        return x.to(torch.bfloat16), streams.flatten(1).to(torch.bfloat16)


def _bf16(x: torch.Tensor) -> torch.Tensor:
    """x rounded to bf16, in fp32."""
    return x.to(torch.bfloat16).float()
