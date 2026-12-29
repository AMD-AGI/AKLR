# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference
from aklr.core.operator.criteria import BF16_TOLERANCE


class TPReference(DistReference):
    """Sum squared features across ranks before computing the reciprocal RMS."""

    criteria = {"out": {torch.bfloat16: BF16_TOLERANCE}}

    def run(
        self, x: torch.Tensor, weight: torch.Tensor, variance_epsilon: float, tp_world: int
    ) -> torch.Tensor:
        total = x.float().square().sum(-1, keepdim=True)
        if tp_world > 1:
            dist.all_reduce(total)
        rms = torch.sqrt(total / (x.shape[-1] * tp_world) + variance_epsilon)
        return (x.float() / rms * weight.float()).to(x.dtype)
