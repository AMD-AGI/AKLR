# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, FP32_TOLERANCE


class Mixer2RMSNormGatedReference(DistReference):
    """vLLM's Mixer2RMSNormGated.forward_native: the norm in float32, then the weight in x's dtype."""

    criteria = {
        "out": {
            torch.bfloat16: BF16_TOLERANCE,
            torch.float16: FP16_TOLERANCE,
            torch.float32: FP32_TOLERANCE,
        }
    }

    def run(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        tp_size: int,
        n_groups: int,
        group_size: int,
        variance_epsilon: float,
        use_rms_norm: bool,
        weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gated = x.float() * torch.nn.functional.silu(gate.float())
        if not use_rms_norm or weight is None:
            return gated.to(x.dtype)
        tokens, columns = gated.shape
        if n_groups == 1:
            squares = gated.square().sum(dim=-1, keepdim=True)
            if tp_size > 1:
                dist.all_reduce(squares)
            normalized = gated * torch.rsqrt(squares / (columns * tp_size) + variance_epsilon)
        else:
            grouped = gated.view(tokens, columns // group_size, group_size)
            variance = grouped.square().mean(dim=-1, keepdim=True)
            normalized = (grouped * torch.rsqrt(variance + variance_epsilon)).view(tokens, columns)
        return weight * normalized.to(x.dtype)
