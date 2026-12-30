# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Criterion, Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, FP32_TOLERANCE

TOLERANCES: dict[torch.dtype, Criterion] = {
    torch.bfloat16: BF16_TOLERANCE,
    torch.float16: FP16_TOLERANCE,
    torch.float32: FP32_TOLERANCE,
}


class MoERunnerRoutedScaleReference(Reference):
    """The scaled tensor in float32, rounded once to its dtype and written back in place."""

    criteria = {"shared_output": TOLERANCES, "fused_output": TOLERANCES}

    def run(
        self,
        fused_output: torch.Tensor,
        routed_scaling_factor: float,
        routed_scale_mode: str,
        shared_output: torch.Tensor | None = None,
    ) -> None:
        if (
            routed_scale_mode == "output_fp16_guard"
            and shared_output is not None
            and fused_output.dtype == torch.float16
        ):
            shared_output.copy_(shared_output.float() * (1.0 / routed_scaling_factor))
        else:
            fused_output.copy_(fused_output.float() * routed_scaling_factor)


class MoERunnerZeroExpertOutputReference(Reference):
    """The sum in float32, rounded once to result's dtype."""

    criteria = {"output": TOLERANCES}

    def run(self, result: torch.Tensor, zero_expert_output: torch.Tensor) -> torch.Tensor:
        return (result.float() + zero_expert_output.float()).to(result.dtype)
