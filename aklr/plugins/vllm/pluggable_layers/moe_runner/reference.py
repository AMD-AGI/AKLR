# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Criterion, Reference, ToleranceCriterion
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, FP32_TOLERANCE

TOLERANCES: dict[torch.dtype, Criterion] = {
    torch.bfloat16: BF16_TOLERANCE,
    torch.float16: FP16_TOLERANCE,
    torch.float32: FP32_TOLERANCE,
}
# vLLM v0.35.0 tests/kernels/moe/test_routed_scale_shared_experts.py:
# test_routed_scale_applied_to_output_with_shared_experts checks the bf16 and fp16 OUTPUT and
# OUTPUT_FP16_GUARD results at (1e-3, 1e-3).
ROUTED_SCALE_LOW_PRECISION_TOLERANCE = ToleranceCriterion(atol=1e-3, rtol=1e-3)
ROUTED_SCALE_TOLERANCES: dict[torch.dtype, Criterion] = TOLERANCES | {
    torch.bfloat16: ROUTED_SCALE_LOW_PRECISION_TOLERANCE,
    torch.float16: ROUTED_SCALE_LOW_PRECISION_TOLERANCE,
}
# vLLM v0.35.0 tests/kernels/moe/test_zero_expert_moe.py: test_zero_expert_moe_output_decomposition
# checks the bf16 layer output against routed output plus zero_expert_output at (4e-3, 4e-3).
ZERO_EXPERT_OUTPUT_TOLERANCES: dict[torch.dtype, Criterion] = TOLERANCES | {
    torch.bfloat16: ToleranceCriterion(atol=4e-3, rtol=4e-3)
}


class MoERunnerRoutedScaleReference(Reference):
    """The scaled tensor in float32, rounded once to its dtype and written back in place."""

    criteria = {"shared_output": ROUTED_SCALE_TOLERANCES, "fused_output": ROUTED_SCALE_TOLERANCES}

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

    criteria = {"output": ZERO_EXPERT_OUTPUT_TOLERANCES}

    def run(self, result: torch.Tensor, zero_expert_output: torch.Tensor) -> torch.Tensor:
        return (result.float() + zero_expert_output.float()).to(result.dtype)
