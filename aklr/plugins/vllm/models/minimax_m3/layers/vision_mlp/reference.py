# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Criterion, Reference
from aklr.core.operator.criteria import BF16_SNR


class VisionGeluMLPReference(Reference):
    """The MLP in float32 but where vLLM rounds: each linear's output, bias added, and gelu's to bf16."""

    # aiter's GEMM tests' floor, as vLLM's linears' operators have it: a GEMM may split k and round partials
    criteria: dict[str, dict[torch.dtype, Criterion]] = {"output": {torch.bfloat16: BF16_SNR}}

    def run(
        self,
        x: torch.Tensor,
        linear_1_weight: torch.Tensor,
        linear_2_weight: torch.Tensor,
        linear_1_bias: torch.Tensor | None,
        linear_2_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden = _linear(x, linear_1_weight, linear_1_bias)
        hidden = torch.nn.functional.gelu(hidden.float(), approximate="none").bfloat16()
        return _linear(hidden, linear_2_weight, linear_2_bias)


def _linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """x @ weight.T + bias in float32, rounded to bf16."""
    output = x.float() @ weight.float().T
    if bias is not None:
        output = output + bias.float()
    return output.bfloat16()
