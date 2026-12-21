# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, Criterion

_TOLERANCE: dict[torch.dtype, Criterion] = {torch.bfloat16: BF16_TOLERANCE, torch.float16: FP16_TOLERANCE}


def _normalize(x: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    mean_square = x.square().mean(dim=-1, keepdim=True)
    return x * (mean_square + epsilon).rsqrt() * weight.float()


class RmsNormReference(Reference):
    """Normalize and scale in float32, rounding only the result."""

    criteria = {"normalized": _TOLERANCE}

    def run(
        self,
        input: torch.Tensor,  # noqa: A002 - aiter's parameter name
        weight: torch.Tensor,
        epsilon: float,
        use_model_sensitive_rmsnorm: int = 0,
    ) -> torch.Tensor:
        return _normalize(input.float(), weight, epsilon).to(input.dtype)


class RmsNormWithAddReference(Reference):
    """Normalize the float32 sum, not the rounded value written to the residual stream."""

    criteria = {"out": _TOLERANCE, "residual_out": _TOLERANCE}

    def run(
        self,
        out: torch.Tensor,
        input: torch.Tensor,  # noqa: A002 - aiter's parameter name
        residual_in: torch.Tensor,
        residual_out: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
        gemma_norm: bool = False,
        use_model_sensitive_rmsnorm: int = 0,
    ) -> None:
        total = input.float() + residual_in.float()
        residual_out.copy_(total)
        out.copy_(_normalize(total, weight, epsilon))
