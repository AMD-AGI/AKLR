# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Criterion, Reference
from aklr.core.operator.criteria import BF16_TOLERANCE


class DeepseekV41VisionRMSNormReference(Reference):
    """The norm and the weight's multiply in float32, rounded to x's dtype once."""

    criteria: dict[str, dict[torch.dtype, Criterion]] = {"out": {torch.bfloat16: BF16_TOLERANCE}}

    def run(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        normalized = x.float()
        normalized = normalized * torch.rsqrt(normalized.square().mean(-1, keepdim=True) + eps)
        return (weight * normalized).to(x.dtype)
