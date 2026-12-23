# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Criterion, EqualCriterion, Reference


class DeepseekV41VisionRMSNormReference(Reference):
    """vLLM's ViT RMSNorm check: float32 normalization and weight multiply, rounded to x's dtype once.
    tests/models/test_deepseek_v4_vl.py::test_vision_rms_norm_preserves_reference_rounding requires an exact
    match.
    """

    criteria: dict[str, dict[torch.dtype, Criterion]] = {"out": {torch.bfloat16: EqualCriterion()}}

    def run(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        normalized = x.float()
        normalized = normalized * torch.rsqrt(normalized.square().mean(-1, keepdim=True) + eps)
        return (weight * normalized).to(x.dtype)
