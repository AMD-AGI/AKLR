# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE


class GatedNormReference(Reference):
    """vLLM's FusedRMSNormGated.forward_native in float32, the result rounded once."""

    criteria = {
        "out": {torch.bfloat16: BF16_TOLERANCE},
        "residual_out": {torch.bfloat16: BF16_TOLERANCE},
    }

    def run(
        self,
        x: torch.Tensor,
        g: torch.Tensor,
        eps: float,
        activation: str,
        weight: torch.Tensor | None,
        residual: torch.Tensor | None,
        prenorm: bool,
        residual_in_fp32: bool,
    ) -> torch.Tensor:
        x_float = x.float()
        variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        normed = x_float * torch.rsqrt(variance + eps)
        if weight is not None:
            normed = normed * weight.float()
        g_float = g.float()
        if activation == "sigmoid":
            out = normed * torch.sigmoid(g_float)
        else:
            out = normed * g_float * torch.sigmoid(g_float)
        return out.to(x.dtype)
