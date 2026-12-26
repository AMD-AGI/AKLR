# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference, ToleranceCriterion
from aklr.core.operator.criteria import BF16_TOLERANCE


class GatedNormReference(Reference):
    """FusedRMSNormGated.forward_native of vLLM v0.35.0 (vllm/third_party/flash_linear_attention/ops/kda.py
    L499-L509) in float32, rounding the result once: the method a default config runs on ROCm.
    tests/kernels/core/test_fused_rms_norm_gated.py L94 and L141 hold the Triton method to it in bf16 at
    atol 1e-3, rtol 1e-2 (run on ROCm by .buildkite/test-amd.yaml L1180).
    """

    criteria = {
        "out": {torch.bfloat16: ToleranceCriterion(atol=1e-3, rtol=1e-2)},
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
