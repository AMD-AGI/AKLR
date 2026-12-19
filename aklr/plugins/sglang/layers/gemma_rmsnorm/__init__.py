# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's Gemma RMSNorm on ROCm with aiter (``GemmaRMSNorm.forward_hip``): ``x * rsqrt(mean(x**2) + eps) *
(1 + weight)``, alone or after adding the residual."""

from aklr.plugins.sglang.layers.gemma_rmsnorm.api import gemma_fused_add_rmsnorm, gemma_rmsnorm

__all__ = ["gemma_fused_add_rmsnorm", "gemma_rmsnorm"]
