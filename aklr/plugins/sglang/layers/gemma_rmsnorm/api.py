# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.gemma_rmsnorm.contract import GEMMA_FUSED_ADD_RMSNORM, GEMMA_RMSNORM

__all__ = ["gemma_fused_add_rmsnorm", "gemma_rmsnorm"]


@api(GEMMA_RMSNORM)
def gemma_rmsnorm(x, weight, epsilon, out=None): ...


@api(GEMMA_FUSED_ADD_RMSNORM)
def gemma_fused_add_rmsnorm(x, residual, weight, epsilon, normalized=None, residual_out=None): ...


@sglang_route("sglang.srt.layers.layernorm.GemmaRMSNorm.forward_hip", versions=("1.0.0",))
def _gemma_rmsnorm_forward_hip(self, x, residual=None, post_residual_addition=None):
    """forward_hip's aiter branch, where sglang runs its Triton Gemma kernels: the normalized rows, or with a
    residual the normalized sum and the sum, both new tensors (x and residual are left as they are). sglang's other
    branches (no aiter, or without its Triton kernels) stay on sglang."""
    from sglang.srt.layers.layernorm import _has_rocm_triton_gemma_rms_norm, _use_aiter

    if not (_use_aiter and _has_rocm_triton_gemma_rms_norm):
        return FallbackReason.OUT_OF_CONTRACT
    if residual is None:
        return gemma_rmsnorm(x, self.weight.data, self.variance_epsilon)
    if post_residual_addition is not None:
        residual = residual + post_residual_addition
    return gemma_fused_add_rmsnorm(x, residual, self.weight.data, self.variance_epsilon)
