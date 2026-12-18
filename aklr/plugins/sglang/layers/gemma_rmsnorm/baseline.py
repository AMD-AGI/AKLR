# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.baseline import OpBaseline

__all__ = ["GemmaFusedAddRmsnormBaseline", "GemmaRmsnormBaseline"]


class GemmaRmsnormBaseline(OpBaseline):
    def baseline(self, *, x, weight, epsilon=1e-6, out=None):
        """What sglang 1.0.0's GemmaRMSNorm.forward_hip runs with aiter and no residual: its Triton
        gemma_rmsnorm, into a new tensor."""
        from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import gemma_rmsnorm

        return {"out": gemma_rmsnorm(x, weight, epsilon)}


class GemmaFusedAddRmsnormBaseline(OpBaseline):
    def baseline(self, *, x, residual, weight, epsilon=1e-6, normalized=None, residual_out=None):
        """What sglang 1.0.0's GemmaRMSNorm.forward_hip runs with aiter and a residual: its Triton
        gemma_fused_add_rmsnorm, normalizing the unrounded sum, into two new tensors."""
        from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import gemma_fused_add_rmsnorm

        out, summed = gemma_fused_add_rmsnorm(x, residual, weight, epsilon)
        return {"normalized": out, "residual_out": summed}
