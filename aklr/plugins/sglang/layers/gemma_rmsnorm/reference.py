# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.reference import OpReference

__all__ = ["GemmaFusedAddRmsnormReference", "GemmaRmsnormReference"]


class GemmaRmsnormReference(OpReference):
    def reference(self, *, x, weight, epsilon, **_):
        """x times the reciprocal rms of its row, times 1 + weight, in float32; rounded once to x's dtype."""
        return {"out": _normalized(x.float(), weight.float(), epsilon).to(x.dtype)}


class GemmaFusedAddRmsnormReference(OpReference):
    def reference(self, *, x, residual, weight, epsilon, **_):
        """The float32 sum x + residual, normalized as gemma_rmsnorm before it is rounded; residual_out is the sum
        rounded to x's dtype."""
        total = x.float() + residual.float()
        return {
            "normalized": _normalized(total, weight.float(), epsilon).to(x.dtype),
            "residual_out": total.to(x.dtype),
        }


def _normalized(x, weight, epsilon):
    mean_square = x.square().mean(dim=-1, keepdim=True)
    return x * (mean_square + epsilon).rsqrt() * (1.0 + weight)
