# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's Gemma RMSNorm (``GemmaRMSNorm``, which MiniMax-M3 uses for its decoder layers' and its final norms):
each row scaled by the reciprocal of its rms and by ``1 + weight``, the weight stored without its 1. sglang 1.0.0
runs it on ROCm with aiter as its own Triton kernels (``kernels/ops/layernorm/minimax_m3_rmsnorm.py``)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DTYPE_TRAITS, DType, FiniteDistribution, tolerance
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.sglang.layers.gemma_rmsnorm.baseline import (
    GemmaFusedAddRmsnormBaseline,
    GemmaRmsnormBaseline,
)
from aklr.plugins.sglang.layers.gemma_rmsnorm.reference import (
    GemmaFusedAddRmsnormReference,
    GemmaRmsnormReference,
)

__all__ = ["CONTRACTS", "GEMMA_FUSED_ADD_RMSNORM", "GEMMA_RMSNORM"]

_ROWS = ("n_tokens", "hidden_size")
_AXES = {
    "n_tokens": axis("Rows in this call.", 1, 65536, is_var=True),
    "hidden_size": axis("Width normalized.", 1, 8192),
}
_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_SAME_AS_X = DTypeSpec(same_as_tensor="x")
_FINITE = FiniteDistribution()
_WEIGHT = TensorSpec(
    description="The scale of each column less 1: the rows are scaled by 1 + weight.",
    shape=("hidden_size",),
    dtype=_SAME_AS_X,
    distribution=_FINITE,
    lifetime="weight",
)
_EPSILON = ScalarSpec(
    description="Added to the mean square.",
    dtype=DType.FLOAT32,
    # a subnormal epsilon flushes to 0 in sglang's kernels: a row of zeros comes out nan
    interval=(2.0**-126, DTYPE_TRAITS["float32"].largest_finite_value),
    default=1e-6,
)


def _rows(description: str, *, output: bool = False) -> TensorSpec:
    if output:
        return TensorSpec(
            description=description, shape=_ROWS, dtype=_SAME_AS_X, error_bounds=tolerance(DType.BFLOAT16)
        )
    return TensorSpec(description=description, shape=_ROWS, dtype=_SAME_AS_X, distribution=_FINITE)


GEMMA_RMSNORM = OpContract(
    contract_id="gemma_rmsnorm@1.0",
    description=(
        "sglang's Gemma RMSNorm: out = x * rsqrt(mean(x**2) + epsilon) * (1 + weight), the mean over the hidden "
        "axis, computed in float32 and rounded once."
    ),
    op_type="gemma_rmsnorm",
    axes=_AXES,
    inputs={
        "x": TensorSpec(description="Rows to normalize.", shape=_ROWS, dtype=_BF16, distribution=_FINITE),
        "weight": _WEIGHT,
        "epsilon": _EPSILON,
    },
    outputs={"out": _rows("The normalized rows, scaled by 1 + weight.", output=True)},
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=GemmaRmsnormReference(),
    baseline=GemmaRmsnormBaseline(),
)

GEMMA_FUSED_ADD_RMSNORM = OpContract(
    contract_id="gemma_fused_add_rmsnorm@1.0",
    description=(
        "sglang's Gemma RMSNorm after the residual add: s = x + residual in float32; residual_out = s rounded; "
        "normalized = s * rsqrt(mean(s**2) + epsilon) * (1 + weight), of s before its rounding."
    ),
    op_type="gemma_rmsnorm",
    axes=_AXES,
    inputs={
        "x": TensorSpec(description="The layer's output.", shape=_ROWS, dtype=_BF16, distribution=_FINITE),
        "residual": _rows("The residual stream."),
        "weight": _WEIGHT,
        "epsilon": _EPSILON,
    },
    outputs={
        "normalized": _rows("The normalized sum, scaled by 1 + weight.", output=True),
        "residual_out": _rows("x + residual: the next residual stream.", output=True),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=GemmaFusedAddRmsnormReference(),
    baseline=GemmaFusedAddRmsnormBaseline(),
)

CONTRACTS = (GEMMA_RMSNORM, GEMMA_FUSED_ADD_RMSNORM)
