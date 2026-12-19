# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""An fp32 RMSNorm of rows with an fp32 weight, no residual: vLLM's ``ir.ops.rms_norm`` on fp32, which its
native implementation runs as six launches (pow, mean, add, rsqrt, two multiplies)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, LogUniformDistribution, SqnrBound
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.vllm.layers.rms_norm_f32.baseline import RmsNormF32Baseline
from aklr.plugins.vllm.layers.rms_norm_f32.reference import RmsNormF32Reference

__all__ = ["CONTRACTS", "RMS_NORM_F32"]

_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))

RMS_NORM_F32 = OpContract(
    contract_id="rms_norm_f32@1.0",
    description="out = x * rsqrt(mean(x^2, over a row) + eps) * weight, in fp32.",
    op_type="rms_norm_f32",
    axes={
        "n_rows": axis("Rows.", 1, 65536, is_var=True),
        "hidden": axis("Values of a row.", 128, 32768, multiple_of=128),
    },
    inputs={
        "x": TensorSpec(
            description="The rows.",
            shape=("n_rows", "hidden"),
            dtype=_FP32,
            distribution=FiniteDistribution(),
        ),
        "weight": TensorSpec(
            description="The norm's weight.",
            shape=("hidden",),
            dtype=_FP32,
            # an RMSNorm's weight: about [0.5, 1.5]
            distribution=LogUniformDistribution(log2_lo="-1", log2_hi="0.58"),
            lifetime="weight",
        ),
        "eps": ScalarSpec(
            description="The epsilon.", dtype=DType.FLOAT32, interval=(2.0**-126, 1.0), default=1e-12
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The normed rows.",
            shape=("n_rows", "hidden"),
            dtype=_FP32,
            # fp32 throughout: the sum of squares' order alone differs
            error_bounds=SqnrBound(min_sqnr_db=100.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=RmsNormF32Reference(),
    baseline=RmsNormF32Baseline(),
)

CONTRACTS = (RMS_NORM_F32,)
