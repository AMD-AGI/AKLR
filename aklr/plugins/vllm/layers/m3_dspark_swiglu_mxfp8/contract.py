# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's DSpark draft MLP between its two GEMMs, as vLLM 0.35 runs it on ROCm (``MiniMaxM3DSparkMLP.forward``,
``models/minimax_m3/common/dspark.py``): ``SiluAndMulWithClamp`` on the gate-up GEMM's rows, which on ROCm runs as
torch's statements one launch each (alpha and beta away from 1 and 0), then the down projection's MXFP8 quant of
that bf16 activation, another launch. The target model's MLP runs the same as one launch
(``swiglu_oai_quantize_mxfp8``); the draft's does not."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, SqnrBound, ToleranceBound
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.layers.m3_dspark_swiglu_mxfp8.baseline import M3DsparkSwigluMxfp8Baseline
from aklr.plugins.vllm.layers.m3_dspark_swiglu_mxfp8.reference import M3DsparkSwigluMxfp8Reference

__all__ = ["CONTRACTS", "M3_DSPARK_SWIGLU_MXFP8"]

# the MXFP8 rows decoded with their scales against the float32 activation: E4M3's rounding alone. A group of equal
# values just above a binade start (1.0625 * 2**k) rounds to the nearest of 1.0 and 1.125, a relative error of 1/17, so
# a correct quantizer reads 20 * log10(17) = 24.61 dB there, the floor for any group; random data reads about 31 dB
MX_VALUES_SNR = SqnrBound(min_sqnr_db=24.0)

M3_DSPARK_SWIGLU_MXFP8 = OpContract(
    contract_id="m3_dspark_swiglu_mxfp8@1.0",
    description=(
        "gate = min(gate_up[:, :inter_size], limit), up = clamp(gate_up[:, inter_size:], -limit, limit), act = gate "
        "* sigmoid(alpha * gate) * (up + beta), in float32; x_q, x_scale = act in MXFP8: per group of 32 values an "
        "E8M0 scale 2**(e - 127), e = ceil(log2(amax / 448)) + 127 clamped to 0 .. 254 (amax the group's largest "
        "magnitude, at least float32's smallest normal), and the values divided by it in E4M3."
    ),
    op_type="m3_dspark_swiglu_mxfp8",
    axes={
        "n_tokens": axis(
            "Rows of the draft's step: its block of tokens for each request.",
            1,
            4096,
            is_var=True,
            any_size=True,
        ),
        "inter_size": axis("Width of the activation on this rank.", 32, 16384, multiple_of=32),
        "gate_up_columns": derived_axis("The gate's columns, then the up half's.", "inter_size * 2"),
        "scale_columns": derived_axis("The MXFP8 scales a row: one a 32 values.", "inter_size // 32"),
    },
    attrs={},
    inputs={
        "gate_up": TensorSpec(
            description="The gate-up GEMM's rows: the gate's inter_size columns, then the up half's.",
            shape=("n_tokens", "gate_up_columns"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "limit": ScalarSpec(
            description="The clamp of the gate (above) and the up half (both sides).",
            dtype=DType.FLOAT32,
            interval=(0.5, 64.0),
            default=7.0,
        ),
        "alpha": ScalarSpec(
            description="The sigmoid's scale.", dtype=DType.FLOAT32, interval=(0.5, 4.0), default=1.702
        ),
        "beta": ScalarSpec(
            description="The up half's bias.", dtype=DType.FLOAT32, interval=(0.0, 2.0), default=1.0
        ),
    },
    outputs={
        "x_q": TensorSpec(
            description="The down projection's input in MXFP8: E4M3 values.",
            shape=("n_tokens", "inter_size"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            error_bounds=MX_VALUES_SNR,
        ),
        "x_scale": TensorSpec(
            description="x_q's E8M0 scales, one a 32 values, row-major (a group whose largest value sits at a power "
            "of two may be a step apart).",
            shape=("n_tokens", "scale_columns"),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            error_bounds=ToleranceBound(absolute_tolerance=1, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=M3DsparkSwigluMxfp8Reference(),
    baseline=M3DsparkSwigluMxfp8Baseline(),
)

CONTRACTS = (M3_DSPARK_SWIGLU_MXFP8,)
