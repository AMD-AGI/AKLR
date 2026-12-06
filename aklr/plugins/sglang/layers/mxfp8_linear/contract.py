# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's dense MXFP8 linear on gfx950's aiter route (``aiter_mxfp8_blockscaled_linear``, taken with
``--fp8-gemm-backend aiter``): an activation in fp8 e4m3 with a ue8m0 scale per 1 x 32, times a plain [n, k]
fp8 e4m3 weight with a ue8m0 scale per 32 x 32 block, bf16 out. DeepSeek-V4.1's 32 x 32 ue8m0 block-fp8
checkpoint is served this way: its attention projections and its shared expert."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import GEMM_BF16_SNR, DType, FiniteDistribution, LogUniformDistribution
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.layers.mxfp8_linear.baseline import Mxfp8LinearBaseline
from aklr.plugins.sglang.layers.mxfp8_linear.reference import Mxfp8LinearReference

__all__ = ["CONTRACTS", "MXFP8_LINEAR"]

_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_FINITE = FiniteDistribution()
_SCALES = LogUniformDistribution(log2_lo=-8, log2_hi=8)

MXFP8_LINEAR = OpContract(
    contract_id="mxfp8_linear@1.0",
    description=(
        "out[m, n] = sum_k x[m, k] * x_scale[m, k // 32] * w[n, k] * w_scale[n // 32, k // 32], in bf16: x and w "
        "fp8 e4m3, their scales ue8m0 (2**(byte - 127)), one per 1 x 32 of x and per 32 x 32 block of w."
    ),
    op_type="mxfp8_linear",
    axes={
        "m": axis("Rows in this call.", 1, 1 << 20, is_var=True),
        "n": axis("Output columns: the weight's rows.", 32, 262144, multiple_of=32),
        "k": axis("The reduction.", 128, 65536, multiple_of=128),
        "n_blocks": derived_axis("Rows of the weight's scales: one per 32 weight rows.", "n // 32"),
        "k_blocks": derived_axis("Scales per row: one per 32 columns of the reduction.", "k // 32"),
    },
    inputs={
        "x": TensorSpec(
            description="The activation, fp8 e4m3.",
            shape=("m", "k"),
            dtype=_FP8,
            distribution=_FINITE,
        ),
        "x_scale": TensorSpec(
            description="The activation's scale per 1 x 32.",
            shape=("m", "k_blocks"),
            dtype=_E8M0,
            distribution=_SCALES,
        ),
        "w": TensorSpec(
            description="The weight, [n, k] row-major (not preshuffled).",
            shape=("n", "k"),
            dtype=_FP8,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w_scale": TensorSpec(
            description="The weight's scale per 32 x 32 block, compact: one row per 32 weight rows.",
            shape=("n_blocks", "k_blocks"),
            dtype=_E8M0,
            distribution=_SCALES,
            lifetime="weight",
        ),
    },
    outputs={
        # The operands are exact; two correct kernels differ only in their fp32 summation order and the
        # one rounding to bf16.
        "out": TensorSpec(
            description="x @ w.T, dequantized, bf16.",
            shape=("m", "n"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            error_bounds=GEMM_BF16_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=Mxfp8LinearReference(),
    baseline=Mxfp8LinearBaseline(),
)

CONTRACTS = (MXFP8_LINEAR,)
