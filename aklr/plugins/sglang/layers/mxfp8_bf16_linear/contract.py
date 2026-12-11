# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A dense linear on MXFP8 weights with bf16 activations, as sglang's ``dot_scaled_mxfp8_blockscaled_linear``
computes it on gfx950 (every MXFP8 checkpoint's dense linears there: qkv, o_proj, the dense and shared-expert
MLPs). The op takes the bf16 rows and quantizes them itself; a linear whose input arrives already quantized to
MXFP8, with its scales, is another op."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    GEMM_FP8_E4M3_SNR,
    DType,
    FiniteDistribution,
    LogUniformDistribution,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.layers.mxfp8_bf16_linear.baseline import Mxfp8Bf16LinearBaseline
from aklr.plugins.sglang.layers.mxfp8_bf16_linear.reference import Mxfp8Bf16LinearReference

__all__ = ["CONTRACTS", "MXFP8_BF16_LINEAR"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))

MXFP8_BF16_LINEAR = OpContract(
    contract_id="mxfp8_bf16_linear@1.0",
    description=(
        "out = x_q @ w.T, rounded to bf16: x's bf16 rows quantized per 32 columns to fp8 e4m3 at a "
        "power-of-two scale, the smallest >= the 32 values' amax / 448 (amax floored at 1e-30, the e8m0 "
        "exponent clamped to [0, 254]; codes x / scale clamped to +-448), as sglang quantizes them; w the "
        "fp8 e4m3 weight times its e8m0 scale per 32 columns; the products summed in float32."
    ),
    op_type="mxfp8_bf16_linear",
    axes={
        "m": axis("Rows: the tokens of this call.", 1, 65536, is_var=True),
        "n": axis("Output columns: the weight's rows on this rank.", 32, 65536, multiple_of=32),
        # sglang's dot_scaled branch; it dequantizes a weight of other k to bf16 instead
        "k": axis("Reduction length.", 128, 65536, multiple_of=128),
        "k_groups": derived_axis("Weight scales per row: one per 32 columns.", "k // 32"),
    },
    inputs={
        "x": TensorSpec(
            description="The activations, bf16 rows, quantized inside the op.",
            shape=("m", "k"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "weight": TensorSpec(
            description="The fp8 e4m3 weight, (n, k) row-major as sglang holds it (layer.weight).",
            shape=("n", "k"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "weight_scale": TensorSpec(
            description=(
                "The weight's e8m0 scale per 1 x 32, (n, k / 32) row-major: sglang's weight_scale_inv bytes."
            ),
            shape=("n", "k_groups"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E8M0,)),
            distribution=LogUniformDistribution(log2_lo="-8", log2_hi="8"),
            lifetime="weight",
        ),
    },
    outputs={
        # Two correct kernels sum the float32 products in other orders, and may put a group whose amax sits
        # on a power-of-two boundary at the next scale: main's fp8 GEMMs' bound leaves room for both.
        "out": TensorSpec(
            description="x_q @ w.T in float32, rounded to bf16.",
            shape=("m", "n"),
            dtype=_BF16,
            error_bounds=GEMM_FP8_E4M3_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=Mxfp8Bf16LinearReference(),
    baseline=Mxfp8Bf16LinearBaseline(),
)

CONTRACTS = (MXFP8_BF16_LINEAR,)
