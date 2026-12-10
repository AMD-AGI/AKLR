# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The GEMM of vLLM's MXFP8 linear on ROCm (``RocmDotScaledMxfp8LinearKernel``, ``kernels/linear/mxfp8/
rocm_native.py``): an fp8 e4m3 activation, quantized ahead with an e8m0 scale per 32 values of a row, times an fp8
e4m3 weight with its e8m0 scale per 32 values of a weight row (MiniMax-M3.1's checkpoints), summed in float32.
MiniMax-M3.1-Flash's attention and dense MLP projections, and its shared experts, all run it."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import GEMM_FP8_E4M3_SNR, DType, FiniteDistribution, LogUniformDistribution
from aklr.core.contract.spec import (
    CompareSpec,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.layers.mxfp8_gemm.baseline import Mxfp8GemmBaseline
from aklr.plugins.vllm.layers.mxfp8_gemm.reference import Mxfp8GemmReference

__all__ = ["CONTRACTS", "MXFP8_GEMM"]

_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_FINITE = FiniteDistribution()
_E8M0_SCALES = LogUniformDistribution(log2_lo="-8", log2_hi="8")

MXFP8_GEMM = OpContract(
    contract_id="mxfp8_gemm@1.0",
    description=(
        "MXFP8 gemm: out = (a * a_scale) @ (b * b_scale).T, each scale an e8m0 power of two that multiplies the 32 "
        "values of its row it sits over along k, the products summed in float32 and rounded to out's dtype."
    ),
    op_type="mxfp8_gemm",
    axes={
        "m": axis("Tokens.", 1, 2**20, is_var=True, any_size=True),
        "n": axis("Output columns.", 16, 262144, multiple_of=16),
        # dot_scaled steps through k by 128
        "k": axis("Reduction length.", 128, 65536, multiple_of=128),
        "scale_columns": derived_axis("Scale columns.", "k // 32"),
    },
    inputs={
        "a": TensorSpec(
            description="Activations, quantized.", shape=("m", "k"), dtype=_FP8, distribution=_FINITE
        ),
        "a_scale": TensorSpec(
            description="Per 1 x 32 block of a.",
            shape=("m", "scale_columns"),
            dtype=_E8M0,
            distribution=_E8M0_SCALES,
        ),
        "b": TensorSpec(
            description="Weights, (n, k).",
            shape=("n", "k"),
            dtype=_FP8,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "b_scale": TensorSpec(
            description="Per 1 x 32 block of b.",
            shape=("n", "scale_columns"),
            dtype=_E8M0,
            distribution=_E8M0_SCALES,
            lifetime="weight",
        ),
    },
    outputs={
        "out": TensorSpec(
            description="a @ b.T, scaled.",
            shape=("m", "n"),
            dtype=DTypeSpec(
                any_of=(DType.BFLOAT16, DType.FLOAT16), default=DType.BFLOAT16, param_name="out_dtype"
            ),
            error_bounds=GEMM_FP8_E4M3_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(),
    reference=Mxfp8GemmReference(),
    baseline=Mxfp8GemmBaseline(),
)

CONTRACTS = (MXFP8_GEMM,)
