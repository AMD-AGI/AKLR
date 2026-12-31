# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's dense MXFP8 linear on gfx950's aiter route (``aiter_mxfp8_blockscaled_linear``, taken with
``--fp8-gemm-backend aiter``) on a weight sglang keeps in aiter's (16, 16) shuffle (``weight_preshuffled``:
``SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE``, n a multiple of 16, k of 32): an activation in fp8 e4m3 with a ue8m0
scale per 1 x 32, times the fp8 e4m3 weight with a ue8m0 scale per 32 x 32 block, bf16 out. The math is
``mxfp8_linear``'s; the weight's bytes are in another order. DeepSeek-V4.1-Flash's dense projections run it,
its Engram layers' wkv projection included."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    GEMM_BF16_SNR,
    DType,
    FiniteDistribution,
    LogUniformDistribution,
    Preshuffle,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.layers.mxfp8_linear_preshuffled.baseline import Mxfp8LinearPreshuffledBaseline
from aklr.plugins.sglang.layers.mxfp8_linear_preshuffled.reference import Mxfp8LinearPreshuffledReference

__all__ = ["CONTRACTS", "MXFP8_LINEAR_PRESHUFFLED"]

_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_FINITE = FiniteDistribution()
_SCALES = LogUniformDistribution(log2_lo=-8, log2_hi=8)

MXFP8_LINEAR_PRESHUFFLED = OpContract(
    contract_id="mxfp8_linear_preshuffled@1.0",
    description=(
        "out[m, n] = sum_k x[m, k] * x_scale[m, k // 32] * w[n, k] * w_scale[n // 32, k // 32], in bf16: x and w "
        "fp8 e4m3, their scales ue8m0 (2**(byte - 127)), one per 1 x 32 of x and per 32 x 32 block of w; w "
        "stored in aiter's shuffle_weight(w, (16, 16)) order (w.is_shuffled), else row-major, its scales "
        "compact row-major."
    ),
    op_type="mxfp8_linear_preshuffled",
    axes={
        "m": axis("Rows in this call.", 1, 1 << 20, is_var=True),
        # sglang shuffles an [n, k] weight with n % 16 == 0 and k % 32 == 0 (aiter_preshuffle_supported)
        "n": axis("Output columns: the weight's rows.", 16, 262144, multiple_of=16),
        "k": axis("The reduction.", 32, 65536, multiple_of=32),
        "n_blocks": derived_axis(
            "Rows of the weight's scales: one per 32 weight rows, the last one partial when n is not a multiple "
            "of 32.",
            "ceil_div(n, 32)",
        ),
        "k_blocks": derived_axis("Scales per row: one per 32 columns of the reduction.", "k // 32"),
    },
    inputs={
        "x": TensorSpec(
            description="The activation, fp8 e4m3, row-major.",
            shape=("m", "k"),
            dtype=_FP8,
            distribution=_FINITE,
        ),
        "x_scale": TensorSpec(
            description="The activation's scale per 1 x 32, row-major.",
            shape=("m", "k_blocks"),
            dtype=_E8M0,
            distribution=_SCALES,
        ),
        "w": TensorSpec(
            description="The weight, [n, k], in aiter's (16, 16) shuffle (sglang's layer.weight), else row-major.",
            shape=("n", "k"),
            dtype=_FP8,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w_scale": TensorSpec(
            description=(
                "The weight's scale per 32 x 32 block, compact row-major: one row per 32 weight rows "
                "(sglang's weight_scale_mx_e8m0)."
            ),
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
    # A registered contract's first variant is row_major; the route sends a plain weight to mxfp8_linear,
    # whose schemas serve it, and only a shuffled one here. w.is_shuffled tells them apart, as for gemm_a8w8.
    layout_variants=LayoutVariantsSpec(
        by_name={
            name: LayoutVariant(
                layouts={"w": Preshuffle(tile=(16, 16))} if shuffled else {},
                detect_facts=(
                    LayoutFact(location="tensor_attr", name="w.is_shuffled", expected_value=shuffled),
                ),
            )
            for name, shuffled in (("row_major", False), ("shuffled_16x16", True))
        }
    ),
    reference=Mxfp8LinearPreshuffledReference(),
    baseline=Mxfp8LinearPreshuffledBaseline(),
)

CONTRACTS = (MXFP8_LINEAR_PRESHUFFLED,)
