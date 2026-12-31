# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A batched MXFP8 linear: per group, fp8 e4m3 rows with a ue8m0 scale per 1 x 32 times the group's fp8 e4m3
weight with a ue8m0 scale per 32 x 32 block, bf16 out, token-major. sglang 1.0.0 runs it as DeepSeek-V4.1's
wo_a on ROCm (``deepseek_v4_wo_a_fp8._wo_a_bmm``, aiter's ``batched_gemm_a8w8_mxscale_bpreshuffle``), the
weight kept in aiter's (16, 16) shuffle."""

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
from aklr.plugins.sglang.layers.mxfp8_batched_linear.baseline import Mxfp8BatchedLinearBaseline
from aklr.plugins.sglang.layers.mxfp8_batched_linear.reference import Mxfp8BatchedLinearReference

__all__ = ["CONTRACTS", "MXFP8_BATCHED_LINEAR"]

_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_FINITE = FiniteDistribution()
_SCALES = LogUniformDistribution(log2_lo=-8, log2_hi=8)

MXFP8_BATCHED_LINEAR = OpContract(
    contract_id="mxfp8_batched_linear@1.0",
    description=(
        "out[m, g, n] = sum_k x[m, g, k] * x_scale[m, g, k // 32] * w[g, n, k] * w_scale[g, n // 32, k // 32], "
        "in bf16: x and w fp8 e4m3, their scales ue8m0 (2**(byte - 127)), one per 1 x 32 of x and per 32 x 32 "
        "block of each group's w; w stored per group in aiter's shuffle_weight(w, (16, 16)) order "
        "(w.is_shuffled), else row-major, its scales compact row-major."
    ),
    op_type="mxfp8_batched_linear",
    axes={
        "m": axis("Rows in this call.", 1, 1 << 20, is_var=True),
        "n_groups": axis("Groups: each a weight of its own on its slice of a row.", 1, 1024),
        # one scale per 32 x 32 block of the weight, which the (16, 16) shuffle tiles too
        "n": axis("Output columns of a group: its weight's rows.", 32, 262144, multiple_of=32),
        "k": axis("The reduction: a group's slice of a row.", 32, 65536, multiple_of=32),
        "n_blocks": derived_axis("Rows of a group's weight scales: one per 32 weight rows.", "n // 32"),
        "k_blocks": derived_axis(
            "Scales per row of a group: one per 32 columns of the reduction.", "k // 32"
        ),
    },
    inputs={
        "x": TensorSpec(
            description="The activation, fp8 e4m3, a row's groups side by side (sglang's [T, G, D]).",
            shape=("m", "n_groups", "k"),
            dtype=_FP8,
            distribution=_FINITE,
        ),
        "x_scale": TensorSpec(
            description="The activation's scale per 1 x 32 of each group, row-major.",
            shape=("m", "n_groups", "k_blocks"),
            dtype=_E8M0,
            distribution=_SCALES,
        ),
        "w": TensorSpec(
            description=(
                "The weights, one [n, k] per group, each in aiter's (16, 16) shuffle (sglang's wo_a weight), "
                "else row-major."
            ),
            shape=("n_groups", "n", "k"),
            dtype=_FP8,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w_scale": TensorSpec(
            description="Each group's weight scale per 32 x 32 block, compact row-major.",
            shape=("n_groups", "n_blocks", "k_blocks"),
            dtype=_E8M0,
            distribution=_SCALES,
            lifetime="weight",
        ),
    },
    outputs={
        # The operands are exact; two correct kernels differ only in their fp32 summation order and the
        # one rounding to bf16.
        "out": TensorSpec(
            description="Each group's x @ w.T, dequantized, bf16, token-major.",
            shape=("m", "n_groups", "n"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            error_bounds=GEMM_BF16_SNR,
        ),
    },
    # A registered contract's first variant is row_major; sglang's 32 x 32-block wo_a weight is always shuffled,
    # and w.is_shuffled tells the two apart, as for mxfp8_linear_preshuffled.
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
    reference=Mxfp8BatchedLinearReference(),
    baseline=Mxfp8BatchedLinearBaseline(),
)

CONTRACTS = (MXFP8_BATCHED_LINEAR,)
