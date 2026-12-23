# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DFlash2 draft grouped convolution (K3.1 draft: hidden_size 7168, group_size 16, 448 groups, taps 2, block 5).

SGLang's committed fused grouped-conv kernels require a power-of-two group count, so K3.1's 448 groups (64 * 7)
fall back to torch.compile `_grouped_conv`; these contracts cover the two fused launches with a masked group axis.
"""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    LogUniformDistribution,
    ToleranceBound,
)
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
from aklr.plugins.sglang.models.dflash_conv.baseline import (
    DFlashConvFinishBaseline,
    DFlashConvPrepareBaseline,
)
from aklr.plugins.sglang.models.dflash_conv.reference import (
    DFlashConvFinishReference,
    DFlashConvPrepareReference,
)

__all__ = ["CONTRACTS", "DFLASH_CONV_PREPARE", "DFLASH_CONV_FINISH"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_BOUND = ToleranceBound(absolute_tolerance=1e-2, relative_tolerance=2**-6)
_EXACT = ToleranceBound(absolute_tolerance=0.0, relative_tolerance=0.0)
_AXES = {
    "n_tokens": axis(
        "Draft rows: batch * block_size (K3.1 recipe, 5..240 in steps of 5).",
        5,
        240,
        multiple_of=5,
        is_var=True,
    ),
    "hidden_size": axis("Draft hidden size, K3.1 DFlash2 7168.", 7168, 7168),
    "num_groups": axis("Convolution groups, K3.1 7168/16 = 448.", 448, 448),
    "taps": axis("Convolution taps, K3.1 2.", 2, 2),
    "coeff_cols": derived_axis("Projection columns: 2 * taps * num_groups.", "2 * taps * num_groups"),
}
_X = TensorSpec(
    description="Sublayer input rows [n_tokens, hidden_size] bf16.",
    shape=("n_tokens", "hidden_size"),
    dtype=_BF16,
    distribution=FiniteDistribution(),
)
_BASE = TensorSpec(
    description="One side of the base kernel [taps, hidden_size] bf16.",
    shape=("taps", "hidden_size"),
    dtype=_BF16,
    distribution=FiniteDistribution(),
    lifetime="weight",
)
_COEFF = TensorSpec(
    description="The projection GEMM output [n_tokens, 2*taps*num_groups] bf16 in [side, tap, group] layout.",
    shape=("n_tokens", "coeff_cols"),
    dtype=_BF16,
    distribution=FiniteDistribution(),
)
_D1 = TensorSpec(
    description="Side-1 deltas [n_tokens, taps, num_groups] bf16 kept for the finish call.",
    shape=("n_tokens", "taps", "num_groups"),
    dtype=_BF16,
    distribution=FiniteDistribution(),
)
_OUT = TensorSpec(
    description="The side-0 convolved rows [n_tokens, hidden_size] bf16.",
    shape=("n_tokens", "hidden_size"),
    dtype=_BF16,
    error_bounds=_BOUND,
)
_FINISH_COEFF = TensorSpec(
    description="Side-1 deltas [n_tokens, taps, num_groups] bf16 from prepare.",
    shape=("n_tokens", "taps", "num_groups"),
    dtype=_BF16,
    distribution=FiniteDistribution(),
)
_RESIDUAL = TensorSpec(
    description="Residual rows [n_tokens, hidden_size] bf16.",
    shape=("n_tokens", "hidden_size"),
    dtype=_BF16,
    distribution=FiniteDistribution(),
)
_WEIGHT = TensorSpec(
    description="RMSNorm weight [hidden_size] bf16.",
    shape=("hidden_size",),
    dtype=_BF16,
    distribution=LogUniformDistribution(log2_lo=-1, log2_hi=0.58),
    lifetime="weight",
)
_BLOCK_SIZE = ScalarSpec(
    description="Draft block size, K3.1 5.",
    dtype=DType.INT32,
    values=(5,),
    default=5,
)
_EPS = ScalarSpec(
    description="RMSNorm epsilon, K3.1 draft 1e-5.",
    dtype=DType.FLOAT32,
    interval=(9.999999e-6, 1.000001e-5),
    default=1e-5,
)

DFLASH_CONV_PREPARE = OpContract(
    contract_id="dflash_conv_prepare@1.0",
    description=(
        "DFlash2 draft grouped convolution side 0 (input): out[t] = sum_j (base0[j] + delta[t, j, g]) * x[t-j] "
        "inside the block, in FP32 with tap 1's product rounded and tap 0's fused into the sum, rounded to bf16; "
        "delta is the projection's [side, tap, group] slice rounded bf16. Also returns side-1 deltas d1 in the same layout."
    ),
    op_type="dflash_conv",
    axes=_AXES,
    inputs={"coeff": _COEFF, "x": _X, "base0": _BASE, "block_size": _BLOCK_SIZE},
    outputs={
        "out": _OUT,
        "d1": TensorSpec(
            description="Side-1 deltas bf16.",
            shape=("n_tokens", "taps", "num_groups"),
            dtype=_BF16,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=DFlashConvPrepareReference(),
    baseline=DFlashConvPrepareBaseline(),
)

DFLASH_CONV_FINISH = OpContract(
    contract_id="dflash_conv_finish_add_rmsnorm@1.0",
    description=(
        "DFlash2 draft grouped convolution side 1 (output): conv[t] = sum_j (base1[j] + d1[t, j, g]) * x[t-j] in "
        "FP32 with tap 1's product rounded and tap 0's fused into the sum, rounded to bf16; s = conv.float() + residual.float(); residual_out = bf16(s); out = "
        "RMSNorm(s, weight, eps) using the FP32 s (not the rounded residual_out), rounded to bf16."
    ),
    op_type="dflash_conv",
    axes=_AXES,
    inputs={
        "x": _X,
        "d1": _FINISH_COEFF,
        "base1": _BASE,
        "residual": _RESIDUAL,
        "weight": _WEIGHT,
        "eps": _EPS,
        "block_size": _BLOCK_SIZE,
    },
    outputs={
        "out": TensorSpec(
            description="RMSNorm output bf16 [n_tokens, hidden_size].",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            error_bounds=_BOUND,
        ),
        "residual_out": TensorSpec(
            description="Residual after conv + residual bf16.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            error_bounds=_BOUND,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=DFlashConvFinishReference(),
    baseline=DFlashConvFinishBaseline(),
)

CONTRACTS = (DFLASH_CONV_PREPARE, DFLASH_CONV_FINISH)
