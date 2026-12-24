# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, ToleranceBound
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.sglang.layers.mla_pad_fp8.baseline import MlaPadFp8Baseline
from aklr.plugins.sglang.layers.mla_pad_fp8.reference import PADDED_HEADS, MlaPadFp8Reference

__all__ = ["CONTRACTS", "MLA_PAD_FP8"]

MLA_PAD_FP8 = OpContract(
    contract_id="mla_pad_fp8@1.0",
    description=(
        "A query, key or value of the aiter MLA prefill, from the heads a rank holds to the "
        f"{PADDED_HEADS} the fp8 kernel runs on, in float8_e4m3fn: head h of out is head h mod n_heads of x, each value "
        "cast as torch casts it (to nearest, ties to even; past the type's range its NaN code). sglang 1.0.0 does it "
        "in three launches: its pad_heads (x.repeat on the heads, cut at the count, made contiguous) and the cast."
    ),
    op_type="mla_pad_fp8",
    axes={
        "n_tokens": axis("Rows of x: the prefill's tokens.", 1, 65536, is_var=True),
        "n_heads": axis("Heads a token has on this rank.", 1, PADDED_HEADS),
        "head_dim": axis("Values a head.", 1, 1024),
    },
    inputs={
        "x": TensorSpec(
            description="One head's values after another's, token after token.",
            shape=("n_tokens", "n_heads", "head_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="Head h mod n_heads of x as head h, in float8_e4m3fn.",
            shape=("n_tokens", PADDED_HEADS, "head_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=MlaPadFp8Reference(),
    baseline=MlaPadFp8Baseline(),
)

CONTRACTS = (MLA_PAD_FP8,)
