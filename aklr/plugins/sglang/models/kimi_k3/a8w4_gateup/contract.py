# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gate-up of Kimi-K3's large-batch routed experts, exactly ``k3_a8w4_gfx950._gateup``'s inputs and outputs.

The sorted arrays are aiter's moe_sorting of the batch's routes in blocks of 64 rows. A contract's inputs are drawn
each on its own, so a drawn call has every sorted row a route of its own (any token, slot 0) and every block its
own expert: a valid sort, whose rows are all in use."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    GateUpInterleavedScales,
    GateUpInterleavedWeight,
    IntRangeDistribution,
    LogUniformDistribution,
    SqnrBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.models.kimi_k3.a8w4_gateup.baseline import KimiK3A8w4GateupBaseline
from aklr.plugins.sglang.models.kimi_k3.a8w4_gateup.reference import KimiK3A8w4GateupReference

__all__ = ["CONTRACTS", "KIMI_K3_A8W4_GATEUP"]

_E4M3 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_I32 = DTypeSpec(any_of=(DType.INT32,))

KIMI_K3_A8W4_GATEUP = OpContract(
    contract_id="kimi_k3_a8w4_gateup@1.0",
    description=(
        "SGLang 1.0.0's k3_a8w4_gfx950._gateup on gfx950: a holds the tokens' routed input in MXFP8 (e4m3, one e8m0 "
        "scale per 32 columns), w13 each expert's gate and up rows in MXFP4 as aiter's a8w4 experts are preshuffled, "
        "gate and up interleaved. sorted_ids, expert_ids and num_valid are aiter's sort of the batch's routes in "
        "blocks of 64 rows: a sorted row is token | slot << 24. For each row r below num_valid[0] whose token is "
        "below n_tokens, with e = expert_ids[r // 64] and x the token's row of a decoded to float32: (g, u) = "
        "x @ W13[e]^T, each dot product summed in float32, W13[e] the expert's decoded weights, gate rows then up "
        "rows; h = 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25) in float32; inter[r] is h in MXFP8, each 32 columns "
        "scaled by inter_scale[r], the smallest power of two that is at least max(|h|, 1e-10) / 448 over those "
        "columns, rounded once. Other rows are not read by the callers."
    ),
    op_type="a8w4_gateup",
    axes={
        "n_tokens": axis("Tokens whose routed input a holds.", 64, 65536, is_var=True),
        "sort_rows": axis(
            "Rows of the sorted arrays: 64 times the blocks in use.",
            64,
            4194304,
            multiple_of=64,
            is_var=True,
            any_size=True,
        ),
        "hidden": axis("Width of the routed input.", 32, 16384, multiple_of=32),
        "n_experts": axis("Routed experts.", 1, 4096),
        "inter_dim": axis("Routed expert intermediate size on this rank.", 32, 16384, multiple_of=32),
        "sort_blocks": axis("64-row blocks of the sorted arrays.", 1, 65536, is_var=True, any_size=True),
        "gate_up_rows": derived_axis("w13 rows of one expert: gate, then up.", "2 * inter_dim"),
        "scale_cols": derived_axis("a's and w13's scale columns.", "hidden // 32"),
        "inter_blocks": derived_axis("inter's scale columns.", "inter_dim // 32"),
        "sort_counts": axis("num_valid's two counts.", 2, 2),
    },
    constraints=("sort_blocks * 64 == sort_rows",),
    inputs={
        "a": TensorSpec(
            description="The routed input of each token in MXFP8.",
            shape=("n_tokens", "hidden"),
            dtype=_E4M3,
            distribution=FiniteDistribution(),
        ),
        "a_scale": TensorSpec(
            description="One scale per 32 columns of a, per token.",
            shape=("n_tokens", "scale_cols"),
            dtype=_E8M0,
            distribution=LogUniformDistribution(log2_lo="-10", log2_hi="-4"),
        ),
        "w13": TensorSpec(
            description="Gate and up weights per expert: gate rows, then up rows.",
            shape=("n_experts", "gate_up_rows", "hidden"),
            dtype=DTypeSpec(any_of=(DType.FLOAT4_E2M1,)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "w13_scale": TensorSpec(
            description="Per 1 x 32 block of w13.",
            shape=("n_experts", "gate_up_rows", "scale_cols"),
            dtype=_E8M0,
            distribution=LogUniformDistribution(log2_lo="-11", log2_hi="-5"),
            lifetime="weight",
        ),
        "sorted_ids": TensorSpec(
            description="Per sorted row: token | slot << 24 of its route.",
            shape=("sort_rows",),
            dtype=_I32,
            distribution=IntRangeDistribution(lo="0", hi="n_tokens - 1"),
        ),
        "expert_ids": TensorSpec(
            description="Per 64-row block in use: its expert.",
            shape=("sort_blocks",),
            dtype=_I32,
            distribution=IntRangeDistribution(lo="0", hi="n_experts - 1"),
        ),
        "num_valid": TensorSpec(
            description="The sorted rows in use (padding rows counted), then n_tokens; only the first is read.",
            shape=("sort_counts",),
            dtype=_I32,
            distribution=IntRangeDistribution(lo="sort_rows", hi="sort_rows"),
        ),
    },
    outputs={
        "inter": TensorSpec(
            description="The gate-up's output in MXFP8, in sorted-row order.",
            shape=("sort_rows", "inter_dim"),
            dtype=_E4M3,
            error_bounds=SqnrBound(min_sqnr_db=30.0),
        ),
        "inter_scale": TensorSpec(
            description="One scale per 32 columns of inter, one row after another.",
            shape=("sort_rows", "inter_blocks"),
            dtype=_E8M0,
            error_bounds=SqnrBound(min_sqnr_db=30.0),
        ),
    },
    # row-major, or as SGLang holds the experts for aiter's a8w4 path, the layout its _gateup takes
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(
                layouts={},
                detect_facts=(
                    LayoutFact(location="tensor_attr", name="w13.is_shuffled", expected_value=False),
                    LayoutFact(location="tensor_attr", name="w13_scale.ndim", expected_value=3),
                ),
            ),
            "gate_up_interleaved": LayoutVariant(
                layouts={
                    "w13": GateUpInterleavedWeight(gate_up=True),
                    "w13_scale": GateUpInterleavedScales(gate_up=True),
                },
                detect_facts=(
                    LayoutFact(location="tensor_attr", name="w13.is_shuffled", expected_value=True),
                    LayoutFact(location="tensor_attr", name="w13_scale.ndim", expected_value=2),
                ),
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=KimiK3A8w4GateupReference(),
    baseline=KimiK3A8w4GateupBaseline(),
)

CONTRACTS = (KIMI_K3_A8W4_GATEUP,)
