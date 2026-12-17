# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts on one expert-parallel rank, as vLLM runs them on ROCm through amd_kernels
(``AkrExperts.__call__``, ``models/ergo/amd/ops/moe.py``): the rank's gate-only ReLU² experts on the router's MXFP8
rows, each route's output RMS-normalized with its expert's own scale, the routes weighted and summed, before the
all-reduce. amd_kernels runs it as a sort launch and an experts launch (``relu2_norm_experts``); the op is the two."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    MOE_MXFP8_SNR,
    DType,
    FiniteDistribution,
    GateUpInterleavedScales,
    GateUpInterleavedWeight,
    IntRangeDistribution,
    LogUniformDistribution,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.vllm.models.ergo.routed_experts.baseline import ErgoRoutedExpertsBaseline
from aklr.plugins.vllm.models.ergo.routed_experts.reference import ErgoRoutedExpertsReference

__all__ = ["CONTRACTS", "ERGO_ROUTED_EXPERTS"]

_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_FINITE = FiniteDistribution()


def _e8m0_scales(fan_in: str) -> LogUniformDistribution:
    """One per 1 x 32 block, around 1 / sqrt(fan-in), as the MXFP4 experts' contracts draw them."""
    return LogUniformDistribution(
        log2_lo=f"-5 - bit_length({fan_in}) // 2", log2_hi=f"1 - bit_length({fan_in}) // 2"
    )


def _facts(scale_rank: int) -> tuple[LayoutFact, ...]:
    return tuple(
        LayoutFact(location="tensor_attr", name=f"{n}.ndim", expected_value=scale_rank)
        for n in ("w1_scale", "w2_scale")
    )


def _weight(description: str, shape: tuple, dtype: DTypeSpec, distribution=_FINITE) -> TensorSpec:
    return TensorSpec(
        description=description, shape=shape, dtype=dtype, distribution=distribution, lifetime="weight"
    )


ERGO_ROUTED_EXPERTS = OpContract(
    contract_id="ergo_routed_experts@1.0",
    description=(
        "One expert-parallel rank's routed experts. A route k of a row is the rank's when e = topk_ids[:, k] - "
        "expert_offset is in [0, n_experts). For such a route: g = x @ w1[e].T in float32, with x the MXFP8 rows "
        "(x_codes at x_scales, one e8m0 per 1 x 32) and w1 MXFP4 (one e8m0 per 1 x 32); act = relu(g)**2 in float32, "
        "quantized to MXFP8 per 1 x 32 (the scale the exponent of ceil_pow2(amax / 448), at least 2**-126, the codes "
        "e4m3 to nearest even, saturating); y = bf16(act @ w2[e].T) with w2 MXFP4; the route's slot is "
        "bf16(y * rsqrt(mean(y**2) + eps) * norm_scale[e]), the mean over the row in float32. out = bf16(the sum "
        "over the row's routes in route order of topk_weights[:, k] * slot, in float32); the other routes add "
        "nothing, so a row without a route of the rank's is zeros."
    ),
    op_type="routed_experts",
    axes={
        "n_tokens": axis("Rows of the step: a decode step's, or a prefill step's.", 1, 32768, is_var=True),
        "topk": axis("Routes per row.", 1, 32),
        "model_dim": axis("The experts' hidden size.", 256, 16384, multiple_of=256),
        "inter_dim": axis("Expert intermediate size on this rank.", 256, 16384, multiple_of=256),
        "n_experts": axis("Experts this rank holds: w1's and w2's.", 1, 64),
        "model_blocks": derived_axis("Scale columns of a model_dim row.", "model_dim // 32"),
        "inter_blocks": derived_axis("Scale columns of an inter_dim row.", "inter_dim // 32"),
    },
    inputs={
        "x_codes": TensorSpec(
            description="The router's MXFP8 rows: e4m3 codes.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=_FINITE,
        ),
        "x_scales": TensorSpec(
            description="One e8m0 per 1 x 32 block of x_codes.",
            shape=("n_tokens", "model_blocks"),
            dtype=_E8M0,
            # rows about N(0, 1): codes up to 448 at about 2**-7
            distribution=LogUniformDistribution(log2_lo="-9", log2_hi="-6"),
        ),
        "w1": _weight(
            "Each expert's up projection (gate-only: no gate rows).",
            ("n_experts", "inter_dim", "model_dim"),
            _FP4,
        ),
        "w1_scale": _weight(
            "Per 1 x 32 block of w1.",
            ("n_experts", "inter_dim", "model_blocks"),
            _E8M0,
            _e8m0_scales("model_dim"),
        ),
        "w2": _weight("Each expert's down projection.", ("n_experts", "model_dim", "inter_dim"), _FP4),
        "w2_scale": _weight(
            "Per 1 x 32 block of w2.",
            ("n_experts", "model_dim", "inter_blocks"),
            _E8M0,
            _e8m0_scales("inter_dim"),
        ),
        "topk_weights": TensorSpec(
            description="Each route's router weight.",
            shape=("n_tokens", "topk"),
            dtype=_FP32,
            distribution=_FINITE,
        ),
        "topk_ids": TensorSpec(
            description="Each row's routed experts, distinct within a row: the group's ids.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # an EP8 group's ids (Ergo's 256 experts at 32 a rank): about one route in eight the rank's
            distribution=IntRangeDistribution(lo="0", hi="8 * n_experts - 1", distinct=True),
        ),
        "norm_scale": _weight(
            "Each expert's output RMSNorm scale.",
            ("n_experts", "model_dim"),
            _FP32,
            # an RMSNorm's weight: about [0.5, 1.5]
            LogUniformDistribution(log2_lo="-1", log2_hi="0.58"),
        ),
        "eps": ScalarSpec(
            description="The output RMSNorm's epsilon.",
            dtype=DType.FLOAT32,
            interval=(0.0, 1e-3),
            default=1e-12,
        ),
        "expert_offset": ScalarSpec(
            description="The group id of this rank's first expert: its experts are one block of ids.",
            dtype=DType.INT32,
            # every rank of an EP8 group of 32 experts a rank: a call's key holds only these
            values=(0, 32, 64, 96, 128, 160, 192, 224),
            default=0,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The rank's routed rows, before the all-reduce over the ranks.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            # MXFP8 activations requantized between the projections: an act a kernel sums in another order may take
            # the next e4m3 code, and a slot near a bf16 tie the next value
            error_bounds=MOE_MXFP8_SNR,
        )
    },
    # row-major, or as vLLM holds the experts for AITER's MXFP4 MoE and amd_kernels reads them in place:
    # shuffle_weight_a16w4 and shuffle_scale_a16w4 without gate-up interleave, the scales stored 2-D (amd_kernels'
    # weights are views of vLLM's, so the scales' rank is the fact both keep)
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(layouts={}, detect_facts=_facts(3)),
            "a16w4_shuffled": LayoutVariant(
                layouts={
                    "w1": GateUpInterleavedWeight(gate_up=False),
                    "w2": GateUpInterleavedWeight(gate_up=False),
                    "w1_scale": GateUpInterleavedScales(gate_up=False),
                    "w2_scale": GateUpInterleavedScales(gate_up=False),
                },
                detect_facts=_facts(2),
            ),
        }
    ),
    # Bounded, not bitwise: the projections' sums are in the kernels' order.
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=ErgoRoutedExpertsReference(),
    baseline=ErgoRoutedExpertsBaseline(),
)

CONTRACTS = (ERGO_ROUTED_EXPERTS,)
