# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    PermutationDistribution,
    StridedRows,
    ToleranceBound,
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
    attr,
    axis,
)
from aklr.plugins.sglang.layers.moe_topk.baseline import DeepseekV4RouterBaseline, KimiK3RouterBaseline
from aklr.plugins.sglang.layers.moe_topk.reference import DeepseekV4RouterReference, KimiK3RouterReference

__all__ = ["CONTRACTS", "DEEPSEEK_V4_ROUTER", "KIMI_K3_ROUTER"]

_FLOAT32_LARGEST = DTYPE_TRAITS["float32"].largest_finite_value

DEEPSEEK_V4_ROUTER = OpContract(
    contract_id="deepseek_v4_router@1.0",
    description=(
        "sglang's select_experts on ROCm for a sqrtsoftplus router whose shared experts are fused "
        "into the top-k (DeepSeek-V4): each token's n_slots - n_shared experts by sqrt(softplus(router_logits)) "
        "+ correction_bias, weighed with the unbiased scores, divided by their sum when "
        "renormalize, times routed_scaling_factor; then n_shared columns of shared experts "
        "n_experts + s at weight shared_scale. Rows at or past num_token_non_padded, when given, "
        "keep the shared ids and take routed ids 0 and weights 0."
    ),
    op_type="moe_topk",
    axes={
        "n_tokens": axis("Tokens routed in this call.", 1, 65536, is_var=True),
        "n_experts": axis("Routed experts scored per token.", 1, 1024),
        "n_slots": axis("Experts per token: the routed ones, then the n_shared shared ones.", 2, 64),
    },
    attrs={
        "n_shared": attr(
            "Shared experts appended to every token, after its n_slots - n_shared routed ones.",
            1,
            param_name="n_shared",
        ),
        "renormalize": attr(
            "Whether the routed weights are divided by their sum.",
            True,
            False,
            param_name="renormalize",
        ),
        "has_num_token_non_padded": attr(
            "Whether num_token_non_padded is passed.", False, True, default=False, abbrev="padded"
        ),
    },
    # aiter's wave64 topk_gating sorts 1, 2, 4 or 6 experts per lane
    constraints=(
        "n_slots - n_shared <= n_experts",
        "n_experts == 64 or n_experts == 128 or n_experts == 256 or n_experts == 384",
    ),
    inputs={
        "router_logits": TensorSpec(
            description="Router logits per token.",
            shape=("n_tokens", "n_experts"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16, DType.FLOAT32)),
            # Ties on the biased score are possible: no tie-free bf16 distribution yet.
            distribution=FiniteDistribution(),
        ),
        "correction_bias": TensorSpec(
            description="Per-expert bias added to the scores for selection only.",
            shape=("n_experts",),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16, DType.FLOAT32)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "num_token_non_padded": TensorSpec(
            description="Rows that are real tokens; later rows are padding.",
            shape=(1,),
            # sglang's eager calls pass a 0-d tensor, its graphs a (1,) buffer
            can_squeeze=True,
            dtype=DTypeSpec(any_of=(DType.INT32, DType.INT64)),
            present_when="has_num_token_non_padded",
            distribution=IntRangeDistribution(lo=0, hi="n_tokens"),
        ),
        "routed_scaling_factor": ScalarSpec(
            description="Multiplies every routed weight.",
            dtype=DType.FLOAT32,
            interval=(-_FLOAT32_LARGEST, _FLOAT32_LARGEST),
            default=1.0,
        ),
        "shared_scale": ScalarSpec(
            description="The weight of every shared expert column.",
            dtype=DType.FLOAT32,
            interval=(-_FLOAT32_LARGEST, _FLOAT32_LARGEST),
            default=1.0,
        ),
    },
    outputs={
        "topk_weights": TensorSpec(
            description=(
                "Per token: the routed experts' unbiased scores, renormalized and scaled, then "
                "shared_scale per shared expert; 0 on padded rows."
            ),
            shape=("n_tokens", "n_slots"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            error_bounds=ToleranceBound(absolute_tolerance=1e-4, relative_tolerance=1e-4),
        ),
        "topk_ids": TensorSpec(
            description=(
                "Per token: the routed experts by descending biased score (0 on padded rows), "
                "then shared experts n_experts .. n_experts + n_shared - 1."
            ),
            shape=("n_tokens", "n_slots"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=DeepseekV4RouterReference(),
    baseline=DeepseekV4RouterBaseline(),
)


def _storage_facts(value: str) -> tuple[LayoutFact, ...]:
    return (LayoutFact(location="arg", name="storage", expected_value=value),)


KIMI_K3_ROUTER = OpContract(
    contract_id="kimi_k3_router@1.0",
    description=(
        "Kimi-K3's router as sglang 0.5.24's route_radix4 computes it on ROCm (896 experts, top 16, ungrouped): "
        "each token's experts rank by sigmoid(router_logits) + correction_bias, the sigmoid "
        "1 / (1 + 2^(-x log2(e))), a NaN ranking below every number and experts of equal value in aiter's wave64 "
        "traversal order (route_radix4's tie priority); topk_ids are the 16 highest first, topk_weights their "
        "unbiased sigmoids times routed_scaling_factor, divided by their sum when renormalize (by 1 when the sum is "
        "not positive)."
    ),
    op_type="moe_topk",
    axes={
        "n_tokens": axis("Tokens routed in this call.", 1, 1024, is_var=True),
        "n_experts": axis("Routed experts scored per token: Kimi-K3's 896.", 896, 896),
        "topk": axis("Experts per token: Kimi-K3's 16.", 16, 16),
    },
    attrs={
        "renormalize": attr(
            "Whether the weights are divided by their sum.",
            True,
            False,
            param_name="renormalize",
            abbrev="renorm",
        ),
    },
    inputs={
        "router_logits": TensorSpec(
            description=(
                "Router logits per token: the router columns of Kimi-K3's fused front GEMM output, rows any "
                "distance apart (the 1 is a heads dimension of one, for the strided-rows layout)."
            ),
            shape=("n_tokens", 1, "n_experts"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            # distinct logits a row; with biases of the model's size (below) two experts' ranking values can still
            # be within the sigmoids' error of each other, which the reference's check lets rank either way
            distribution=PermutationDistribution(),
        ),
        "correction_bias": TensorSpec(
            description="Per-expert bias added to the sigmoids for ranking only.",
            shape=("n_experts",),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            # about 0.02 across, Kimi-K3's spread
            distribution=LecunNormalDistribution(fan_in="3 * n_experts"),
            lifetime="weight",
        ),
        "routed_scaling_factor": ScalarSpec(
            description="Multiplies every weight.",
            dtype=DType.FLOAT32,
            interval=(-_FLOAT32_LARGEST, _FLOAT32_LARGEST),
            default=1.0,
        ),
    },
    outputs={
        "topk_weights": TensorSpec(
            description="Per token: the winners' sigmoids, renormalized and scaled, highest ranking first.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            error_bounds=ToleranceBound(absolute_tolerance=1e-6, relative_tolerance=1e-5),
        ),
        "topk_ids": TensorSpec(
            description="Per token: the 16 experts of highest ranking value, highest first.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # the reference's check lets experts within RANKING_SLACK of each other rank either way, then bit for bit
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_storage_facts("row_major")),
            # sglang's: the router columns of the [shared gate_up | router | latent] front output
            "strided_rows": LayoutVariant(
                layouts={"router_logits": StridedRows()}, detect_facts=_storage_facts("strided_rows")
            ),
        }
    ),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=KimiK3RouterReference(),
    baseline=KimiK3RouterBaseline(),
)

CONTRACTS = (DEEPSEEK_V4_ROUTER, KIMI_K3_ROUTER)
