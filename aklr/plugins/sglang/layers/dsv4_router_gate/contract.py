# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.sglang.layers.dsv4_router_gate.baseline import DeepseekV4RouterGateBaseline
from aklr.plugins.sglang.layers.dsv4_router_gate.reference import (
    WEIGHT_TOLERANCE,
    DeepseekV4RouterGateReference,
)

__all__ = ["CONTRACTS", "DEEPSEEK_V4_ROUTER_GATE"]

_FLOAT32_LARGEST = DTYPE_TRAITS["float32"].largest_finite_value
_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))

DEEPSEEK_V4_ROUTER_GATE = OpContract(
    contract_id="deepseek_v4_router_gate@1.0",
    description=(
        "DeepSeek-V4's MoE router from its input to the experts' routing, in one call where sglang's ROCm path "
        "makes two (the 16-bit router GEMM, then select_experts' sqrtsoftplus top-k with the shared experts "
        "fused): the logits bf16(hidden_states @ gate_weight.T), rounded to nearest; then each token's "
        "n_slots - n_shared experts by sqrt(softplus(logits)) + correction_bias, weighed with the unbiased "
        "scores, divided by their sum when renormalize, times routed_scaling_factor, ranked as "
        "deepseek_v4_router@1.0 ranks; then n_shared columns of shared experts n_experts + s at weight "
        "shared_scale. Rows at or past num_token_non_padded, when given, keep the shared ids and take routed "
        "ids 0 and weights 0. The logits are not an output. A kernel sums the logits in its own order, which "
        "is all it may differ by: the reference's check lets a logit round to either bf16 neighbour of the "
        "exact sum within a float32 sum's error, and the routing follow."
    ),
    op_type="dsv4_router_gate",
    axes={
        "n_tokens": axis("Tokens routed in this call.", 1, 65536, is_var=True),
        "model_dim": axis("The hidden size: columns of hidden_states and of the router weight.", 1, 16384),
        "n_experts": axis("Routed experts scored per token: rows of the router weight.", 1, 1024),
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
    # the ranking of deepseek_v4_router@1.0: aiter's wave64 topk_gating sorts 1, 2, 4 or 6 experts per lane
    constraints=(
        "n_slots - n_shared <= n_experts",
        "n_experts == 64 or n_experts == 128 or n_experts == 256 or n_experts == 384",
    ),
    inputs={
        "hidden_states": TensorSpec(
            description="The MoE's input, one row a token.",
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "gate_weight": TensorSpec(
            description="The router weight (MoEGate.weight), one row an expert.",
            shape=("n_experts", "model_dim"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            lifetime="weight",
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
            error_bounds=ToleranceBound(
                absolute_tolerance=WEIGHT_TOLERANCE, relative_tolerance=WEIGHT_TOLERANCE
            ),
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
    reference=DeepseekV4RouterGateReference(),
    baseline=DeepseekV4RouterGateBaseline(),
)

CONTRACTS = (DEEPSEEK_V4_ROUTER_GATE,)
