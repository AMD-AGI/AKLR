# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    MOE_MXFP8_SNR,
    DType,
    FiniteDistribution,
    GateUpInterleavedScales,
    GateUpInterleavedWeight,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    Preshuffle,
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
    derived_axis,
)
from aklr.plugins.sglang.layers.mega_moe_flydsl.baseline import DeepseekV4MegaMoeBlockBaseline
from aklr.plugins.sglang.layers.mega_moe_flydsl.reference import DeepseekV4MegaMoeBlockReference

__all__ = ["CONTRACTS", "DEEPSEEK_V4_MEGA_MOE_BLOCK"]

_FLOAT32_LARGEST = DTYPE_TRAITS["float32"].largest_finite_value
_SAME_AS_HIDDEN = DTypeSpec(same_as_tensor="hidden_states")
_FP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_FINITE = FiniteDistribution()


def _e8m0_scales(fan_in: str) -> LogUniformDistribution:
    """One e8m0 scale per 1 x 32 block, around 1 / sqrt(fan-in) (mega_moe@1.0's draw): the fp4 codes
    and the fp8 weights' N(0, 1) draws are of the same size."""
    return LogUniformDistribution(
        log2_lo=f"-5 - bit_length({fan_in}) // 2", log2_hi=f"1 - bit_length({fan_in}) // 2"
    )


def _scale_rank(rank: int) -> tuple[LayoutFact, ...]:
    """The routed scales' rank tells the layouts apart: aiter's shuffled ones are stored 2-D."""
    return (LayoutFact(location="tensor_attr", name="w1_scale.ndim", expected_value=rank),)


DEEPSEEK_V4_MEGA_MOE_BLOCK = OpContract(
    contract_id="deepseek_v4_mega_moe_block@1.0",
    description=(
        "sglang's DeepSeek-V4 MoE block under DP attention with expert parallelism on aiter's MegaMoE "
        "(forward_mega_moe), in one call on every rank of the expert-parallel group. Each token of this "
        "rank: the router's logits hidden_states router_weight^T rounded to hidden_states' dtype; its topk "
        "logical experts by sqrt(softplus(logit)) + correction_bias, weighed with the unbiased scores "
        "divided by their sum, times routed_scaling_factor (aiter's topk_gating); each mapped to its "
        "physical expert dispatch_map[e] (sglang's static EPLB map), physical expert p being local expert "
        "p % n_experts of rank p // n_experts; each expert down(silu(min(gate, limit)) * clamp(up, -limit, "
        "limit)) of its MXFP4 weights on MXFP8 activations. Rows at or past num_token_non_padded go to no "
        "expert. out is the shared expert, the same SwiGLU of this rank's FP8 weights at an e8m0 scale per "
        "1 x 32 on MXFP8 activations, plus the routed experts' weighted sum. Every rank of the group calls "
        "the op once per step, in the same order."
    ),
    op_type="mega_moe_flydsl",
    axes={
        # the kernels see the capacity, not the rows: one schema serves every row count up to it
        "n_tokens": axis("Tokens of this rank in this call.", 1, 1024, is_var=True, any_size=True),
        "model_dim": axis("Hidden size.", 1024, 16384, multiple_of=1024),
        "n_routed": axis("Routed experts of the group: the router's rows.", 64, 1024, multiple_of=64),
        "n_experts": axis("Physical experts on each rank.", 1, 1024),
        "inter_dim": axis("Routed and shared expert intermediate size.", 256, 16384, multiple_of=256),
        "gate_up_rows": derived_axis("w1 rows: gate and up.", "2 * inter_dim"),
        "model_blocks": derived_axis("w1 scale columns.", "model_dim // 32"),
        "inter_blocks": derived_axis("w2 scale columns.", "inter_dim // 32"),
    },
    attrs={
        "topk": attr("Routed experts per token.", 6, param_name="topk"),
        "ep_size": attr("Ranks of the expert-parallel group.", 8, param_name="ep_size"),
        "capacity": attr(
            "Rows a rank sends per call at most: sglang's fixed-slot (decode) MegaMoE capacity, "
            "SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR.",
            512,
            1024,
            param_name="capacity",
        ),
    },
    constraints=(
        # the router launch holds 384 experts, 6 a wave64 lane, as aiter's topk_gating
        "n_routed == 384",
        "n_experts * ep_size == n_routed",
        "topk <= n_experts",
        "n_tokens <= capacity",
        "layout_variant == 'gate_up_interleaved'",
    ),
    inputs={
        "hidden_states": TensorSpec(
            description="The MoE's input on this rank.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "router_weight": TensorSpec(
            description="Router projection (MoEGate.weight).",
            shape=("n_routed", "model_dim"),
            dtype=_SAME_AS_HIDDEN,
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            lifetime="weight",
        ),
        "correction_bias": TensorSpec(
            description="Added to the scores to pick experts; never weighs them.",
            shape=("n_routed",),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16, DType.FLOAT32)),
            distribution=_FINITE,
            lifetime="weight",
        ),
        "dispatch_map": TensorSpec(
            description=(
                "Physical expert of each logical one on this rank (sglang's "
                "partial_logical_to_rank_dispatch_physical_map; the identity without EPLB remapping)."
            ),
            shape=("n_routed",),
            dtype=DTypeSpec(any_of=(DType.INT32, DType.INT64)),
            distribution=IntRangeDistribution(lo=0, hi="n_routed - 1", distinct=True),
        ),
        "num_token_non_padded": TensorSpec(
            description="Rows that are real tokens; later rows are padding and go to no expert.",
            shape=(1,),
            # sglang's eager calls pass a 0-d tensor, its graphs a (1,) buffer
            can_squeeze=True,
            dtype=DTypeSpec(any_of=(DType.INT32, DType.INT64)),
            distribution=IntRangeDistribution(lo=0, hi="n_tokens"),
        ),
        "w1": TensorSpec(
            description="Gate-up projection of this rank's experts: gate rows, then up rows.",
            shape=("n_experts", "gate_up_rows", "model_dim"),
            dtype=_FP4,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w1_scale": TensorSpec(
            description="Per 1 x 32 block of w1.",
            shape=("n_experts", "gate_up_rows", "model_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("model_dim"),
            lifetime="weight",
        ),
        "w2": TensorSpec(
            description="Down projection of this rank's experts.",
            shape=("n_experts", "model_dim", "inter_dim"),
            dtype=_FP4,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w2_scale": TensorSpec(
            description="Per 1 x 32 block of w2.",
            shape=("n_experts", "model_dim", "inter_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("inter_dim"),
            lifetime="weight",
        ),
        "shared_w1": TensorSpec(
            description="The shared expert's gate-up projection: gate rows, then up rows.",
            shape=("gate_up_rows", "model_dim"),
            dtype=_FP8,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "shared_w1_scale": TensorSpec(
            description=(
                "Per 1 x 32 block of shared_w1 (sglang's 128 x 128 power-of-two block scales, "
                "repeated per 1 x 32)."
            ),
            shape=(1, "gate_up_rows", "model_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("model_dim"),
            lifetime="weight",
        ),
        "shared_w2": TensorSpec(
            description="The shared expert's down projection.",
            shape=("model_dim", "inter_dim"),
            dtype=_FP8,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "shared_w2_scale": TensorSpec(
            description="Per 1 x 32 block of shared_w2.",
            shape=(1, "model_dim", "inter_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("inter_dim"),
            lifetime="weight",
        ),
        "routed_scaling_factor": ScalarSpec(
            description="Multiplies the routed weights only: DeepSeek-V4-Pro's 2.5.",
            dtype=DType.FLOAT32,
            interval=(2.0**-126, _FLOAT32_LARGEST),
            default=1.0,
        ),
        "swiglu_limit": ScalarSpec(
            description="Clamped SwiGLU bound of every expert: gate at most this, up within +/- this.",
            dtype=DType.FLOAT32,
            values=(10.0,),
            default=10.0,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The shared expert's output plus the routed experts' weighted sum.",
            shape=("n_tokens", "model_dim"),
            dtype=_SAME_AS_HIDDEN.model_copy(update={"param_name": "out_dtype"}),
            error_bounds=MOE_MXFP8_SNR,
        )
    },
    # as sglang holds them for MegaMoE: the routed experts in aiter's gate-up interleaved shuffle
    # (build_mega_moe_experts_weights), the shared expert's fp8 weights in aiter's (16, 16) shuffle
    # (Fp8LinearMethod on gfx950) and its scales as aiter's shuffle_scale_a16w4 lays out one expert's
    layout_variants=LayoutVariantsSpec(
        by_name={
            # no kernel takes row-major weights
            "row_major": LayoutVariant(layouts={}, detect_facts=_scale_rank(3)),
            "gate_up_interleaved": LayoutVariant(
                layouts={
                    "w1": GateUpInterleavedWeight(gate_up=True),
                    "w2": GateUpInterleavedWeight(gate_up=False),
                    "w1_scale": GateUpInterleavedScales(gate_up=True),
                    "w2_scale": GateUpInterleavedScales(gate_up=False),
                    "shared_w1": Preshuffle(tile=(16, 16)),
                    "shared_w2": Preshuffle(tile=(16, 16)),
                    "shared_w1_scale": GateUpInterleavedScales(gate_up=True),
                    "shared_w2_scale": GateUpInterleavedScales(gate_up=False),
                },
                detect_facts=_scale_rank(2),
            ),
        }
    ),
    # Bounded, not bitwise: the combine adds the top-k outputs in arrival order.
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="ep_size",
    reference=DeepseekV4MegaMoeBlockReference(),
    baseline=DeepseekV4MegaMoeBlockBaseline(),
)

CONTRACTS = (DEEPSEEK_V4_MEGA_MOE_BLOCK,)
