# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's Qwen2MoeSparseMoeBlock with its shared expert fused into the experts (aiter's
path for Qwen3.5 and Qwen3-Next): the router, the fp8 experts, and both at once. With
MXFP4 experts and the shared expert kept apart in BF16 (sglang's path for Qwen3.5's MXFP4
checkpoint, which cannot fuse it), the whole block; with the shared expert MXFP4 as well
(Qwen3.5's AttnFP8-V2 checkpoint), fused in after the routed ones, the router and experts.

A model is a scenario of each contract: Qwen3.5-397B-A17B at TP4 is model_dim 4096,
n_routed 512, inter_dim 256 (and shared_inter_dim 256); Qwen3-Next-80B-A3B at TP4 is
model_dim 2048, n_routed 512, inter_dim 128."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    MOE_MXFP4_SNR,
    DType,
    E8M0Scales,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    Preshuffle,
    SqnrBound,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.models.qwen2_moe.baseline import (
    Qwen2MoeFp8ExpertsBaseline,
    Qwen2MoeFp8RouterExpertsBaseline,
    Qwen2MoeMxfp4MoeBaseline,
    Qwen2MoeMxfp4RouterExpertsBaseline,
    Qwen2MoeRouterBaseline,
)
from aklr.plugins.sglang.models.qwen2_moe.reference import (
    Qwen2MoeFp8ExpertsReference,
    Qwen2MoeFp8RouterExpertsReference,
    Qwen2MoeMxfp4MoeReference,
    Qwen2MoeMxfp4RouterExpertsReference,
    Qwen2MoeRouterReference,
)

__all__ = [
    "CONTRACTS",
    "QWEN2_MOE_FP8_EXPERTS",
    "QWEN2_MOE_FP8_ROUTER_EXPERTS",
    "QWEN2_MOE_MXFP4_MOE",
    "QWEN2_MOE_MXFP4_ROUTER_EXPERTS",
    "QWEN2_MOE_MXFP4_ROUTER_EXPERTS_PREFILL",
    "QWEN2_MOE_ROUTER",
]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_FLOAT32 = DTypeSpec(any_of=(DType.FLOAT32,))
_INT32 = DTypeSpec(any_of=(DType.INT32,))
# the 128 x 128 block scales of an fp8 linear, as gemm_a8w8_blockwise_scaled draws them
_BLOCK_SCALE = LogUniformDistribution(log2_lo="-3", log2_hi="0")
_COMPARE = CompareSpec(determinism=DeterminismLevel.BOUNDED)

_TOKENS = {
    "n_tokens": axis("Tokens in this call.", 1, 65536, is_var=True),
    "model_dim": axis("Hidden size.", 128, 16384, multiple_of=128),
}
_ROUTED = axis("Routed experts: the router's rows.", 1, 1024)
_TOPK = axis("Routed experts per token.", 1, 64)
# the experts as sglang's FusedMoE holds them on one rank of its TP group: every expert,
# its intermediate size split over the ranks, the shared expert in the slot after the
# routed ones
_EXPERT_AXES = {
    "inter_dim": axis("Expert intermediate size on this rank.", 128, 16384, multiple_of=128),
    "gate_up_rows": derived_axis("w1 rows: gate and up concatenated.", "2 * inter_dim"),
    "model_blocks": derived_axis("128-blocks of the hidden size.", "model_dim // 128"),
    "gate_up_blocks": derived_axis("128-blocks of w1's rows.", "gate_up_rows // 128"),
    "inter_blocks": derived_axis("128-blocks of the intermediate size.", "inter_dim // 128"),
}
_SLOTS = "Expert slots: the routed experts, then the shared one."

_HIDDEN_STATES = TensorSpec(
    description="The tokens' hidden states, the MoE block's input.",
    shape=("n_tokens", "model_dim"),
    dtype=_BF16,
    distribution=FiniteDistribution(),
)
_ROUTER_WEIGHT = TensorSpec(
    description="The router (the block's gate) projection.",
    shape=("n_routed", "model_dim"),
    dtype=_BF16,
    distribution=LecunNormalDistribution(fan_in="model_dim"),
    lifetime="weight",
)
_SHARED_GATE_WEIGHT = TensorSpec(
    description=(
        "shared_expert_gate's weight: the shared expert weighs sigmoid(hidden_states shared_gate_weight^T)."
    ),
    shape=(1, "model_dim"),
    dtype=_BF16,
    distribution=LecunNormalDistribution(fan_in="model_dim"),
    lifetime="weight",
)
_EXPERTS = {
    "w1": TensorSpec(
        description=("Gate-up projection per expert slot on this rank: gate rows, then up rows."),
        shape=("n_experts", "gate_up_rows", "model_dim"),
        dtype=_FP8,
        distribution=LecunNormalDistribution(fan_in="model_dim"),
        lifetime="weight",
    ),
    "w1_scale": TensorSpec(
        description="w1's dequant scale per 128 x 128 block.",
        shape=("n_experts", "gate_up_blocks", "model_blocks"),
        dtype=_FLOAT32,
        distribution=_BLOCK_SCALE,
        lifetime="weight",
    ),
    "w2": TensorSpec(
        description="Down projection per expert slot on this rank.",
        shape=("n_experts", "model_dim", "inter_dim"),
        dtype=_FP8,
        distribution=LecunNormalDistribution(fan_in="inter_dim"),
        lifetime="weight",
    ),
    "w2_scale": TensorSpec(
        description="w2's dequant scale per 128 x 128 block.",
        shape=("n_experts", "model_blocks", "inter_blocks"),
        dtype=_FLOAT32,
        distribution=_BLOCK_SCALE,
        lifetime="weight",
    ),
}
# sglang holds the experts for aiter as shuffle_weight(w, (16, 16)) leaves them (and marks
# them is_shuffled), the scales as the checkpoint stores them
_EXPERT_LAYOUTS = LayoutVariantsSpec(
    by_name={
        name: LayoutVariant(
            layouts=(dict.fromkeys(("w1", "w2"), Preshuffle(tile=(16, 16))) if shuffled else {}),
            detect_facts=tuple(
                LayoutFact(
                    location="tensor_attr",
                    name=f"{w}.is_shuffled",
                    expected_value=shuffled,
                )
                for w in ("w1", "w2")
            ),
        )
        for name, shuffled in (("row_major", False), ("shuffled_16x16", True))
    }
)

_ROUTING = (
    "the logits hidden_states router_weight^T, rounded to bf16, pick each token's topk "
    "experts by descending logit, a tie going to the lower expert id, weighed by the "
    "softmax of their logits (the softmax over every expert, renormalized over the chosen "
    "ones)"
)
_SHARED = "and the shared expert by sigmoid(hidden_states shared_gate_weight^T)"
_EXPERT = (
    "each expert is down(silu(gate(x)) * up(x)) of fp8 weights at a scale per 128 x 128 "
    "block, each of its two linears taking its input as the checkpoint's FP8 scheme "
    "quantizes it: in bf16, then each 1 x 128 group in fp8 at a scale of its amax / 448; "
    "out is this rank's share of the block's output, which the TP group sums after the "
    "call"
)


# Implementations quantize the second linear's input from bf16 values they round at other
# points than the reference does, which flips some fp8 codes: about 33 to 38 dB on the
# bench's inputs. sglang's own gfx950 small-M experts keep bf16 activations, about 27 dB.
def _moe_output(min_sqnr_db: float) -> TensorSpec:
    return TensorSpec(
        description="This rank's share of the MoE block's output.",
        shape=("n_tokens", "model_dim"),
        dtype=DTypeSpec(same_as_tensor="hidden_states", param_name="out_dtype"),
        error_bounds=SqnrBound(min_sqnr_db=min_sqnr_db),
    )


QWEN2_MOE_ROUTER = OpContract(
    contract_id="qwen2_moe_router@1.0",
    description=(f"sglang's Qwen2MoeSparseMoeBlock router, its gate and TopK with renormalize: {_ROUTING}."),
    op_type="qwen2_moe",
    axes={**_TOKENS, "n_routed": _ROUTED, "topk": _TOPK},
    constraints=("topk <= n_routed",),
    inputs={"hidden_states": _HIDDEN_STATES, "router_weight": _ROUTER_WEIGHT},
    outputs={
        "topk_weights": TensorSpec(
            description="The chosen experts' weights, in topk_ids' order.",
            shape=("n_tokens", "topk"),
            dtype=_FLOAT32,
            # a logit summed in float32 may round to the next bf16 (2**-4 below 8),
            # which moves the weights by up to that
            error_bounds=ToleranceBound(absolute_tolerance=1e-6, relative_tolerance=2**-4),
        ),
        # exact, but two experts whose logits are adjacent bf16 values may swap, for the
        # same rounding (Qwen2MoeRouterReference.check)
        "topk_ids": TensorSpec(
            description="The chosen experts, by descending logit.",
            shape=("n_tokens", "topk"),
            dtype=_INT32,
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=_COMPARE,
    reference=Qwen2MoeRouterReference(),
    baseline=Qwen2MoeRouterBaseline(),
)

QWEN2_MOE_FP8_EXPERTS = OpContract(
    contract_id="qwen2_moe_fp8_experts@1.0",
    description=(
        "sglang's Qwen2MoeSparseMoeBlock experts on one rank of its TP group, the shared "
        "expert fused in after the routed ones: each token's topk_ids experts weighed by "
        f"topk_weights, {_SHARED}; {_EXPERT}."
    ),
    op_type="qwen2_moe",
    axes={
        **_TOKENS,
        "n_experts": axis(_SLOTS, 2, 1025),
        "n_routed": derived_axis("Routed experts.", "n_experts - 1"),
        **_EXPERT_AXES,
        "topk": _TOPK,
    },
    constraints=("topk <= n_routed",),
    inputs={
        "hidden_states": _HIDDEN_STATES,
        "topk_weights": TensorSpec(
            description="The routed experts' weights.",
            shape=("n_tokens", "topk"),
            dtype=_FLOAT32,
            # a renormalized top-k softmax's
            distribution=LogUniformDistribution(log2_lo="-6", log2_hi="-1"),
        ),
        "topk_ids": TensorSpec(
            description="Each token's routed experts, distinct within a row.",
            shape=("n_tokens", "topk"),
            dtype=_INT32,
            distribution=IntRangeDistribution(lo=0, hi="n_routed - 1", distinct=True),
        ),
        "shared_gate_weight": _SHARED_GATE_WEIGHT,
        **_EXPERTS,
    },
    outputs={"out": _moe_output(25.0)},
    layout_variants=_EXPERT_LAYOUTS,
    compare=_COMPARE,
    reference=Qwen2MoeFp8ExpertsReference(),
    baseline=Qwen2MoeFp8ExpertsBaseline(),
)

QWEN2_MOE_FP8_ROUTER_EXPERTS = OpContract(
    contract_id="qwen2_moe_fp8_router_experts@1.0",
    description=(
        "sglang's Qwen2MoeSparseMoeBlock._forward_router_experts on one rank of its TP "
        "group, the shared expert fused into the experts after the routed ones: "
        f"{_ROUTING}, {_SHARED}; {_EXPERT}."
    ),
    op_type="qwen2_moe",
    axes={
        **_TOKENS,
        "n_routed": _ROUTED,
        "n_experts": derived_axis(_SLOTS, "n_routed + 1"),
        **_EXPERT_AXES,
    },
    attrs={"topk": attr("Routed experts per token.", 10, param_name="topk")},
    constraints=("topk <= n_routed",),
    inputs={
        "hidden_states": _HIDDEN_STATES,
        "router_weight": _ROUTER_WEIGHT,
        "shared_gate_weight": _SHARED_GATE_WEIGHT,
        **_EXPERTS,
    },
    outputs={"out": _moe_output(25.0)},
    layout_variants=_EXPERT_LAYOUTS,
    compare=_COMPARE,
    reference=Qwen2MoeFp8RouterExpertsReference(),
    baseline=Qwen2MoeFp8RouterExpertsBaseline(),
)

_MXFP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))


def _e8m0_scales(fan_in: str) -> LogUniformDistribution:
    """MXFP4 block scales log-uniform over 2**-5 to 2**1 times 1 / sqrt(fan_in), as
    deepseek_v2_mxfp4_moe and minimax_m2_mxfp4_moe draw them."""
    return LogUniformDistribution(
        log2_lo=f"-5 - bit_length({fan_in}) // 2", log2_hi=f"1 - bit_length({fan_in}) // 2"
    )


def _mxfp4_facts(shuffled: bool) -> tuple[LayoutFact, ...]:
    facts = {"w1.is_shuffled": shuffled, "w2.is_shuffled": shuffled, "w1_scale.ndim": 3}
    return tuple(LayoutFact(location="tensor_attr", name=n, expected_value=v) for n, v in facts.items())


# MXFP4 experts as aiter's fused_moe takes them: fp4 values at an e8m0 scale per 32;
# row-major, or as sglang holds them for aiter: shuffle_weight's 16 x 16 tiles, the scales
# e8m0-shuffled
_MXFP4_LAYOUTS = LayoutVariantsSpec(
    by_name={
        "row_major": LayoutVariant(layouts={}, detect_facts=_mxfp4_facts(False)),
        "shuffled_16x16": LayoutVariant(
            layouts={
                "w1": Preshuffle(tile=(16, 16)),
                "w2": Preshuffle(tile=(16, 16)),
                "w1_scale": E8M0Scales(block_size=32, pad_to=(256, 8), shuffled=True),
                "w2_scale": E8M0Scales(block_size=32, pad_to=(256, 8), shuffled=True),
            },
            detect_facts=_mxfp4_facts(True),
        ),
    }
)

# The routed experts' MXFP4 activations come to 13 to 16 dB on the bench's inputs (sglang's
# own small-M kernel, which keeps them bf16, to about 48 dB). A reference without the shared
# expert, with it ungated or with its gate and up rows swapped falls below the bound from 4
# tokens on (1 to 9 dB), and mostly at 1 and 2.
_MXFP4_MIN_SQNR_DB = 11.0

QWEN2_MOE_MXFP4_MOE = OpContract(
    contract_id="qwen2_moe_mxfp4_moe@1.0",
    description=(
        "sglang's Qwen2MoeSparseMoeBlock.forward on one rank of its TP group, with MXFP4 "
        "routed experts and the shared expert apart in BF16 (sglang's path for a checkpoint "
        f"that keeps its shared expert BF16, which cannot be fused): {_ROUTING}; each routed "
        "expert down(silu(gate(x)) * up(x)) of its MXFP4 weights (fused_moe's: fp4 values "
        "at an e8m0 scale per 32), the shared expert down(silu(gate(x)) * up(x)) of its BF16 "
        "weights, weighed by sigmoid(hidden_states shared_gate_weight^T) and added; out is "
        "this rank's share of the block's output, which the TP group sums after the call"
    ),
    op_type="qwen2_moe",
    axes={
        **_TOKENS,
        "n_routed": _ROUTED,
        "inter_dim": axis("Routed expert intermediate size on this rank.", 128, 16384, multiple_of=128),
        "shared_inter_dim": axis(
            "Shared expert intermediate size on this rank.", 128, 16384, multiple_of=128
        ),
        "gate_up_rows": derived_axis("w1 rows: gate and up concatenated.", "2 * inter_dim"),
        "model_blocks": derived_axis("w1 scale columns.", "model_dim // 32"),
        "inter_blocks": derived_axis("w2 scale columns.", "inter_dim // 32"),
        "shared_gate_up_rows": derived_axis(
            "shared_w1 rows: gate and up concatenated.", "2 * shared_inter_dim"
        ),
    },
    attrs={"topk": attr("Routed experts per token.", 10, param_name="topk")},
    constraints=(
        "topk <= n_routed",
        # makes the scales' padding a no-op
        "model_dim % 256 == 0 and inter_dim % 256 == 0",
    ),
    inputs={
        "hidden_states": _HIDDEN_STATES,
        "router_weight": _ROUTER_WEIGHT,
        "w1": TensorSpec(
            description="Gate-up projection per routed expert: gate rows, then up rows.",
            shape=("n_routed", "gate_up_rows", "model_dim"),
            dtype=_MXFP4,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "w1_scale": TensorSpec(
            description="Per 1 x 32 block of w1.",
            shape=("n_routed", "gate_up_rows", "model_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("model_dim"),
            lifetime="weight",
        ),
        "w2": TensorSpec(
            description="Down projection per routed expert.",
            shape=("n_routed", "model_dim", "inter_dim"),
            dtype=_MXFP4,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "w2_scale": TensorSpec(
            description="Per 1 x 32 block of w2.",
            shape=("n_routed", "model_dim", "inter_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("inter_dim"),
            lifetime="weight",
        ),
        "shared_w1": TensorSpec(
            description="The shared expert's gate-up projection on this rank: gate rows, then up rows.",
            shape=("shared_gate_up_rows", "model_dim"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            lifetime="weight",
        ),
        "shared_w2": TensorSpec(
            description="The shared expert's down projection on this rank.",
            shape=("model_dim", "shared_inter_dim"),
            dtype=_BF16,
            # 8 times a Lecun normal's spread: the shared expert then weighs about as much in
            # out as the routed experts (their MXFP4 weights are drawn about twice a Lecun
            # normal's per linear), so that out's bound also fails a kernel that drops the
            # shared expert or misgates it
            distribution=LecunNormalDistribution(fan_in="shared_inter_dim // 64"),
            lifetime="weight",
        ),
        "shared_gate_weight": _SHARED_GATE_WEIGHT,
    },
    outputs={"out": _moe_output(_MXFP4_MIN_SQNR_DB)},
    layout_variants=_MXFP4_LAYOUTS,
    compare=_COMPARE,
    reference=Qwen2MoeMxfp4MoeReference(),
    baseline=Qwen2MoeMxfp4MoeBaseline(),
)

QWEN2_MOE_MXFP4_ROUTER_EXPERTS = OpContract(
    contract_id="qwen2_moe_mxfp4_router_experts@1.0",
    description=(
        "sglang's Qwen2MoeSparseMoeBlock._forward_router_experts on one rank of its TP "
        "group, with MXFP4 experts and the MXFP4 shared expert fused into them after the "
        f"routed ones: {_ROUTING}, {_SHARED}; each expert down(silu(gate(x)) * up(x)) of its "
        "MXFP4 weights (fused_moe's: fp4 values at an e8m0 scale per 32), each of its two "
        "linears taking its input in MXFP4 as aiter's per_1x32 fused_moe quantizes it (each "
        "1 x 32 block at an e8m0 scale); out is this rank's share of the block's output, which "
        "the TP group sums after the call. The last intermediate_pad of each expert's gate rows, "
        "of its up rows and of its w2 columns are padding the op ignores: sglang's loader pads the "
        "intermediate size to aiter's alignment with them (zeros) and passes aiter that width, "
        "which aiter's kernels skip"
    ),
    op_type="qwen2_moe",
    axes={
        **_TOKENS,
        "n_routed": _ROUTED,
        "n_experts": derived_axis(_SLOTS, "n_routed + 1"),
        "inter_dim": axis(
            "Expert intermediate size on this rank as stored, its padding included.",
            128,
            16384,
            multiple_of=128,
        ),
        "gate_up_rows": derived_axis("w1 rows: gate and up concatenated.", "2 * inter_dim"),
        "model_blocks": derived_axis("w1 scale columns.", "model_dim // 32"),
        "inter_blocks": derived_axis("w2 scale columns.", "inter_dim // 32"),
    },
    attrs={
        "topk": attr("Routed experts per token.", 10, param_name="topk"),
        # sglang's QuarkW4A4MXFp4MoE: Qwen3.8-Flash-Next's 640 stored as 768 at TP1
        "intermediate_pad": attr(
            "Trailing padding of each half of w1's rows and of w2's columns, ignored.",
            0,
            128,
            default=0,
            param_name="intermediate_pad",
            # the schemas committed before it keep their text and their kernels' parameters
            optional=True,
        ),
    },
    constraints=(
        "topk <= n_routed",
        # makes w1's scale padding a no-op; w2's pads its inter_dim // 32 columns to 8 where inter_dim is an odd
        # multiple of 128 (Qwen3.8-Flash-Next's 640 kept unpadded, SGLANG_AITER_K3_OPT=1), as sglang shuffles them
        "model_dim % 256 == 0",
        "intermediate_pad < inter_dim",
    ),
    inputs={
        "hidden_states": _HIDDEN_STATES,
        "router_weight": _ROUTER_WEIGHT,
        "shared_gate_weight": _SHARED_GATE_WEIGHT,
        "w1": TensorSpec(
            description="Gate-up projection per expert slot on this rank: gate rows, then up rows.",
            shape=("n_experts", "gate_up_rows", "model_dim"),
            dtype=_MXFP4,
            distribution=FiniteDistribution(),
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
            description="Down projection per expert slot on this rank.",
            shape=("n_experts", "model_dim", "inter_dim"),
            dtype=_MXFP4,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "w2_scale": TensorSpec(
            description="Per 1 x 32 block of w2.",
            shape=("n_experts", "model_dim", "inter_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("inter_dim"),
            lifetime="weight",
        ),
    },
    # kernels come to 24 to 35 dB on the bench's inputs, activations kept bf16 (sglang's own
    # small-M kernel) to 11 to 14 dB, a reference without the shared expert or ungated below 3 dB
    outputs={
        "out": TensorSpec(
            description="This rank's share of the MoE block's output.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(same_as_tensor="hidden_states"),
            error_bounds=MOE_MXFP4_SNR,
        )
    },
    layout_variants=_MXFP4_LAYOUTS,
    compare=_COMPARE,
    reference=Qwen2MoeMxfp4RouterExpertsReference(),
    baseline=Qwen2MoeMxfp4RouterExpertsBaseline(),
)

# Prefill chunks come in any token count, so one measured schema serves them all: the same op with n_tokens any_size.
# An any_size axis has no speedup floor per count: a schema serves every count of the range, so the range is the
# chunks the op is for. Up to 16384, sglang's prefill budget of a forward (--max-prefill-tokens' default, which the
# model's recipe keeps); from 2048, under which sglang's own path is as fast as the kernels measured so far.
# Validated anew, not copied: a copy would keep what the verify op derived from its own axes (var_axes).
QWEN2_MOE_MXFP4_ROUTER_EXPERTS_PREFILL = OpContract(
    **{
        **{name: getattr(QWEN2_MOE_MXFP4_ROUTER_EXPERTS, name) for name in OpContract.model_fields},
        "contract_id": "qwen2_moe_mxfp4_router_experts_prefill@1.0",
        "axes": {
            **QWEN2_MOE_MXFP4_ROUTER_EXPERTS.axes,
            "n_tokens": axis(
                "Tokens of a prefill chunk; one schema serves every count.",
                2048,
                16384,
                is_var=True,
                any_size=True,
            ),
        },
    }
)

CONTRACTS = (
    QWEN2_MOE_ROUTER,
    QWEN2_MOE_FP8_EXPERTS,
    QWEN2_MOE_FP8_ROUTER_EXPERTS,
    QWEN2_MOE_MXFP4_MOE,
    QWEN2_MOE_MXFP4_ROUTER_EXPERTS,
    QWEN2_MOE_MXFP4_ROUTER_EXPERTS_PREFILL,
)
