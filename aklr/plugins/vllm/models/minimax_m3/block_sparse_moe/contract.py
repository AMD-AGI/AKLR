# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MoE block as vLLM 0.35.0 runs it on ROCm with the shared expert fused into the experts
(``MiniMaxM3MoE.forward``, ``models/minimax_m3/amd/model.py``), on one rank, before the all-reduce.

vLLM runs it as the gate's GEMM (``GateLinear``: float32 logits of the bf16 rows), aiter's biased grouped top-k of one
group, which appends the shared expert to every token's routes at weight 1, and aiter's fused MoE on the MXFP4
experts with gpt-oss's clamped SwiGLU; the runner then all-reduces the rank's share. The op is the three launches'
computation, from the layer's rows and the router's weights to the rank's share."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    MOE_MXFP4_SNR,
    DType,
    E8M0Scales,
    FiniteDistribution,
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
from aklr.plugins.vllm.models.minimax_m3.block_sparse_moe.baseline import MinimaxM3Mxfp4MoeBaseline
from aklr.plugins.vllm.models.minimax_m3.block_sparse_moe.reference import MinimaxM3Mxfp4MoeReference

__all__ = ["CONTRACTS", "MINIMAX_M3_MXFP4_MOE"]

_FP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FINITE = FiniteDistribution()


def _e8m0_scales(fan_in: str, shift: int = 0) -> LogUniformDistribution:
    """One per 1 x 32 block, around 2**shift / sqrt(fan-in), as fused_moe's draw."""
    return LogUniformDistribution(
        log2_lo=f"{shift - 5} - bit_length({fan_in}) // 2",
        log2_hi=f"{shift + 1} - bit_length({fan_in}) // 2",
    )


def _mxfp4_facts(shuffled: bool) -> tuple[LayoutFact, ...]:
    facts = {"w1.is_shuffled": shuffled, "w2.is_shuffled": shuffled, "w1_scale.ndim": 3}
    return tuple(LayoutFact(location="tensor_attr", name=n, expected_value=v) for n, v in facts.items())


MINIMAX_M3_MXFP4_MOE = OpContract(
    contract_id="minimax_m3_mxfp4_moe@1.0",
    description=(
        "vLLM's MiniMaxM3MoE.forward on one rank with the shared expert fused in, before the all-reduce: "
        "s = sigmoid(float32(hidden_states) @ router_weight.T); each token's topk routed experts are those of the "
        "largest s + correction_bias, a tie to the lower expert, weighted by their s over the sum of the token's "
        "chosen s, times routed_scaling_factor; expert n_routed (w1's and w2's last, the shared one) joins every "
        "token at weight 1. Each expert's MXFP4 weights (fp4 values at an e8m0 scale per 32): gate and up are the "
        "halves of x @ w1.T, g = min(gate, swiglu_limit), y = g * sigmoid(1.702 * g) * (clamp(up, -swiglu_limit, "
        "swiglu_limit) + 1) (gpt-oss's SwiGLU), y rounded to bf16, the expert's output y @ w2.T; from 256 rows "
        "(aiter's GPTOSS_SWIGLU_MXFP4_BF16_BOUND) both projections take their activations in MXFP4, as aiter "
        "quantizes them. out is the weighted sum over the token's experts: this rank's share, which vLLM's "
        "all-reduce sums over the ranks."
    ),
    op_type="block_sparse_moe",
    axes={
        "n_tokens": axis("Rows of the step.", 1, 65536, is_var=True),
        "model_dim": axis("Hidden size.", 256, 16384, multiple_of=256),
        "n_routed": axis("Routed experts: the router's rows.", 1, 1024),
        "inter_dim": axis(
            "Expert intermediate size on this rank, as stored (padding included).",
            128,
            16384,
            multiple_of=128,
        ),
        "n_experts": derived_axis(
            "Experts of w1 and w2: the routed ones, then the shared one.", "n_routed + 1"
        ),
        "gate_up_rows": derived_axis("w1 rows: gate rows, then up rows.", "2 * inter_dim"),
        "model_blocks": derived_axis("w1 scale columns.", "model_dim // 32"),
        "inter_blocks": derived_axis("w2 scale columns.", "inter_dim // 32"),
    },
    attrs={"topk": attr("Routed experts per token.", 4, param_name="topk")},
    constraints=("topk <= n_routed",),
    inputs={
        "hidden_states": TensorSpec(
            description="The MoE's input: post_attention_layernorm's output rows.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "router_weight": TensorSpec(
            description="The gate (vLLM's gate.weight), one float32 row per routed expert.",
            shape=("n_routed", "model_dim"),
            dtype=_FP32,
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            lifetime="weight",
        ),
        "correction_bias": TensorSpec(
            description="Added to the scores to choose the experts; never weighs them (e_score_correction_bias).",
            shape=("n_routed",),
            dtype=_FP32,
            # any finite bias; drawn N(0, 1/32), so that some experts are ahead of the others, as a served step's
            # routes are, and the scores still decide between the rest
            distribution=LecunNormalDistribution(fan_in=32),
            lifetime="weight",
        ),
        "w1": TensorSpec(
            description="Gate-up projection per expert, the shared one last: gate rows, then up rows.",
            shape=("n_experts", "gate_up_rows", "model_dim"),
            dtype=_FP4,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w1_scale": TensorSpec(
            description="Per 1 x 32 block of w1.",
            shape=("n_experts", "gate_up_rows", "model_blocks"),
            dtype=_E8M0,
            # 4x larger, as fused_moe's for swiglu, so that the clamp at swiglu_limit binds on some elements
            distribution=_e8m0_scales("model_dim", 2),
            lifetime="weight",
        ),
        "w2": TensorSpec(
            description="Down projection per expert, the shared one last.",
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
        "routed_scaling_factor": ScalarSpec(
            description="Multiplies the routed experts' weights, not the shared expert's: MiniMax-M3's.",
            dtype=DType.FLOAT32,
            values=(2.0,),
            default=2.0,
        ),
        "swiglu_limit": ScalarSpec(
            description="The SwiGLU's clamp: gate at most this, up within +/- this. MiniMax-M3's.",
            dtype=DType.FLOAT32,
            values=(7.0,),
            default=7.0,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="This rank's share of the MoE's output, before vLLM's all-reduce sums the ranks'.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(same_as_tensor="hidden_states", param_name="out_dtype"),
            # fused_moe's bound: an activation a kernel rounds apart from the reference's may take another fp4 code
            error_bounds=MOE_MXFP4_SNR,
        )
    },
    # row-major, or as vLLM holds them for aiter's W4A4 MoE: shuffle_weight's 16 x 16 tiles, the scales shuffled;
    # e8m0_shuffle pads the experts' rows flattened, a no-op as each expert's are a multiple of 256, and w2's columns
    # to 8, as at TP8 (inter_dim 384: 12 columns stored in 16)
    layout_variants=LayoutVariantsSpec(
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
    ),
    # aiter's fused MoE combines the routes with atomics
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=MinimaxM3Mxfp4MoeReference(),
    baseline=MinimaxM3Mxfp4MoeBaseline(),
)

CONTRACTS = (MINIMAX_M3_MXFP4_MOE,)
