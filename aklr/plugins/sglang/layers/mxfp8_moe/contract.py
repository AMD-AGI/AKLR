# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SGLang's native MXFP8 MoE on AMD gfx950 (``fused_moe_mxfp8_native``,
``kernels/ops/moe/mxfp8_moe_amd_gfx95.py``): one rank's routed experts with gpt-oss's SwiGLU, from the
routed rows to the rank's share, before the all-reduce.

SGLang runs it as ``moe_align_block_size``, the rows' MXFP8 quantization, a grouped MXFP8 GEMM for gate and
up, the SwiGLU in float32 rounded to bf16, the activation's MXFP8 quantization, a grouped MXFP8 GEMM for down
weighted by the routing weights in float32, and the sum of each token's routes rounded to bf16. The op is that
whole function: its grouped GEMMs take the alignment's sorted ids, which no contract can draw apart from the
top-k ids.

Under expert parallelism (``ep_size`` ranks) SGLang's standard dispatcher hands the rank its top-k ids already
mapped to its own experts, -1 for another rank's, and the runner's id sanitizing leaves them as they are; a -1
route contributes nothing."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    MOE_MXFP8_SNR,
    DType,
    ExpertParallelTopkIdsDistribution,
    FiniteDistribution,
    IntRangeDistribution,
    LogUniformDistribution,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.layers.mxfp8_moe.baseline import Mxfp8MoeSwigluOaiBaseline
from aklr.plugins.sglang.layers.mxfp8_moe.reference import Mxfp8MoeSwigluOaiReference

__all__ = ["CONTRACTS", "MXFP8_MOE_SWIGLU_OAI"]

_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
# SGLang holds the scales as uint8 bytes, one of the e8m0 storage dtypes
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_FINITE = FiniteDistribution()


def _e8m0_scales(fan_in: str, shift: int = 0) -> LogUniformDistribution:
    """One per 1 x 32 block, around 2**shift / sqrt(fan-in), as fused_moe's draw."""
    return LogUniformDistribution(
        log2_lo=f"{shift - 5} - bit_length({fan_in}) // 2",
        log2_hi=f"{shift + 1} - bit_length({fan_in}) // 2",
    )


def _swiglu(value: float, description: str) -> ScalarSpec:
    return ScalarSpec(description=description, dtype=DType.FLOAT32, values=(value,), default=value)


# The doubles that round to float32's 1.702 (1.7020000219345093), between the midpoints to its neighbours
# 1.70199990... and 1.70200014...: every SwiGLU of the contract computes with that one float32 alpha.
_ALPHA_FLOAT32_1_702 = (1.70199997, 1.70200008)


MXFP8_MOE_SWIGLU_OAI = OpContract(
    contract_id="mxfp8_moe_swiglu_oai@1.0",
    description=(
        "SGLang's fused_moe_mxfp8_native on one rank: each 1 x 32 block of hidden_states quantized to MXFP8 "
        "(fp8 e4m3 at an e8m0 scale 2**ceil(log2(amax / 448))); for each token's route to expert "
        "e = topk_ids[t, j], gate and up the halves of x @ w13[e].T with w13's e8m0 scales per 1 x 32, "
        "g = min(gate, swiglu_limit), y = g * sigmoid(swiglu_alpha * g) * (clamp(up, -swiglu_limit, "
        "swiglu_limit) + swiglu_beta) in float32, rounded to bf16 and quantized to MXFP8 as the rows are, "
        "the route's output y @ w2[e].T times topk_weights[t, j]; out[t] the sum of the token's routes, "
        "rounded to bf16 once, a route with e = -1 (another rank's expert under expert parallelism) "
        "contributing nothing. This rank's share, which the caller all-reduces over the ranks."
    ),
    op_type="mxfp8_moe",
    axes={
        "n_tokens": axis("Rows of the call.", 1, 65536, is_var=True),
        "model_dim": axis("Hidden size: the K of the gate-up GEMM.", 128, 16384, multiple_of=128),
        "n_experts": axis("Experts w13 and w2 hold.", 1, 1024),
        "inter_dim": axis(
            "Expert intermediate size on this rank: the K of the down GEMM.", 128, 16384, multiple_of=128
        ),
        "topk": axis("Routes per token.", 1, 32),
        "gate_up_rows": derived_axis("w13 rows: gate rows, then up rows.", "2 * inter_dim"),
        "model_blocks": derived_axis("w13 scale columns.", "model_dim // 32"),
        "inter_blocks": derived_axis("w2 scale columns.", "inter_dim // 32"),
    },
    attrs={
        "ep_size": attr(
            "Ranks of the expert-parallel group, each holding n_experts of the n_experts * ep_size experts.",
            1,
            2,
            4,
            8,
            16,
            default=1,
            param_name="ep_size",
            abbrev="ep",
            # the schemas without expert parallelism, written before it, name neither it nor its param
            optional=True,
        ),
    },
    constraints=("topk <= n_experts * ep_size",),
    inputs={
        "hidden_states": TensorSpec(
            description="The rows the experts take.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "w13": TensorSpec(
            description="Gate-up projection per expert as the checkpoint stores it: gate rows, then up rows.",
            shape=("n_experts", "gate_up_rows", "model_dim"),
            dtype=_FP8,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w13_scale": TensorSpec(
            description="Per 1 x 32 block of w13.",
            shape=("n_experts", "gate_up_rows", "model_blocks"),
            dtype=_E8M0,
            # 4x larger, as fused_moe's for swiglu, so that the clamp at swiglu_limit binds on some elements
            distribution=_e8m0_scales("model_dim", 2),
            lifetime="weight",
        ),
        "w2": TensorSpec(
            description="Down projection per expert.",
            shape=("n_experts", "model_dim", "inter_dim"),
            dtype=_FP8,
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
        "topk_weights": TensorSpec(
            description="Each route's weight as SGLang's top-k leaves it, any scaling already in it.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=_FINITE,
        ),
        "topk_ids": TensorSpec(
            description=(
                "Each route's expert: one of the experts this rank holds, distinct within a row, or -1 for "
                "another rank's (ep_size > 1)."
            ),
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=(
                (
                    "ep_size > 1",
                    ExpertParallelTopkIdsDistribution(
                        local_experts="n_experts", global_experts="n_experts * ep_size"
                    ),
                ),
                (None, IntRangeDistribution(lo="0", hi="n_experts - 1", distinct=True)),
            ),
        ),
        "swiglu_alpha": ScalarSpec(
            description=(
                "The SwiGLU's sigmoid slope: gpt-oss's and MiniMax-M3's 1.702, as the doubles that round to "
                "its float32, the precision the SwiGLU computes in."
            ),
            dtype=DType.FLOAT32,
            interval=_ALPHA_FLOAT32_1_702,
            default=1.702,
        ),
        "swiglu_beta": _swiglu(1.0, "Added to up in the SwiGLU: SGLang's fixed 1."),
        "swiglu_limit": _swiglu(7.0, "The SwiGLU's clamp: gate at most this, up within +/- this."),
    },
    outputs={
        "out": TensorSpec(
            description="This rank's share of the MoE's output, before the caller's all-reduce.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(same_as_tensor="hidden_states"),
            error_bounds=MOE_MXFP8_SNR,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    # SGLang's alignment, which the kernels take their routes from, orders each expert's rows with atomics
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=Mxfp8MoeSwigluOaiReference(),
    baseline=Mxfp8MoeSwigluOaiBaseline(),
)

CONTRACTS = (MXFP8_MOE_SWIGLU_OAI,)
