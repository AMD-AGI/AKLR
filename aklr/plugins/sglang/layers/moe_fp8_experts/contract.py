# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The experts of an fp8 MoE on one rank of an expert-parallel group, the routing given: what
sglang's aiter MoE runner (``AiterRunnerCore.run``) hands aiter's ``fused_moe`` for a block-fp8
checkpoint whose SwiGLU is clamped and whose gate and up rows are stored apart.

A model is a scenario: GLM-5.3-Flash at TP4 + EP4 is model_dim 4096, inter_dim 2048, n_experts 72
of 288 (ep_size 4), topk 8, swiglu_limit 10."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    PaddedLogUniformDistribution,
    PaddedTopkDistribution,
    Preshuffle,
    SqnrBound,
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
from aklr.plugins.sglang.layers.moe_fp8_experts.baseline import Fp8MoeExpertsEpBaseline
from aklr.plugins.sglang.layers.moe_fp8_experts.reference import Fp8MoeExpertsEpReference

__all__ = ["CONTRACTS", "FP8_MOE_EXPERTS_EP"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_FLOAT32 = DTypeSpec(any_of=(DType.FLOAT32,))
# the 128 x 128 block scales of an fp8 linear, as gemm_a8w8_blockwise_scaled draws them
_BLOCK_SCALE = LogUniformDistribution(log2_lo="-3", log2_hi="0")
_FLOAT32_LARGEST = 3.4028234663852886e38

# sglang holds the experts for aiter as shuffle_weight(w, (16, 16)) leaves them (and marks them
# is_shuffled), the scales as the checkpoint stores them
_LAYOUTS = LayoutVariantsSpec(
    by_name={
        name: LayoutVariant(
            layouts=(dict.fromkeys(("w1", "w2"), Preshuffle(tile=(16, 16))) if shuffled else {}),
            detect_facts=tuple(
                LayoutFact(location="tensor_attr", name=f"{w}.is_shuffled", expected_value=shuffled)
                for w in ("w1", "w2")
            ),
        )
        for name, shuffled in (("row_major", False), ("shuffled_16x16", True))
    }
)

FP8_MOE_EXPERTS_EP = OpContract(
    contract_id="fp8_moe_experts_ep@1.0",
    description=(
        "The experts of an fp8 MoE on one rank of an expert-parallel group, the routing given: "
        "out is the sum, over each token's topk_ids experts this rank holds, of topk_weights "
        "times the expert's output. The rank holds the n_experts experts from expert_offset on, "
        "of the group's ep_size * n_experts; a route to another rank's expert adds nothing, and "
        "a token with no route to this rank gets a zero row. An expert is "
        "down(silu(min(gate(x), swiglu_limit)) * clamp(up(x), -swiglu_limit, swiglu_limit)), "
        "gate and up the first and second half of w1's rows, its fp8 weights at a scale per "
        "128 x 128 block, each of its two linears taking its input as the checkpoint's FP8 "
        "scheme quantizes it: in bf16, then each 1 x 128 group in fp8 at a scale of its "
        "amax / 448. out is this rank's share, not yet summed over the ranks."
    ),
    op_type="moe_fp8_experts",
    axes={
        "n_tokens": axis("Tokens in this call.", 1, 65536, is_var=True),
        "model_dim": axis("Hidden size.", 128, 16384, multiple_of=128),
        "inter_dim": axis("Expert intermediate size on this rank.", 128, 16384, multiple_of=128),
        "n_experts": axis("Experts this rank holds: w1's and w2's.", 1, 1024),
        "topk": axis("Routed experts per token.", 1, 64),
        "global_experts": derived_axis(
            "Experts of the whole expert-parallel group: the ids' range.", "ep_size * n_experts"
        ),
        "gate_up_rows": derived_axis("w1 rows: gate rows, then up rows.", "2 * inter_dim"),
        "model_blocks": derived_axis("128-blocks of the hidden size.", "model_dim // 128"),
        "gate_up_blocks": derived_axis("128-blocks of w1's rows.", "gate_up_rows // 128"),
        "inter_blocks": derived_axis("128-blocks of the intermediate size.", "inter_dim // 128"),
    },
    attrs={
        # sglang's trivial expert placement: every rank holds as many experts, rank r those
        # from r * n_experts on. No tensor of the call has the group's size, so the ranks say it.
        "ep_size": attr(
            "Ranks of the expert-parallel group; 1 without expert parallelism.",
            1,
            2,
            4,
            8,
            16,
            default=1,
            param_name="ep_size",
        ),
    },
    constraints=("topk <= global_experts",),
    inputs={
        "hidden_states": TensorSpec(
            description="The experts' input: each token's hidden state.",
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "topk_weights": TensorSpec(
            description=(
                "Each route's weight, a routed scaling factor folded in (GLM-5.3-Flash's rows "
                "sum to 2.5); 0 on a row padding the batch."
            ),
            shape=("n_tokens", "topk"),
            dtype=_FLOAT32,
            distribution=PaddedLogUniformDistribution(log2_lo="-4", log2_hi="0"),
        ),
        "topk_ids": TensorSpec(
            description=(
                "Each token's routed experts, as ids of the whole group: any of them, on this "
                "rank or not, distinct within a row. A row padding the batch to a captured size "
                "is the exception: sglang names expert 0 in every slot of it, at weight 0, so "
                "one expert may have topk routes from each of any number of rows."
            ),
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=PaddedTopkDistribution(lo=0, hi="global_experts - 1", pad=0),
        ),
        "w1": TensorSpec(
            description="Gate-up projection per expert held: gate rows, then up rows.",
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
            description="Down projection per expert held.",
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
        "swiglu_limit": ScalarSpec(
            description=("The SwiGLU clamp, applied before the SiLU: gate at most this, up within +/- this."),
            dtype=DType.FLOAT32,
            interval=(2.0**-149, _FLOAT32_LARGEST),
            default=10.0,
        ),
        "expert_offset": ScalarSpec(
            description=(
                "The group id of w1's first expert: this rank holds experts expert_offset to "
                "expert_offset + n_experts - 1, with expert_offset + n_experts <= global_experts "
                "(sglang passes moe_ep_rank * n_experts, one value per process: 0 without expert "
                "parallelism)."
            ),
            dtype=DType.INT32,
            interval=(0, 16383),
            default=0,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="This rank's share of the experts' output.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(same_as_tensor="hidden_states", param_name="out_dtype"),
            # as minimax_m2_fp8_moe's: the fp8 activations come to about 36 dB on the bench's
            # inputs, implementations rounding the second linear's bf16 input at other points
            error_bounds=SqnrBound(min_sqnr_db=30.0),
        )
    },
    layout_variants=_LAYOUTS,
    # atomics order the routing queues and the combine of some kernels
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=Fp8MoeExpertsEpReference(),
    baseline=Fp8MoeExpertsEpBaseline(),
)

CONTRACTS = (FP8_MOE_EXPERTS_EP,)
