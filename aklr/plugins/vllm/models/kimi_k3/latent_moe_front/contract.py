# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The front of Kimi-K3's latent MoE layer as vLLM 0.34.0 runs it before the experts (``KimiMoE.forward``,
``models/kimi_k3/amd/linear.py``; ``ROCmLatentMoERunner``): the gate's float32 logits, the router's top-k of them
and the routed experts' latent down projection, three launches of vLLM's, of the same rows.

The op computes the three in one launch. Its outputs are what vLLM's own calls return: the logits (the gate's),
the bf16 latent rows (``routed_input_transform``'s), the top-k weights and ids (the router's: aiter's biased top-k
of one group), so that aiter's fused MoE and the shared experts run on them as vLLM calls them."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    GEMM_BF16_SNR,
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    ToleranceBound,
    tolerance,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front.baseline import (
    KimiK3LatentMoeFrontBaseline,
    KimiK3LatentMoeFrontFp8Baseline,
)
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front.reference import (
    KimiK3LatentMoeFrontFp8Reference,
    KimiK3LatentMoeFrontReference,
)

__all__ = ["CONTRACTS", "KIMI_K3_LATENT_MOE_FRONT", "KIMI_K3_LATENT_MOE_FRONT_FP8"]

_FLOAT32_LARGEST = DTYPE_TRAITS["float32"].largest_finite_value
_SAME_AS_X = DTypeSpec(same_as_tensor="x")
_FLOAT32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FINITE = FiniteDistribution()
_WEIGHT = LecunNormalDistribution(fan_in="hidden_size")
# The op takes any finite correction bias; validation draws a narrow one, N(0, 2**-16): a bias as wide as the
# scores (N(0, 1)) decides every token's choice by itself, the same few experts at any row count, so the choice
# would be checked on hardly any ties of the scores
_BIAS = LecunNormalDistribution(fan_in=2**16)

KIMI_K3_LATENT_MOE_FRONT = OpContract(
    contract_id="kimi_k3_latent_moe_front@1.0",
    description=(
        "logits = float32(x @ gate_weight.T); s = 1 / (1 + 2^(float32(-log2(e) * logits))); each token's topk "
        "experts are those of the largest s + correction_bias, the largest first, equal ones by aiter's rank: "
        "topk_ids, and topk_weights their s times routed_scaling_factor / their sum (in slot order). latent = "
        "bf16(x @ down_weight.T). (vLLM's gate, aiter's biased top-k of one group and the routed experts' down "
        "projection: what its stock latent-MoE path hands aiter's fused MoE.)"
    ),
    op_type="latent_moe_front",
    axes={
        "n_tokens": axis("Rows of the step.", 1, 65536, is_var=True),
        "hidden_size": axis("Width of the model's hidden rows.", 256, 16384, multiple_of=256),
        "n_experts": axis("Routed experts the gate scores.", 1, 1024),
        "latent_size": axis("Width of the routed experts' latent rows.", 32, 8192, multiple_of=32),
        "topk": axis("Experts chosen per token.", 1, 1024),
    },
    constraints=("topk <= n_experts",),
    inputs={
        "x": TensorSpec(
            description="The layer's input rows (vLLM's hidden_states).",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "gate_weight": TensorSpec(
            description="The router's gate (vLLM's gate.weight), an expert a row.",
            shape=("n_experts", "hidden_size"),
            dtype=_SAME_AS_X,
            distribution=_WEIGHT,
            lifetime="weight",
        ),
        "correction_bias": TensorSpec(
            description="Per-expert bias added to the scores for the choice only (e_score_correction_bias).",
            shape=("n_experts",),
            dtype=_FLOAT32,
            distribution=_BIAS,
            lifetime="weight",
        ),
        "down_weight": TensorSpec(
            description="The routed experts' down projection (routed_expert_down_proj), in the checkpoint's rows.",
            shape=("latent_size", "hidden_size"),
            dtype=_SAME_AS_X,
            distribution=_WEIGHT,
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
        "logits": TensorSpec(
            description="The gate's logits, as GateLinear returns them.",
            shape=("n_tokens", "n_experts"),
            dtype=_FLOAT32,
            error_bounds=tolerance(DType.FLOAT32),
        ),
        "topk_weights": TensorSpec(
            description="The chosen experts' unbiased scores, renormalized and scaled.",
            shape=("n_tokens", "topk"),
            dtype=_FLOAT32,
            error_bounds=tolerance(DType.FLOAT32),
        ),
        "topk_ids": TensorSpec(
            description="Chosen experts, by descending biased score.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # the reference's check holds the choice to its scores within SCORE_SLACK, then bit for bit
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
        "latent": TensorSpec(
            description="The routed experts' latent rows, as routed_input_transform returns them.",
            shape=("n_tokens", "latent_size"),
            dtype=_SAME_AS_X,
            error_bounds=GEMM_BF16_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=KimiK3LatentMoeFrontReference(),
    baseline=KimiK3LatentMoeFrontBaseline(),
)


def _with_fp8_down(contract: OpContract) -> OpContract:
    """The contract whose latent down projection's weight is float8_e4m3fn, each row by its float32 scale (max |row|
    / 448 of the bf16 weight: kimi_k3_fp8_linear's format); the rows, the gate and the top-k stay as they are."""
    inputs = {}
    for name, spec in contract.inputs.items():
        if name != "down_weight":
            inputs[name] = spec
            continue
        inputs[name] = TensorSpec(
            description=f"{spec.description} As float8_e4m3fn codes, each row by its down_scale.",
            shape=spec.shape,
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            distribution=_FINITE,
            lifetime="weight",
        )
        inputs["down_scale"] = TensorSpec(
            description="down_weight's dequantization scale, a row's.",
            shape=("latent_size", 1),
            dtype=_FLOAT32,
            # down_weight's rows are N(0, 1) codes: the weights about LeCun normal, 2**-6.5 at hidden_size 7168
            distribution=LogUniformDistribution(log2_lo=-7, log2_hi=-6),
            lifetime="weight",
        )
    fields = {name: getattr(contract, name) for name in type(contract).model_fields}
    fields.update(
        contract_id="kimi_k3_latent_moe_front_fp8@1.0",
        description=contract.description
        + " down_weight is float8_e4m3fn codes, each row by its float32 down_scale: latent is bf16((x . the row's "
        "codes, summed in float32) * its scale).",
        inputs=inputs,
        reference=KimiK3LatentMoeFrontFp8Reference(),
        baseline=KimiK3LatentMoeFrontFp8Baseline(),
    )
    return OpContract(**fields)


KIMI_K3_LATENT_MOE_FRONT_FP8 = _with_fp8_down(KIMI_K3_LATENT_MOE_FRONT)

CONTRACTS = (KIMI_K3_LATENT_MOE_FRONT, KIMI_K3_LATENT_MOE_FRONT_FP8)
