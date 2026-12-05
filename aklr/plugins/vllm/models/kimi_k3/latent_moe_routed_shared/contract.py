# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Kimi-K3.1 latent MoE layer past amd_kernels' 192 rows from its rows to what its tail takes, as vLLM's
Kimi-K3.1 image runs it on its stock path (``KimiMoE.forward``, ``models/kimi_k3/amd/linear.py``;
``ROCmLatentMoERunner._fused_forward``): the routed half (the gate's GEMM, the latent down projection's GEMM, the
router's top-k, then aiter's fused MoE: SiTUv2 experts with MXFP4 weights, which rounds the latent rows to MXFP4
itself) and, beside it on a stream of their own, the shared experts (vLLM's ``KimiMLP`` on the rank's shards: the
gate | up projection, SiTU, the down projection), which the runner joins before the tail.

The op is both, from the layer's rows: the choice, the routed experts' output and the rank's shared partial. The
routed half and the shared experts read the same rows, so a kernel can read them, and the layer's four dense
weights, in one launch (the choice, the latent rows rounded to MXFP4 and the shared partial) and run the experts on
the rounded rows behind it (``situv2_a4w4_moe_prequant``'s); the stock path's second stream then has nothing of
the layer. The choice is an output so that the check can tell a tied choice from a wrong output.

One op and not one for each stretch, because what the op saves is launches the stock chain has between such
stretches' baselines: a front would be timed against three of vLLM's launches and the experts against aiter's call
on rounded rows, which neither rounds nor exists in the stock chain. Here the baseline is the stock chain itself,
nothing in it counted twice or left out, and one verdict decides the layer."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    DType,
    FiniteDistribution,
    GateUpInterleavedScales,
    GateUpInterleavedWeight,
    LecunNormalDistribution,
    LogUniformDistribution,
    SqnrBound,
    ToleranceBound,
    tolerance,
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
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_shared.contract import KIMI_K3_LATENT_MOE_FRONT_SHARED
from aklr.plugins.vllm.models.kimi_k3.latent_moe_routed_shared.baseline import (
    KimiK3LatentMoeRoutedSharedBaseline,
)
from aklr.plugins.vllm.models.kimi_k3.latent_moe_routed_shared.reference import (
    KimiK3LatentMoeRoutedSharedReference,
)

__all__ = ["CONTRACTS", "KIMI_K3_LATENT_MOE_ROUTED_SHARED"]

# the shared experts' axes, weights and partial as the front with shared experts states them
_SHARED = KIMI_K3_LATENT_MOE_FRONT_SHARED
_FLOAT32_LARGEST = DTYPE_TRAITS["float32"].largest_finite_value
_SAME_AS_X = DTypeSpec(same_as_tensor="x")
_FLOAT32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_FINITE = FiniteDistribution()
_WEIGHT = LecunNormalDistribution(fan_in="hidden_size")


def _e8m0_scales(fan_in: str) -> LogUniformDistribution:
    return LogUniformDistribution(
        log2_lo=f"-5 - bit_length({fan_in}) // 2", log2_hi=f"1 - bit_length({fan_in}) // 2"
    )


def _facts(shuffled: bool, scale_rank: int) -> tuple[LayoutFact, ...]:
    facts = {"w1.is_shuffled": shuffled, "w2.is_shuffled": shuffled, "w1_scale.ndim": scale_rank}
    return tuple(LayoutFact(location="tensor_attr", name=n, expected_value=v) for n, v in facts.items())


def _beta(description: str) -> ScalarSpec:
    return ScalarSpec(
        description=description,
        dtype=DType.FLOAT32,
        interval=(2.0**-126, DTYPE_TRAITS["float32"].largest_finite_value),
    )


KIMI_K3_LATENT_MOE_ROUTED_SHARED = OpContract(
    contract_id="kimi_k3_latent_moe_routed_shared@1.0",
    description=(
        "logits = float32(x @ gate_weight.T); s = 1 / (1 + 2^(float32(-log2(e) * logits))); each token's topk "
        "experts are those of the largest s + correction_bias, the largest first, equal ones by aiter's rank: "
        "topk_ids, and topk_weights their s times routed_scaling_factor / their sum (in slot order). latent = "
        "bf16(x @ down_weight.T), rounded to MXFP4 per 32 columns (an e8m0 scale from the largest magnitude, e2m1 "
        "codes to nearest, ties to even). out: each rounded token through its topk experts, "
        "down(situ(gate(t)) * linear(up(t))) of fp4 weights at an e8m0 scale per 32, the second stage's "
        "activations rounded to MXFP4, weighted by its topk_weights, summed. w1 keeps the gate rows before the up "
        "rows; aiter's a16w4 shuffle, gate and up not interleaved, holds both weights and both scales. (vLLM's "
        "gate, aiter's biased top-k of one group, the routed experts' down projection and aiter's fused MoE on "
        "it: the routed half of a latent MoE layer on vLLM's stock path.) shared = bf16(h @ shared_down_weight.T), "
        "h = bf16(situ(g, u)), g | u = bf16(x @ shared_gate_up_weight.T) (the gate rows, then the up rows), "
        "situ(g, u) = 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25): the rank's shared experts as vLLM's KimiMLP "
        "computes them, each step rounded to bf16, of the same rows."
    ),
    op_type="latent_moe_routed_shared",
    axes={
        "n_tokens": axis("Rows of the step.", 1, 65536, is_var=True),
        "hidden_size": axis("Width of the model's hidden rows.", 256, 16384, multiple_of=256),
        "n_experts": axis("Routed experts.", 1, 1024),
        "latent_size": axis("Width of the routed experts' latent rows.", 128, 8192, multiple_of=128),
        "topk": axis("Experts per token.", 1, 32),
        "inter_dim": axis("Expert intermediate size.", 128, 16384, multiple_of=128),
        "gate_up_rows": derived_axis("w1 rows: gate and up concatenated.", "2 * inter_dim"),
        "latent_blocks": derived_axis("w1 scale columns.", "latent_size // 32"),
        "inter_blocks": derived_axis("w2 scale columns.", "inter_dim // 32"),
        "shared_size": _SHARED.axes["shared_size"],
        "shared_gate_up_rows": _SHARED.axes["shared_gate_up_rows"],
    },
    constraints=("topk <= n_experts",),
    # the rows and the four dense weights first, as the launch that reads them takes them; then the experts'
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
            distribution=_FINITE,
            lifetime="weight",
        ),
        "down_weight": TensorSpec(
            description="The routed experts' down projection (routed_expert_down_proj), in the checkpoint's rows.",
            shape=("latent_size", "hidden_size"),
            dtype=_SAME_AS_X,
            distribution=_WEIGHT,
            lifetime="weight",
        ),
        "shared_gate_up_weight": _SHARED.inputs["shared_gate_up_weight"],
        "shared_down_weight": _SHARED.inputs["shared_down_weight"],
        "w1": TensorSpec(
            description="Gate-up projection per expert: gate rows, then up rows.",
            shape=("n_experts", "gate_up_rows", "latent_size"),
            dtype=_FP4,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w2": TensorSpec(
            description="Down projection per expert.",
            shape=("n_experts", "latent_size", "inter_dim"),
            dtype=_FP4,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w1_scale": TensorSpec(
            description="Per 1 x 32 block of w1.",
            shape=("n_experts", "gate_up_rows", "latent_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("latent_size"),
            lifetime="weight",
        ),
        "w2_scale": TensorSpec(
            description="Per 1 x 32 block of w2.",
            shape=("n_experts", "latent_size", "inter_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("inter_dim"),
            lifetime="weight",
        ),
        "beta": _beta("SiTUv2 gate saturation."),
        "linear_beta": _beta("SiTUv2 up saturation."),
        "routed_scaling_factor": ScalarSpec(
            description="Multiplies every weight.",
            dtype=DType.FLOAT32,
            interval=(-_FLOAT32_LARGEST, _FLOAT32_LARGEST),
            default=1.0,
        ),
    },
    outputs={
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
            # the reference's check holds the choice to its scores within the front's slack, then bit for bit
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
        "out": TensorSpec(
            description="Routing-weighted sum of the chosen experts' outputs.",
            shape=("n_tokens", "latent_size"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,), default=DType.BFLOAT16, param_name="out_dtype"),
            # situv2_a4w4_moe's bound, the same stages: against the experts' output of the kernel's own choice
            # wherever the check accepts that choice (reference.py)
            error_bounds=SqnrBound(min_sqnr_db=25.0),
        ),
        "shared": _SHARED.outputs["shared"],
    },
    # the experts' weights as vLLM holds them for aiter's a4w4 (situv2_a4w4_moe_prequant's variants)
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(layouts={}, detect_facts=_facts(False, 3)),
            "a16w4_shuffled": LayoutVariant(
                layouts={
                    "w1": GateUpInterleavedWeight(gate_up=False),
                    "w2": GateUpInterleavedWeight(gate_up=False),
                    "w1_scale": GateUpInterleavedScales(gate_up=False),
                    "w2_scale": GateUpInterleavedScales(gate_up=False),
                },
                detect_facts=_facts(True, 2),
            ),
        }
    ),
    # stage 2 combines with atomics
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=KimiK3LatentMoeRoutedSharedReference(),
    baseline=KimiK3LatentMoeRoutedSharedBaseline(),
)

CONTRACTS = (KIMI_K3_LATENT_MOE_ROUTED_SHARED,)
