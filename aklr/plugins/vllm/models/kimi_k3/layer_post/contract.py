# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Kimi-K3 MoE layer from its attention's output on one rank (o_proj's input) to the layer's MoE output, as vLLM
runs it on ROCm under tensor parallelism (``KimiDecoderLayer.forward_attn_residual`` from o_proj on,
``models/kimi_k3/amd/linear.py``): o_proj and the group's sum, the MLP side's attention-residual read, the latent
MoE (router, the routed experts on MXFP4 weights with MXFP4 activations, the shared experts) and the group's sums.

It has ``ranks="tp_size"``, as ``kimi_k3_latent_moe_tail``: every rank of the group calls it once a layer, on its
own inputs, and its sums run over the group in rank order.

A model is a scenario: Kimi-K3 at TP8 is model_dim 7168, o_cols 1536, latent_dim 3584, n_routed 896, topk 16,
inter_dim 384, shared_inter_dim 768 and 8 bank rows. So is a layer's place in the bank (the rows its MLP side
reads, whether the layer started a block): a launch is built for it, and Kimi-K3.1's 92 MoE layers are 15 of them."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    GateUpInterleavedScales,
    GateUpInterleavedWeight,
    LecunNormalDistribution,
    LogUniformDistribution,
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
from aklr.plugins.vllm.models.kimi_k3.layer_post.baseline import (
    KimiK3LayerPostBaseline,
    KimiK3LayerPostFp8Baseline,
)
from aklr.plugins.vllm.models.kimi_k3.layer_post.reference import (
    KimiK3LayerPostFp8Reference,
    KimiK3LayerPostReference,
)

__all__ = ["CONTRACTS", "KIMI_K3_LAYER_POST", "KIMI_K3_LAYER_POST_FP8"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_MXFP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_FINITE = FiniteDistribution()
# an RMSNorm's weight: about [0.5, 1.5]
_NORM_WEIGHT = LogUniformDistribution(log2_lo="-1", log2_hi="0.58")
_SITU = "situ(g, u) = 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)"


def _tensor(description, shape, dtype, distribution=_FINITE, *, weight=False, **kwargs):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=distribution,
        lifetime="weight" if weight else "per_call",
        **kwargs,
    )


def _bf16_linear(description, rows, cols):
    return _tensor(description, (rows, cols), _BF16, LecunNormalDistribution(fan_in=cols), weight=True)


def _e8m0_scales(fan_in: str) -> LogUniformDistribution:
    """MXFP4 block scales log-uniform over 2**-5 to 2**1 times 1 / sqrt(fan_in), as situv2_a4w4_moe draws them."""
    return LogUniformDistribution(
        log2_lo=f"-5 - bit_length({fan_in}) // 2", log2_hi=f"1 - bit_length({fan_in}) // 2"
    )


def _facts(shuffled: bool, scale_rank: int) -> tuple[LayoutFact, ...]:
    facts = {"w1.is_shuffled": shuffled, "w2.is_shuffled": shuffled, "w1_scale.ndim": scale_rank}
    return tuple(LayoutFact(location="tensor_attr", name=n, expected_value=v) for n, v in facts.items())


KIMI_K3_LAYER_POST = OpContract(
    contract_id="kimi_k3_layer_post@1.0",
    description=(
        "A Kimi-K3 MoE layer from its attention's output to its MoE output, on one rank of the TP group, as "
        "vLLM's KimiDecoderLayer runs it from o_proj on with the attention-residual bank and the latent MoE. a = "
        "the group's core o_weight^T summed, each rank's rounded to bf16, the sum rounded to bf16; p = prefix + "
        "a rounded to bf16, or a alone when new_block (the layer started a block of the bank: its prefix is "
        "empty), stored back to prefix. x, the MoE's input: the rows bank[:, :n_blocks] and p, each row r "
        "scoring (r . (res_proj_weight * res_norm_weight)) * rsqrt(mean(r**2) + eps), mixed by the softmax of "
        "the scores, the mix normalized by rsqrt(mean(mix**2) + eps) * post_norm_weight, rounded to bf16. x's "
        "projections by shared_gate_up_weight (gate rows, then up rows) and latent_down_weight, rounded to bf16, "
        "and by router_weight, the logits, in float32. Each token's topk experts by sigmoid(logit) + "
        "correction_bias, weighed by their sigmoid scores renormalized; each routed expert "
        f"down(situ(gate(z), up(z))) of its MXFP4 weights on the latent input z, its two linears taking their "
        f"inputs in MXFP4 per 1 x 32 (aiter's a4w4); {_SITU}. A rank's routed partial is its experts' weighted "
        "sum, its shared partial its shared experts' down(situ(gate, up)) rounded to bf16. latent = the group's "
        "routed partials summed, rounded to bf16; rank r's hidden columns r * model_dim / tp_size on become its "
        "shared partial's plus latent_up_weight(latent * rsqrt(mean(latent**2) + eps) * latent_norm_weight, "
        "rounded to bf16), rounded to bf16; out = the group's shared partials summed, rounded to bf16, the same "
        "on every rank. Every sum over the group runs in rank order. The ranks of a TP group hold the stream, "
        "the bank and the router and latent-down weights alike: rank q's 1 / tp_size of each of those two "
        "projections' rows is the one of its own x and weights, whichever rank's out it enters."
    ),
    op_type="layer_post",
    axes={
        "n_tokens": axis("Rows in this call: the step's tokens.", 1, 1024, is_var=True),
        "model_dim": axis("Hidden size.", 256, 8192, multiple_of=256),
        "o_cols": axis("o_proj's input: the attention's output on this rank.", 128, 8192, multiple_of=128),
        "n_bank_rows": axis("Rows the bank holds per token.", 1, 16),
        "latent_dim": axis("The routed experts' hidden size.", 256, 16384, multiple_of=256),
        "n_routed": axis("Routed experts: the router's rows.", 32, 1024, multiple_of=32),
        "inter_dim": axis("Routed expert intermediate size on this rank.", 128, 16384, multiple_of=128),
        "shared_inter_dim": axis(
            "Shared experts' intermediate size on this rank.", 128, 16384, multiple_of=128
        ),
        "shared_gate_up_rows": derived_axis(
            "shared_gate_up_weight's rows: gate, then up.", "2 * shared_inter_dim"
        ),
        "gate_up_rows": derived_axis("w1 rows: gate and up concatenated.", "2 * inter_dim"),
        "latent_blocks": derived_axis("w1 scale columns.", "latent_dim // 32"),
        "inter_blocks": derived_axis("w2 scale columns.", "inter_dim // 32"),
        "up_rows": derived_axis("Hidden columns a rank up-projects.", "model_dim // tp_size"),
    },
    attrs={
        "topk": attr("Routed experts per token.", 16, param_name="topk"),
        "tp_size": attr("Ranks of the TP group.", 8, 1, 2, 4, default=8, param_name="tp_size", abbrev="tp"),
        "n_blocks": attr(
            "Bank rows the MLP side reads: the rows written so far, a starting block's own among them.",
            8,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            default=8,
            param_name="n_blocks",
            abbrev="blocks",
        ),
        "new_block": attr(
            "Whether the layer started a block of the bank: its prefix is empty.",
            False,
            True,
            default=False,
            param_name="new_block",
            abbrev="new",
        ),
    },
    constraints=(
        "n_blocks <= n_bank_rows",
        "topk <= n_routed",
        # each rank's share of the two split projections' rows and of the up projection's
        "n_routed % tp_size == 0",
        "latent_dim % tp_size == 0",
        "model_dim % tp_size == 0",
    ),
    inputs={
        "core": _tensor(
            "The attention's output on this rank: o_proj's input.", ("n_tokens", "o_cols"), _BF16
        ),
        "prefix": _tensor(
            "The stream entering the layer's MLP side without the attention's output: this block's layer "
            "outputs so far, unread when new_block; p is stored back to it.",
            ("n_tokens", "model_dim"),
            _BF16,
            mutable=True,
            # a rank's o_proj partial is one bf16 rounding of a float32 sum a kernel adds in its own order: an
            # element of p a bf16 step from the reference's where that sum sits at a tie
            error_bounds=SqnrBound(min_sqnr_db=45.0),
        ),
        "bank": _tensor(
            "Each token's bank: the embedding, then the sum of each block of layers' outputs.",
            ("n_tokens", "n_bank_rows", "model_dim"),
            _BF16,
        ),
        "o_weight": _bf16_linear("o_proj's weight on this rank.", "model_dim", "o_cols"),
        "res_proj_weight": _tensor(
            "mlp_res_proj's weight: the score projection.",
            ("model_dim",),
            _BF16,
            # scores about N(0, 1) on N(0, 1) rows
            LecunNormalDistribution(fan_in="model_dim"),
            weight=True,
        ),
        "res_norm_weight": _tensor(
            "mlp_res_norm's weight.", ("model_dim",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "post_norm_weight": _tensor(
            "post_attention_layernorm's weight.", ("model_dim",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "router_weight": _bf16_linear("The router's projection (vLLM's gate).", "n_routed", "model_dim"),
        "correction_bias": _tensor(
            "Added to the scores to pick experts; never weighs them.",
            ("n_routed",),
            _FP32,
            # about 0.02 across, Kimi-K3's spread
            LecunNormalDistribution(fan_in="3 * n_routed"),
            weight=True,
        ),
        "latent_down_weight": _bf16_linear("routed_expert_down_proj's weight.", "latent_dim", "model_dim"),
        "shared_gate_up_weight": _bf16_linear(
            "The shared experts' gate_up_proj on this rank: gate rows, then up rows.",
            "shared_gate_up_rows",
            "model_dim",
        ),
        "shared_down_weight": _bf16_linear(
            "The shared experts' down projection on this rank.", "model_dim", "shared_inter_dim"
        ),
        "w1": _tensor(
            "Gate-up projection per routed expert: gate rows, then up rows.",
            ("n_routed", "gate_up_rows", "latent_dim"),
            _MXFP4,
            weight=True,
        ),
        "w1_scale": _tensor(
            "Per 1 x 32 block of w1.",
            ("n_routed", "gate_up_rows", "latent_blocks"),
            _E8M0,
            _e8m0_scales("latent_dim"),
            weight=True,
        ),
        "w2": _tensor(
            "Down projection per routed expert.", ("n_routed", "latent_dim", "inter_dim"), _MXFP4, weight=True
        ),
        "w2_scale": _tensor(
            "Per 1 x 32 block of w2.",
            ("n_routed", "latent_dim", "inter_blocks"),
            _E8M0,
            _e8m0_scales("inter_dim"),
            weight=True,
        ),
        "latent_norm_weight": _tensor(
            "routed_expert_norm's weight.", ("latent_dim",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "latent_up_weight": _bf16_linear(
            "This rank's rows of routed_expert_up_proj: hidden columns r * up_rows on.",
            "up_rows",
            "latent_dim",
        ),
        "eps": ScalarSpec(
            description="Added to every mean square: the scored rows', the mix's and the latent's.",
            dtype=DType.FLOAT32,
            interval=(9.999999747378752e-06, 1e-5),
            default=1e-5,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The layer's MoE output, the same on every rank.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(same_as_tensor="prefix"),
            # the routed experts' MXFP4 inputs: situv2_a4w4_moe's bound, the route op of the same stretch (aiter's
            # own kernels read 28-31 dB there)
            error_bounds=SqnrBound(min_sqnr_db=25.0),
        )
    },
    # row-major, or as vLLM holds SiTU experts for aiter's a4w4 path (situv2_a4w4_moe's layouts):
    # shuffle_weight_a16w4 and shuffle_scale_a16w4 without gate-up interleave, e8m0_shuffle for w2's scales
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
    # Bounded, not bitwise: the experts' sums are in the kernels' order.
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=KimiK3LayerPostReference(),
    baseline=KimiK3LayerPostBaseline(),
)

# the two projections an fp8 layer takes in float8_e4m3fn: (weight, its scale, rows, the scale's log2 range: the
# rows of a LeCun-normal weight over N(0, 1) codes, about 1 / sqrt(fan_in))
_FP8_DENSE = (
    ("o_weight", "o_scale", "model_dim", "o_proj's", (-6, -5)),
    (
        "shared_gate_up_weight",
        "shared_gate_up_scale",
        "shared_gate_up_rows",
        "the shared experts' gate_up_proj's",
        (-7, -6),
    ),
)


def _with_fp8_dense(contract: OpContract) -> OpContract:
    """The contract whose o_proj and shared gate_up weights are float8_e4m3fn, each row by its fp32 scale (the format
    of kimi_k3_fp8_linear and of vLLM's fp8_per_channel weights, max |row| / 448 of the bf16 weight)."""
    inputs = {}
    for name, spec in contract.inputs.items():
        inputs[name] = spec
        for weight, scale, rows, what, (lo, hi) in _FP8_DENSE:
            if name != weight:
                continue
            inputs[name] = _tensor(
                f"{spec.description} As float8_e4m3fn codes, row-major, each row by its {scale}.",
                spec.shape,
                _FP8,
                weight=True,
            )
            inputs[scale] = _tensor(
                f"{what} dequantization scale, a row's (max |row| / 448 of its bf16 weight).",
                (rows, 1),
                _FP32,
                LogUniformDistribution(log2_lo=lo, log2_hi=hi),
                weight=True,
            )
    fields = {name: getattr(contract, name) for name in type(contract).model_fields}
    fields.update(
        contract_id="kimi_k3_layer_post_fp8@1.0",
        description=contract.description
        + " o_weight and shared_gate_up_weight are float8_e4m3fn codes, each row by its float32 scale (o_scale, "
        "shared_gate_up_scale): a row of their projections is (the row's codes . x, the products summed in "
        "float32) * its scale, as of the bf16 weights it is the row's sum, rounded to bf16 where theirs is.",
        inputs=inputs,
        reference=KimiK3LayerPostFp8Reference(),
        baseline=KimiK3LayerPostFp8Baseline(),
    )
    return OpContract(**fields)


KIMI_K3_LAYER_POST_FP8 = _with_fp8_dense(KIMI_K3_LAYER_POST)

CONTRACTS = (KIMI_K3_LAYER_POST, KIMI_K3_LAYER_POST_FP8)
