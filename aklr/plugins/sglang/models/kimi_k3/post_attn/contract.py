# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_post_attn: a Kimi-K3 / K3.1 MoE layer from o_proj on, in SGLang's Daily path. The monokernel
package's kimik3_post_attn with one difference: the shared experts' gate and up reach SiTU in float32."""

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
from aklr.plugins.sglang.models.kimi_k3.post_attn.baseline import Kimik3PostAttnBaseline
from aklr.plugins.sglang.models.kimi_k3.post_attn.reference import KimiK3PostAttnReference

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))


_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))


_MXFP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))


_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))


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
    """MXFP4 block scales log-uniform over 2**-5 to 2**1 times 1 / sqrt(fan_in), as kimi_k3_latent_moe
    draws them."""
    return LogUniformDistribution(
        log2_lo=f"-5 - bit_length({fan_in}) // 2", log2_hi=f"1 - bit_length({fan_in}) // 2"
    )


def _facts(shuffled: bool, scale_rank: int) -> tuple[LayoutFact, ...]:
    facts = {"w1.is_shuffled": shuffled, "w2.is_shuffled": shuffled, "w1_scale.ndim": scale_rank}
    return tuple(LayoutFact(location="tensor_attr", name=n, expected_value=v) for n, v in facts.items())


def _variant(flag: str, flag_description: str, flag_abbrev: str) -> dict:
    """A layer's place in the bank, which a launch is built for: a scenario, as attn_res's, so every layer
    variant has its kernel file and its measured workloads."""
    return {
        "n_blocks": attr(
            "Bank rows written so far, all of which the mix reads.",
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
        flag: attr(flag_description, False, True, default=False, param_name=flag, abbrev=flag_abbrev),
    }


KIMI_K3_POST_ATTN = OpContract(
    contract_id="kimi_k3_post_attn@1.0",
    description=(
        "A Kimi-K3 MoE layer from its attention's output to the stream leaving the layer, on one rank "
        "of the TP group, as sglang's KimiK3DecoderLayer runs it from o_proj on with the "
        "attention-residual bank and the latent MoE. a = the group's core o_weight^T summed, each "
        "rank's rounded to bf16; p = prefix + a rounded to bf16, or a alone when new_block (the layer "
        "started a block of the bank: its prefix is empty). x, the MoE's input: the rows "
        "bank[:, :n_blocks] and p, each row r scoring (r . (res_proj_weight * res_norm_weight)) * "
        "rsqrt(mean(r**2) + eps), mixed by the softmax of the scores, the mix normalized by "
        "rsqrt(mean(mix**2) + eps) * post_norm_weight. The front: x's projections by "
        "latent_down_weight, rounded to bf16, and by "
        "shared_gate_up_weight (gate rows, then up rows) and router_weight, in float32 (SGLang 1.0.0's fp32 front). Each token's topk experts by sigmoid(logit) + correction_bias, weighed by their "
        "sigmoid scores renormalized; each routed expert down(situ(gate(z), up(z))) of its MXFP4 weights "
        f"on the latent input z, its two linears taking their inputs in MXFP8 per 1 x 32; {_SITU}. "
        "latent and shared: the group's routed sums and shared experts' down(situ(gate, up)) summed, "
        "each rank's rounded to bf16. out = latent_up(latent * rsqrt(mean(latent**2) + eps) * "
        "latent_norm_weight, rounded to bf16) + shared + p. Every sum over the group runs in rank order. "
        "The ranks of a TP group hold the stream, the bank and the router, latent-down and latent-up "
        "weights alike: rank q's 1 / tp_size of each of those three projections' rows is the one of its "
        "own x and weights (latent-up's of its own latent_norm_weight), whichever rank's out it enters. "
        "Premise: this op's launches on one GPU run one after another, replays of captured graphs included (a "
        "later launch starts after the earlier one has finished, on the same stream or behind an event of it), "
        "and every rank calls it once a layer in the same order. Its scratch, peer buffers, epoch words and "
        "stream buffer are one per device and group size; a launch that ran while another one was in flight "
        "fails the wait guard at its workgroups' exit and stops, though a launch that finished first may "
        "already have handed its output on."
    ),
    op_type="post_attn",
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
    },
    attrs={
        "topk": attr("Routed experts per token.", 16, param_name="topk"),
        "tp_size": attr("Ranks of the TP group.", 1, 2, 4, 8, default=1, param_name="tp_size"),
        **_variant("new_block", "Whether the layer started a block of the bank: its prefix is empty.", "new"),
    },
    constraints=(
        "n_blocks <= n_bank_rows",
        "topk <= n_routed",
        # each rank's share of the three split projections' rows
        "n_routed % tp_size == 0",
        "latent_dim % tp_size == 0",
        "model_dim % tp_size == 0",
    ),
    inputs={
        "core": _tensor(
            "The attention's output on this rank: o_proj's input.", ("n_tokens", "o_cols"), _BF16
        ),
        "prefix": _tensor(
            "The stream entering the layer's MLP side without the attention's output: this block's "
            "layer outputs so far; unread when new_block.",
            ("n_tokens", "model_dim"),
            _BF16,
            # the group's stream, alike on every rank: each column of out is formed by one rank, from its p
            shared=True,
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
        "router_weight": _bf16_linear("The router's projection.", "n_routed", "model_dim"),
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
        "latent_up_weight": _bf16_linear("routed_expert_up_proj's weight.", "model_dim", "latent_dim"),
        "eps": ScalarSpec(
            description="Added to every mean square: the scored rows', the mix's and the latent's.",
            dtype=DType.FLOAT32,
            interval=(9.999999747378752e-06, 1e-5),
            default=1e-5,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The stream leaving the layer: p plus the MoE's output.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(same_as_tensor="prefix"),
            # the stream carries the MoE's rounding: the routed experts' MXFP8 inputs, as kimi_k3_latent_moe's
            error_bounds=SqnrBound(min_sqnr_db=30.0),
        )
    },
    # row-major, or as sglang holds SiTU experts for aiter's a8w4 path: shuffle_weight_a16w4's
    # gate-up-interleaved tiles, the scales shuffled 2-D (kimi_k3_latent_moe's layouts)
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(layouts={}, detect_facts=_facts(False, 3)),
            "gate_up_interleaved": LayoutVariant(
                layouts={
                    "w1": GateUpInterleavedWeight(gate_up=True),
                    "w2": GateUpInterleavedWeight(gate_up=False),
                    "w1_scale": GateUpInterleavedScales(gate_up=True),
                    "w2_scale": GateUpInterleavedScales(gate_up=False),
                },
                detect_facts=_facts(True, 2),
            ),
        }
    ),
    # Bounded, not bitwise: the experts' sums are in the kernels' order.
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=KimiK3PostAttnReference(),
    baseline=Kimik3PostAttnBaseline(),
)


CONTRACTS = (KIMI_K3_POST_ATTN,)

__all__ = ["CONTRACTS", "KIMI_K3_POST_ATTN"]
