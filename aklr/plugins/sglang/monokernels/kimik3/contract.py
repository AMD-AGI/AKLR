# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's launches on one rank of the TP group, one contract per kind:

- ``kimik3_post_attn``: an MoE layer from its attention's output on this rank (o_proj's input) to the
  stream leaving the layer: o_proj and the group's sum, the MLP side's attention-residual read, the
  latent MoE and the group's sums (the 92 MoE layers, whichever their attention).

  It has ``ranks="tp_size"``, as ``mega_moe``: every rank of the group calls it once a step, on its own
  inputs, and its sums run over the group in rank order.
- ``kimik3_kda_front``: a KDA layer from the stream entering it to its attention's output on this rank
  (o_proj's input): the attention side's attention-residual read, the in-projections, the causal
  convolution, the gated delta rule over each request's draft chain in ReplaySSM ring mode, and the gated
  output norm (the 68 KDA layers with an MoE). One rank's own: the heads are split over the group.
- ``kimik3_mla_front``: an MLA layer under decode context parallelism from the stream entering it to what
  its verify reads (the 24 MLA layers): the attention side's attention-residual read, fused_qkv_a, the q_a and
  kv_a norms, q_b and the absorb by w_kc, the query packed in float8_e4m3fn with every rank's heads, the KV
  write's rows in float8_e4m3fn and the output gate's g_proj. It has ``ranks="tp_size"``: each rank computes its
  own heads' query and takes the others' from the ranks that computed them.

A model is a scenario: Kimi-K3 at TP8 is model_dim 7168, o_cols 1536, latent_dim 3584, n_routed 896,
topk 16, inter_dim 384, shared_inter_dim 768 and 8 bank rows. So is a layer's place in the bank (the rows
written so far, whether the layer starts a block): Kimi-K3's layers are 15 of them a launch.
"""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    GateUpInterleavedScales,
    GateUpInterleavedWeight,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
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
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.monokernels.kimik3.baseline import (
    Kimik3KdaFrontBaseline,
    Kimik3MlaFrontBaseline,
    Kimik3PostAttnBaseline,
)
from aklr.plugins.sglang.monokernels.kimik3.reference import (
    HEAD_DIM,
    Kimik3KdaFrontReference,
    Kimik3MlaFrontReference,
    Kimik3PostAttnReference,
)

__all__ = ["CONTRACTS", "KIMIK3_KDA_FRONT", "KIMIK3_MLA_FRONT", "KIMIK3_POST_ATTN"]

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


KIMIK3_POST_ATTN = OpContract(
    contract_id="kimik3_post_attn@1.0",
    description=(
        "A Kimi-K3 MoE layer from its attention's output to the stream leaving the layer, on one rank "
        "of the TP group, as sglang's KimiK3DecoderLayer runs it from o_proj on with the "
        "attention-residual bank and the latent MoE. a = the group's core o_weight^T summed, each "
        "rank's rounded to bf16; p = prefix + a rounded to bf16, or a alone when new_block (the layer "
        "started a block of the bank: its prefix is empty). x, the MoE's input: the rows "
        "bank[:, :n_blocks] and p, each row r scoring (r . (res_proj_weight * res_norm_weight)) * "
        "rsqrt(mean(r**2) + eps), mixed by the softmax of the scores, the mix normalized by "
        "rsqrt(mean(mix**2) + eps) * post_norm_weight. The front: x's projections by "
        "latent_down_weight, rounded to bf16, and by shared_gate_up_weight (gate rows, then up rows) and "
        "router_weight, in float32. Each token's topk experts by sigmoid(logit) + correction_bias, weighed by their "
        "sigmoid scores renormalized; each routed expert down(situ(gate(z), up(z))) of its MXFP4 weights "
        f"on the latent input z, its two linears taking their inputs in MXFP8 per 1 x 32; {_SITU}. "
        "latent and shared: the group's routed sums and shared experts' down(situ(gate, up)) summed, "
        "each rank's rounded to bf16. up = latent_up(latent * latent_norm_weight, "
        "rounded to bf16) * rsqrt(mean(latent**2) + eps), rounded to bf16; out = up + shared + p, summed in "
        "float32 and rounded once. Every sum over the group runs in rank order. "
        "The ranks of a TP group hold the stream, the bank and the router, latent-down and latent-up "
        "weights alike: rank q's 1 / tp_size of each of those three projections' rows is the one of its "
        "own x and weights (latent-up's of its own latent_norm_weight), whichever rank's out it enters. "
        "Its launches keep one set of buffers and one epoch a rank: two of them in flight at once on one device "
        "stop at least one at its workgroups' exit, though the one that got out first may already have handed "
        "its output on."
    ),
    op_type="kimik3",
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
    reference=Kimik3PostAttnReference(),
    baseline=Kimik3PostAttnBaseline(),
)

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
# A call writes a live request's slot, line and ring rows 0 to n_verify_tokens - 1 and leaves every other entry of
# the pools as it was: the check (Kimik3KdaFrontReference.check) holds those word for word and bounds the states
# over the entries the call writes only. A convolution input is a projection's output rounded to bf16 and a
# convolution output the SiLU of four taps' sum rounded to bf16: a kernel that sums either in another order lands,
# next to a rounding midpoint, on the other neighbour, an ulp away, and near zero that is many times the value,
# which no per-element bound fits. Measured on MI355X over the whole pools of the bench's workloads (64 slots, 16
# lines, rings of 16 rows): the convolution's state 87 dB and windows 83 dB at the least, the rings' values, keys
# and gates 85 to 86 dB, their betas 108 dB; SGLang's own path (the baseline) needed bounds of 70 / 65 / 70 / 90 dB
# there. The written entries of a one-request workload hold 18.6 / 12.5 / 19.4 (values, keys) / 12.5 (gates) /
# 27 dB (betas) less than the whole pool's energy at the most (17 draws), so each bound here is the whole-pool one
# less that, rounded down: written entries that met the whole-pool bound meet it.
_CONV_STATE = SqnrBound(min_sqnr_db=50.0)
_CONV_WINDOW = SqnrBound(min_sqnr_db=50.0)
_RING = SqnrBound(min_sqnr_db=50.0)
_RING_G = SqnrBound(min_sqnr_db=55.0)
_RING_BETA = SqnrBound(min_sqnr_db=60.0)


def _state(description, shape, dtype, bound, distribution=_FINITE):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=distribution,
        mutable=True,
        error_bounds=bound,
    )


def _ring(what, shape, dtype, bound):
    return _state(
        f"Each slot's ReplaySSM ring of {what}, a row per token: a live request's tokens write rows 0 on of "
        "its slot, the other rows stay.",
        shape,
        dtype,
        bound,
    )


KIMIK3_KDA_FRONT = OpContract(
    contract_id="kimik3_kda_front@1.0",
    description=(
        "A Kimi-K3 KDA layer from the stream entering it to its attention's output on one rank of the TP "
        "group, in a DSpark verify step in ReplaySSM ring mode, as sglang's KimiK3DecoderLayer runs it up "
        "to o_proj. x: the rows bank[:, :n_blocks] and prefix, each row r scoring (r . (res_proj_weight * "
        "res_norm_weight)) * rsqrt(mean(r**2) + eps), mixed by the softmax of the scores, the mix "
        "normalized by rsqrt(mean(mix**2) + eps) * in_norm_weight, rounded to bf16; with write_bank, "
        "bank[:, n_blocks] = prefix. The projections, each rounded to bf16: x qkvg_weight^T (every query "
        "head's channels, every key head's, every value head's, then every head's output gate), x "
        "bfa_weight^T (the gate's 128 inputs f_a, then each head's beta input b; its other columns are "
        "padding) and a = f_a fb_weight^T (a head's 128 key channels after another). Request r verifies "
        "tokens r * T to r * T + T - 1 (T = n_verify_tokens) from its distinct slot s = cache_indices[r]; a "
        "request whose slot is -1 is padding: it changes no slot or line, and its core is zero. A live "
        "request's convolution input is conv_state[s]'s three rows, oldest first, then its tokens' query, "
        "key and value channels: token t's channel c is SiLU of the sum of the four inputs ending at it "
        "times conv_weight[c], oldest first, rounded to bf16; conv_window[window_indices[r], t] takes the "
        "last three inputs, oldest first, and conv_state[s] the last three of the chain. Head h: q is "
        "L2-normalized (epsilon 1e-6 added to the sum of squares) and multiplied by scale, k is "
        "L2-normalized; g = lower_bound * sigmoid(exp(a_log[h]) * (a + dt_bias[h])), beta = sigmoid(b); "
        "from S = ssm_state[s, h] ([value, key]), each token in turn: S = S * exp(g) along the key, S = S "
        "+ ((v - S k) * beta) outer k, o = S q. Rows 0 to T - 1 of slot s's rings take each token's "
        "convolved value (ring_v), convolved key before its normalization (ring_k), g (ring_g) and beta "
        "(ring_beta). core = o * rsqrt(mean(o**2) + eps) * onorm_weight * sigmoid(the head's output "
        "gate), the mean over a head's 128, rounded to bf16. ssm_state, the other ring rows, unindexed "
        "slots and lines and all other inputs are preserved. Preconditions: every window index is "
        "non-negative; every verify step is followed by the accept commit with at least one token accepted "
        "for each live request, which overwrites conv_state from conv_window, so the conv_state this call "
        "leaves is not read back; padding rows use the reserved state slot 0. "
        "Its launches keep one set of buffers and one epoch a rank: two of them in flight at once on one device stop "
        "at least one at its workgroups' exit, though the one that got out first may already have handed its output on."
    ),
    op_type="kimik3",
    axes={
        "n_requests": axis(
            "Requests verified, sglang's graph padding requests included.", 1, 2048, is_var=True
        ),
        "n_verify_tokens": axis("Tokens a request verifies: its draft chain.", 3, 8),
        "n_tokens": axis("Tokens verified.", 3, 16384, is_var=True),
        "model_dim": axis("Hidden size.", 256, 8192, multiple_of=256),
        "n_heads": axis("KDA heads on this rank, query, key and value alike.", 1, 128),
        "n_bank_rows": axis("Rows the bank holds per token.", 2, 16),
        "proj": derived_axis("A projection's width: every head's 128.", f"n_heads * {HEAD_DIM}"),
        "conv_dim": derived_axis(
            "Convolution channels: every query head's, then every key head's, then every value head's.",
            f"3 * n_heads * {HEAD_DIM}",
        ),
        "qkvg_rows": derived_axis(
            "qkvg_weight's rows: the convolution's channels, then every head's output gate.",
            f"4 * n_heads * {HEAD_DIM}",
        ),
        "bfa_rows": derived_axis(
            "bfa_weight's rows: f_a's 128, a b per head, padded to a multiple of 16.",
            f"ceil_div({HEAD_DIM} + n_heads, 16) * 16",
        ),
        "n_slots": axis("Allocated state slots.", 1, 16384, is_var=True, any_size=True),
        "n_lines": axis("Allocated convolution window lines.", 1, 16384, is_var=True, any_size=True),
        "ring_len": axis("Rows of a slot's ring per head.", 3, 256, is_var=True, any_size=True),
    },
    attrs=_variant(
        "write_bank", "Whether the prefix also becomes bank row n_blocks: the layer starts a block.", "write"
    ),
    constraints=(
        "n_blocks <= n_bank_rows",
        "(not write_bank) or n_blocks < n_bank_rows",
        "n_tokens == n_requests * n_verify_tokens",
        "ring_len >= n_verify_tokens",
        # drawn slots are distinct, -1 among them at most once
        "n_requests <= n_slots + 1",
        "n_requests <= n_lines",
    ),
    inputs={
        "prefix": _tensor(
            "The stream entering the layer: this block's layer outputs so far.",
            ("n_tokens", "model_dim"),
            _BF16,
        ),
        "bank": _state(
            "Each token's bank: the embedding, then the sum of each block of layers' outputs.",
            ("n_tokens", "n_bank_rows", "model_dim"),
            _BF16,
            _EXACT,
        ),
        "res_proj_weight": _tensor(
            "self_attention_res_proj's weight: the score projection.",
            ("model_dim",),
            _BF16,
            LecunNormalDistribution(fan_in="model_dim"),
            weight=True,
        ),
        "res_norm_weight": _tensor(
            "self_attention_res_norm's weight.", ("model_dim",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "in_norm_weight": _tensor(
            "input_layernorm's weight.", ("model_dim",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "qkvg_weight": _bf16_linear("fused_qkvg_proj's weight.", "qkvg_rows", "model_dim"),
        "bfa_weight": _bf16_linear(
            "The merged f_a and b projections, zero rows after them.", "bfa_rows", "model_dim"
        ),
        "fb_weight": _bf16_linear("f_b_proj's weight.", "proj", HEAD_DIM),
        "conv_weight": _tensor(
            "Each channel's four causal taps, the oldest input's first.", ("conv_dim", 4), _FP32, weight=True
        ),
        "conv_state": _state(
            "Each slot's last three convolution inputs, oldest first.",
            ("n_slots", 3, "conv_dim"),
            _BF16,
            _CONV_STATE,
        ),
        "cache_indices": _tensor(
            "Each request's distinct state slot, or -1 for a padding request.",
            ("n_requests",),
            _INT32,
            IntRangeDistribution(lo=-1, hi="n_slots - 1", distinct=True),
        ),
        "conv_window": _state(
            "Convolution windows: a live request's line holds, after each of its tokens, the last three "
            "convolution inputs, oldest first.",
            ("n_lines", "n_verify_tokens", 3, "conv_dim"),
            _BF16,
            _CONV_WINDOW,
        ),
        "window_indices": _tensor(
            "Each request's distinct window line.",
            ("n_requests",),
            _INT32,
            IntRangeDistribution(lo=0, hi="n_lines - 1", distinct=True),
        ),
        "a_log": _tensor("Log of each head's gate scale.", ("n_heads",), _FP32, weight=True),
        "dt_bias": _tensor(
            "The gate's bias, one per key channel.", ("n_heads", HEAD_DIM), _FP32, weight=True
        ),
        "ssm_state": _tensor(
            "Each slot's recurrent state at its last committed token, value dimension first.",
            ("n_slots", "n_heads", HEAD_DIM, HEAD_DIM),
            _FP32,
        ),
        "ring_v": _ring("convolved values", ("n_slots", "n_heads", "ring_len", HEAD_DIM), _BF16, _RING),
        "ring_k": _ring(
            "convolved keys before their normalization",
            ("n_slots", "n_heads", "ring_len", HEAD_DIM),
            _BF16,
            _RING,
        ),
        "ring_g": _ring("gates (log decays)", ("n_slots", "n_heads", "ring_len", HEAD_DIM), _FP32, _RING_G),
        "ring_beta": _ring("betas", ("n_slots", "n_heads", "ring_len"), _FP32, _RING_BETA),
        "onorm_weight": _tensor("o_norm's weight.", (HEAD_DIM,), _BF16, _NORM_WEIGHT, weight=True),
        "eps": ScalarSpec(
            description="Added to every mean square: the scored rows', the mix's and the output's.",
            dtype=DType.FLOAT32,
            interval=(9.999999747378752e-06, 1e-5),
            default=1e-5,
        ),
        "scale": ScalarSpec(
            description="Query scale.",
            dtype=DType.FLOAT32,
            interval=(0.0883883461356163, HEAD_DIM**-0.5),
            default=HEAD_DIM**-0.5,
        ),
        "lower_bound": ScalarSpec(
            description="The gate's lower bound (Kimi-K3's checkpoints: gate_lower_bound).",
            dtype=DType.FLOAT32,
            values=(-5.0,),
            default=-5.0,
        ),
    },
    outputs={
        "core": TensorSpec(
            description="Each token's attention output on this rank, zero for a padding request's tokens.",
            shape=("n_tokens", "proj"),
            dtype=DTypeSpec(same_as_tensor="prefix"),
            # a projection's output an ulp off moves the recurrence's inputs by 2**-8 of their size: 45 dB with
            # a fifth of the mixed row's elements an ulp off (the reference perturbed so), 53 dB at the least
            # measured on MI355X
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=Kimik3KdaFrontReference(),
    baseline=Kimik3KdaFrontBaseline(),
)


KIMIK3_MLA_FRONT = OpContract(
    contract_id="kimik3_mla_front@1.0",
    description=(
        "A Kimi-K3 MLA layer's front under decode context parallelism over the TP group, from the stream entering "
        "it to what its verify reads, as sglang's KimiK3 MLA attention runs it in a DSpark verify step (the query "
        "replicated: every rank's call has every head). x: the rows bank[:, :n_blocks] and prefix, each row r "
        "scoring (r . (res_proj_weight * res_norm_weight)) * rsqrt(mean(r**2) + eps), mixed by the softmax of the "
        "scores, the mix normalized by rsqrt(mean(mix**2) + eps) * in_norm_weight, rounded to bf16; with "
        "write_bank, bank[:, n_blocks] = prefix. latent = x qkv_a_weight^T rounded to bf16: q_lora_rank query "
        "columns, kv_lora_rank KV columns, rope_dim rope columns. q_lat and k_nope: the query and KV columns "
        "normalized by their own rsqrt(mean(.**2) + eps) * q_a_norm_weight and kv_a_norm_weight, rounded to bf16. "
        "Rank r's heads: q = q_lat q_b_weight^T rounded to bf16, a head's nope_dim then rope_dim columns; head h's "
        "absorbed query q_nope kc_weight[h]^T rounded to bf16. q_packed[t, j] is head j % (n_heads * tp_size) of "
        "the group, rank q's heads from q * n_heads on, computed by rank q from its own call: its absorbed query "
        "then its rope columns, as float8_e4m3fn (round to nearest even). k_nope8 = k_nope and k_pe8 = the rope "
        "columns of latent as float8_e4m3fn; gate = x g_weight^T rounded to bf16, this rank's heads. "
        "Its launches keep one set of buffers and one epoch a rank: two of them in flight at once on one device stop "
        "at least one at its workgroups' exit, though the one that got out first may already have handed its output on."
    ),
    op_type="kimik3",
    axes={
        "n_tokens": axis("Rows in this call: the step's tokens.", 1, 1024, is_var=True),
        "model_dim": axis("Hidden size.", 256, 8192, multiple_of=256),
        "q_lora_rank": axis("The query latent's width.", 128, 4096, multiple_of=128),
        "kv_lora_rank": axis(
            "The KV latent's width: a head's absorbed query, the KV cache's nope part.",
            128,
            1024,
            multiple_of=128,
        ),
        "rope_dim": axis("A head's rotary part, the query's and the shared key's.", 16, 128, multiple_of=16),
        "nope_dim": axis("A head's query part the absorb reads.", 16, 256, multiple_of=16),
        "n_heads": axis("Query heads on this rank.", 1, 128),
        "kernel_heads": axis(
            "The packed query's heads, as the verify kernel reads them: every head of the group, then the group's "
            "heads again from the first.",
            1,
            1024,
        ),
        "n_bank_rows": axis("Rows the bank holds per token.", 2, 16),
        "gate_rows": axis(
            "g_weight's rows: this rank's heads' gates, a head's value width each.", 16, 16384, multiple_of=16
        ),
        "qkv_a_rows": derived_axis(
            "qkv_a_weight's rows: query, KV, then rope columns.", "q_lora_rank + kv_lora_rank + rope_dim"
        ),
        "q_b_rows": derived_axis(
            "q_b_weight's rows: a head's nope then rope columns.", "n_heads * (nope_dim + rope_dim)"
        ),
        "packed_dim": derived_axis(
            "A packed head: the absorbed query, then the rope.", "kv_lora_rank + rope_dim"
        ),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the TP group, which decode context parallelism spans.",
            1,
            2,
            4,
            8,
            default=1,
            param_name="tp_size",
        ),
        **_variant(
            "write_bank",
            "Whether the prefix also becomes bank row n_blocks: the layer starts a block.",
            "write",
        ),
    },
    constraints=(
        "n_blocks <= n_bank_rows",
        "(not write_bank) or n_blocks < n_bank_rows",
        "kernel_heads >= n_heads * tp_size",
        "gate_rows % n_heads == 0",
    ),
    inputs={
        "prefix": _tensor(
            "The stream entering the layer: this block's layer outputs so far.",
            ("n_tokens", "model_dim"),
            _BF16,
        ),
        "bank": _state(
            "Each token's bank: the embedding, then the sum of each block of layers' outputs.",
            ("n_tokens", "n_bank_rows", "model_dim"),
            _BF16,
            _EXACT,
        ),
        "res_proj_weight": _tensor(
            "self_attention_res_proj's weight: the score projection.",
            ("model_dim",),
            _BF16,
            LecunNormalDistribution(fan_in="model_dim"),
            weight=True,
        ),
        "res_norm_weight": _tensor(
            "self_attention_res_norm's weight.", ("model_dim",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "in_norm_weight": _tensor(
            "input_layernorm's weight.", ("model_dim",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "qkv_a_weight": _bf16_linear("fused_qkv_a_proj_with_mqa's weight.", "qkv_a_rows", "model_dim"),
        "q_a_norm_weight": _tensor(
            "q_a_layernorm's weight.", ("q_lora_rank",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "kv_a_norm_weight": _tensor(
            "kv_a_layernorm's weight.", ("kv_lora_rank",), _BF16, _NORM_WEIGHT, weight=True
        ),
        "q_b_weight": _bf16_linear("q_b_proj's weight on this rank: its heads.", "q_b_rows", "q_lora_rank"),
        "kc_weight": _tensor(
            "w_kc on this rank with its last two dimensions swapped: head h's [kv_lora_rank, nope_dim].",
            ("n_heads", "kv_lora_rank", "nope_dim"),
            _BF16,
            LecunNormalDistribution(fan_in="nope_dim"),
            weight=True,
        ),
        "g_weight": _bf16_linear("g_proj's weight on this rank: its heads' gates.", "gate_rows", "model_dim"),
        "eps": ScalarSpec(
            description="Added to every mean square: the scored rows', the mix's, the q_a and kv_a norms'.",
            dtype=DType.FLOAT32,
            interval=(9.999999747378752e-06, 1e-5),
            default=1e-5,
        ),
    },
    outputs={
        # a value an ulp of bf16 off before the cast lands on the other float8 neighbour next to a midpoint; the
        # query's chain is three bf16 hand-offs long
        "q_packed": TensorSpec(
            description="Every head's packed query, as float8_e4m3fn.",
            shape=("n_tokens", "kernel_heads", "packed_dim"),
            dtype=_FP8,
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        ),
        "k_nope8": TensorSpec(
            description="The normed KV latent, as float8_e4m3fn: the KV write's nope part.",
            shape=("n_tokens", "kv_lora_rank"),
            dtype=_FP8,
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        ),
        "k_pe8": TensorSpec(
            description="The latent's rope columns, as float8_e4m3fn: the KV write's rope part.",
            shape=("n_tokens", "rope_dim"),
            dtype=_FP8,
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        ),
        "gate": TensorSpec(
            description="The output gate's projection, this rank's heads.",
            shape=("n_tokens", "gate_rows"),
            dtype=DTypeSpec(same_as_tensor="prefix"),
            error_bounds=SqnrBound(min_sqnr_db=50.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    # Bounded, not bitwise: the projections' sums are in the kernels' order.
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    ranks="tp_size",
    reference=Kimik3MlaFrontReference(),
    baseline=Kimik3MlaFrontBaseline(),
)

CONTRACTS = (KIMIK3_POST_ATTN, KIMIK3_KDA_FRONT, KIMIK3_MLA_FRONT)
