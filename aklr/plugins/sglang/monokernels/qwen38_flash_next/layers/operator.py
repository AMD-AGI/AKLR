# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3.8-Flash-Next's decoder layers on one GPU in a step of a few tokens a request, an operator each: the
GDN layers in a verify step, the sparse attention (QSA) layers that select what they attend, and the draft
model's sparse attention layer on a selection it is given. The kinds share the hyper-connections, the output
projection and the MoE, the two of QSA the projections and the KV cache as well, so they share one table of
tensors (TENSORS), one reference, one baseline and one initializer.
"""

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Tensor
from aklr.plugins.sglang.monokernels.qwen38_flash_next.layers.baseline import (
    Qwen38GdnLayerBaseline,
    Qwen38QsaIndexLayerBaseline,
    Qwen38QsaLayerBaseline,
)
from aklr.plugins.sglang.monokernels.qwen38_flash_next.layers.initializer import (
    Qwen38GdnLayerInitializer,
    Qwen38QsaLayerInitializer,
)
from aklr.plugins.sglang.monokernels.qwen38_flash_next.layers.reference import (
    BLOCK_TOKENS,
    STREAMS,
    TOP_BLOCKS,
    VERIFY_ROWS,
    Qwen38GdnLayerReference,
    Qwen38QsaIndexLayerReference,
    Qwen38QsaLayerReference,
)

BF16 = (torch.bfloat16,)
FP8 = (torch.float8_e4m3fn,)
F32 = (torch.float32,)
U8 = (torch.uint8,)
INT32 = (torch.int32,)
INT64 = (torch.int64,)

rows = Axis(
    name="rows",
    description=(
        "tokens of the step, a row each, a request's next to one another: 4 a request where a QSA layer"
        " selects, 1 where it is given its selection"
    ),
)
one = Axis(name="one", description="1, as sglang shapes the tensor")
hidden = Axis(name="hidden", description="hidden size: 2560")
stream_dim = Axis(name="stream_dim", description="the 4 residual streams of a token side by side: 10240")
streams = Axis(name="streams", description="residual streams (hc_count): 4")
low_rank = Axis(name="low_rank", description="width between a mixer's two projections (hc_lowrank): 320")
o_cols = Axis(name="o_cols", description="what the output projection takes, the heads together: 6144")
experts = Axis(name="experts", description="routed experts: 512")
expert_slots = Axis(name="expert_slots", description="the routed experts, then the shared one: 513")
w13_rows = Axis(
    name="w13_rows",
    description="an expert's gate rows, then its up rows: 2 * 640, or 2 * 768 where sglang pads them",
)
w13_bytes = Axis(name="w13_bytes", description="bytes of a row's 2560 MXFP4 values, two a byte: 1280")
w13_groups = Axis(name="w13_groups", description="32-groups of a row's values: 80")
w2_bytes = Axis(name="w2_bytes", description="bytes of an expert's 640 or 768 MXFP4 values: 320 or 384")
w2_groups = Axis(name="w2_groups", description="32-groups of these, rounded up to 8: 24")

# a GDN layer's
requests = Axis(name="requests", description="requests of the step, padding among them")
tokens = Axis(name="tokens", description="tokens a request: rows / requests")
qkvz_rows = Axis(name="qkvz_rows", description="outputs of in_proj_qkvz: channels, then o_cols")
gates = Axis(name="gates", description="outputs of in_proj_ba: b of each value head, then a")
channels = Axis(name="channels", description="channels convolved: the queries, the keys, the values: 10240")
taps = Axis(name="taps", description="the convolution's width: 4")
history = Axis(name="history", description="tokens a convolution state holds: taps - 1")
v_heads = Axis(name="v_heads", description="value heads: 48, three to a query and key head")
value_dim = Axis(name="value_dim", description="width of a value head: 128")
key_dim = Axis(name="key_dim", description="width of a query or key head: 128")
slots = Axis(name="slots", description="slots of the state pools")
lines = Axis(name="lines", description="lines of the verify steps' scratch: one a request, and a spare")
window = Axis(name="window", description="history - 1 tokens, then those of a request in the step")

# a QSA layer's
qkv_rows = Axis(
    name="qkv_rows", description="outputs of qkv_proj: 24 heads of query and gate, 2 of key, 2 of value"
)
index_qk_rows = Axis(name="index_qk_rows", description="outputs of index_qk_proj: 4 query heads, then a key")
head_dim = Axis(name="head_dim", description="width of an attention head: 256")
index_dim = Axis(name="index_dim", description="width of an index head: 128")
kv_heads = Axis(name="kv_heads", description="KV heads: 2, of 12 query heads each")
position_axes = Axis(name="position_axes", description="a token's temporal, height and width position: 3")
places = Axis(name="places", description="positions of the rotary table")
rotary = Axis(name="rotary", description="rotated values of a head: 32 cosines, then 32 sines")
kv_slots = Axis(name="kv_slots", description="tokens of the KV cache's pool")
ring_slots = Axis(name="ring_slots", description="places for index keys that wait for their block")
block_tokens = Axis(name="block_tokens", description="tokens a block of the index: 4")
index_pages = Axis(name="index_pages", description="pages of the index's pool")
page_blocks = Axis(name="page_blocks", description="blocks a page: a KV page's tokens / 4")
context_pages = Axis(name="context_pages", description="pages of the longest context the server takes")
table_requests = Axis(name="table_requests", description="requests of the server's table of slots")
context = Axis(name="context", description="tokens a request of that table")
top_blocks = Axis(name="top_blocks", description="blocks a row selects: 512")
selected = Axis(name="selected", description="places of a row's selection")


def _shuffled(outputs: Axis, inputs: Axis, module: str) -> Tensor:
    return Tensor(
        shape=(outputs, inputs),
        dtypes=FP8,
        description=f"{module}.weight.t(), in the 16 x 16 tiles of aiter's shuffle_weight",
    )


def _scale(outputs: Axis, module: str) -> Tensor:
    return Tensor(
        shape=(outputs, one),
        dtypes=F32,
        description=f"{module}.weight_scale: a value over its code",
    )


def _weight(module: str, *shape: Axis) -> Tensor:
    return Tensor(shape=shape, dtypes=BF16, description=f"{module}.weight, row by row")


def _state(what: str, *shape: Axis, dtypes: tuple[torch.dtype, ...] = BF16) -> Tensor:
    return Tensor(shape=shape, dtypes=dtypes, description=what, mutable=True)


# every tensor the three take, sglang's own as it holds them, by the name each takes it by
TENSORS = {
    "hidden_states": Tensor(
        shape=(rows, stream_dim),
        dtypes=BF16,
        description="the streams entering the layer, with the PLE's embedding where the layer has one",
    ),
    "attn_norm_weight": _weight("attn_hyper_connection.hc_norm", stream_dim),
    "attn_down_weight": _weight("attn_hyper_connection.input_mix_weight_down", low_rank, stream_dim),
    "attn_up_weight": _weight("attn_hyper_connection.input_mix_weight_up", stream_dim, low_rank),
    "attn_inject_weight": _weight("attn_hyper_connection.block_inject_weight", streams, stream_dim),
    "qkvz_weight": _shuffled(qkvz_rows, hidden, "linear_attn.in_proj_qkvz"),
    "qkvz_scale": _scale(qkvz_rows, "linear_attn.in_proj_qkvz"),
    "ba_weight": Tensor(
        shape=(gates, hidden),
        dtypes=FP8,
        description="linear_attn.in_proj_ba.weight.t(), row by row: not shuffled",
    ),
    "ba_scale": _scale(gates, "linear_attn.in_proj_ba"),
    "conv_weight": Tensor(shape=(channels, taps), dtypes=BF16, description="linear_attn.attn.conv_weights"),
    "a_log": Tensor(shape=(v_heads,), dtypes=F32, description="linear_attn.A_log"),
    "dt_bias": Tensor(shape=(v_heads,), dtypes=BF16, description="linear_attn.dt_bias"),
    "head_norm_weight": _weight("linear_attn.norm", value_dim),
    "conv_state": _state(
        "each slot's convolution state, the projected queries, keys and values of the last tokens before the"
        " step, oldest first. sglang's own code leaves the state after the step's last token in the slots of"
        " its requests, which its commit then writes anew; a kernel may leave them as they are",
        slots,
        channels,
        history,
    ),
    "ssm_state": Tensor(
        shape=(slots, v_heads, value_dim, key_dim),
        dtypes=F32 + BF16,
        description="each slot's recurrent state before the step",
    ),
    "conv_window": _state(
        "the buffer under intermediate_conv_window's overlapping windows, one a token: a request's line"
        " becomes its last history - 1 tokens before the step, then the step's, projected",
        lines,
        channels,
        window,
    ),
    "ssm_window": _state(
        "intermediate_ssm: a request's line becomes the recurrent state after each of its tokens, in the"
        " dtype of ssm_state",
        lines,
        tokens,
        v_heads,
        value_dim,
        key_dim,
        dtypes=F32 + BF16,
    ),
    "cache_indices": Tensor(
        shape=(requests,),
        dtypes=INT32,
        description=(
            "each request's slot of the state pools; -1 for padding, whose rows of layer_out and line of the"
            " two windows are not defined and which writes nothing else"
        ),
    ),
    "window_indices": Tensor(
        shape=(requests,), dtypes=INT32, description="each request's line of the two windows"
    ),
    "qkv_weight": _shuffled(qkv_rows, hidden, "qkv_proj"),
    "qkv_scale": _scale(qkv_rows, "qkv_proj"),
    "index_qk_weight": _shuffled(index_qk_rows, hidden, "indexer.index_qk_proj"),
    "index_qk_scale": _scale(index_qk_rows, "indexer.index_qk_proj"),
    "q_norm_weight": _weight("q_norm", head_dim),
    "k_norm_weight": _weight("k_norm", head_dim),
    "index_q_norm_weight": _weight("indexer.q_layernorm", index_dim),
    "index_k_norm_weight": _weight("indexer.k_layernorm", index_dim),
    "positions": Tensor(
        shape=(position_axes, rows),
        dtypes=INT64,
        description=(
            "the rows' rotary positions, of any stride between the axes: the draft model's are one axis,"
            " expanded, so its stride is 0"
        ),
    ),
    "cos_sin_cache": Tensor(shape=(places, rotary), dtypes=F32, description="rotary_emb.cos_sin_cache"),
    "out_cache_loc": Tensor(
        shape=(rows,),
        dtypes=INT64,
        description="each row's slot of the KV cache; 0 for a row a graph is padded with, whose rows of the"
        " outputs are not defined",
    ),
    "key_cache": _state(
        "the layer's keys, fp8 without a scale; a row's is written at its slot",
        kv_slots,
        kv_heads,
        head_dim,
        dtypes=BF16 + FP8,
    ),
    "value_cache": _state("the layer's values, as the keys", kv_slots, kv_heads, head_dim, dtypes=BF16 + FP8),
    "req_to_token": Tensor(
        shape=(table_requests, context), dtypes=INT32, description="the KV slot of each token of a request"
    ),
    "row_requests": Tensor(
        shape=(rows,), dtypes=INT32, description="each row's request: its line of req_to_token"
    ),
    "sequence_lengths": Tensor(
        shape=(rows,),
        dtypes=INT32,
        description="tokens of each row's context, its own the last; 1 for a row a graph is padded with",
    ),
    "index_ring_slots": Tensor(
        shape=(rows,), dtypes=INT64, description="pending_ring_slots: where each row's own index key waits"
    ),
    "index_ring": _state(
        "key_state_buffer: index keys as projected, until their block is whole",
        ring_slots,
        one,
        index_dim,
    ),
    "index_ring_positions": _state(
        "qsa_rope_position_buffer: their rotary positions", ring_slots, position_axes, dtypes=INT64
    ),
    "index_group_slots": Tensor(
        shape=(rows, block_tokens),
        dtypes=INT32,
        description="graph_ring_group_locs: where the keys wait of the block a row completes, in order",
    ),
    "index_write_slots": Tensor(
        shape=(rows,),
        dtypes=INT32,
        description="graph_write_locs: the block a row completes, of all the pool's in order; 0 for none",
    ),
    "index_keys": _state(
        "the layer's index, a key a block, normalized and rotated, as sglang's scoring takes its pool"
        " (get_decode_mqa_inputs)",
        index_pages,
        page_blocks,
        one,
        index_dim,
    ),
    "page_table": Tensor(
        shape=(rows, context_pages),
        dtypes=INT32,
        description="the pages of each row's context in order; past its blocks, any pages",
    ),
    "block_counts": Tensor(
        shape=(rows,),
        dtypes=INT32,
        description="whole blocks of each row's context, its own token included",
    ),
    "token_indices": Tensor(
        shape=(rows, selected),
        dtypes=INT32,
        description=(
            "the tokens of its context each row attends: every entry t with 0 <= t < sequence_lengths[row],"
            " wherever it stands and as often; the others, -1 among them, are none. Of any stride between"
            " the rows. sglang keeps what the draft extend step before selected in the first 2051 places of a"
            " wider table"
        ),
    ),
    "o_weight": _shuffled(hidden, o_cols, "linear_attn.out_proj or o_proj"),
    "o_scale": _scale(hidden, "linear_attn.out_proj or o_proj"),
    "mlp_norm_weight": _weight("mlp_hyper_connection.hc_norm", stream_dim),
    "mlp_down_weight": _weight("mlp_hyper_connection.input_mix_weight_down", low_rank, stream_dim),
    "mlp_up_weight": _weight("mlp_hyper_connection.input_mix_weight_up", stream_dim, low_rank),
    "mlp_inject_weight": _weight("mlp_hyper_connection.block_inject_weight", streams, stream_dim),
    "gate_weight": _weight("mlp.gate", experts, hidden),
    "shared_expert_gate_weight": _weight("mlp.shared_expert_gate", one, hidden),
    "w13_weight": Tensor(
        shape=(expert_slots, w13_rows, w13_bytes),
        dtypes=U8,
        description="mlp.experts.w13_weight, shuffled in tiles of 16 rows x 16 bytes and marked so",
    ),
    "w13_scale": Tensor(
        shape=(expert_slots, w13_rows, w13_groups),
        dtypes=U8,
        description="mlp.experts.w13_weight_scale: e8m0, one for 32 values of a row, shuffled",
    ),
    "w2_weight": Tensor(
        shape=(expert_slots, hidden, w2_bytes),
        dtypes=U8,
        description="mlp.experts.w2_weight, shuffled in tiles of 16 rows x 16 bytes and marked so",
    ),
    "w2_scale": Tensor(
        shape=(expert_slots, hidden, w2_groups),
        dtypes=U8,
        description="mlp.experts.w2_weight_scale: e8m0, one for 32 values of a row, shuffled",
    ),
}
LAYER_OUT = Tensor(
    shape=(rows, stream_dim), dtypes=BF16, description="the streams leaving the layer", mutable=True
)
BLOCKS = Tensor(
    shape=(rows, top_blocks),
    dtypes=INT32,
    description="the blocks each row attends, in any order, then -1",
    mutable=True,
)

# in the order the layer uses them
MIX_IN = (
    "hidden_states",
    "attn_norm_weight",
    "attn_down_weight",
    "attn_up_weight",
    "attn_inject_weight",
)
GDN = (
    "qkvz_weight",
    "qkvz_scale",
    "ba_weight",
    "ba_scale",
    "conv_weight",
    "a_log",
    "dt_bias",
    "head_norm_weight",
    "conv_state",
    "ssm_state",
    "conv_window",
    "ssm_window",
    "cache_indices",
    "window_indices",
)
QSA_PROJECTIONS = ("qkv_weight", "qkv_scale", "q_norm_weight", "k_norm_weight", "positions", "cos_sin_cache")
QSA_KV = (
    "out_cache_loc",
    "key_cache",
    "value_cache",
    "req_to_token",
    "row_requests",
    "sequence_lengths",
)
QSA_INDEX = (
    "index_qk_weight",
    "index_qk_scale",
    "index_q_norm_weight",
    "index_k_norm_weight",
    "index_ring_slots",
    "index_ring",
    "index_ring_positions",
    "index_group_slots",
    "index_write_slots",
    "index_keys",
    "page_table",
    "block_counts",
)
MOE = (
    "o_weight",
    "o_scale",
    "mlp_norm_weight",
    "mlp_down_weight",
    "mlp_up_weight",
    "mlp_inject_weight",
    "gate_weight",
    "shared_expert_gate_weight",
    "w13_weight",
    "w13_scale",
    "w2_weight",
    "w2_scale",
)

# what the kinds' descriptions share
LAYER = (
    " on one GPU, from the streams entering it to those leaving it, as sglang computes it on gfx950 with"
    " Quark's fp8 linears and MXFP4 experts. A block, the attention and then the MoE, takes a mix of the 4"
    " residual streams and is written back into each: normed = a stream * rsqrt(mean(its squares) + eps) *"
    " (1 + norm); the block's input is the mean over the streams of sigmoid(silu(normed @ down.T / 4) @"
    " up.T) * normed in bf16; its output, times 2 * sigmoid(normed @ inject.T / 4), a number a stream, is"
    " added to the streams in bf16. An fp8 linear takes a row x as its fp8 codes at a scale, s = max(|x|,"
    " 1e-10) / 448, and gives codes(x / s) @ codes(weight).T * s * scale in bf16. Every eps is 1e-6. "
)
EXPERTS = (
    " The MoE: a row's 10 routed experts of the largest logits x @ gate_weight.T in bf16, weighed by the"
    " softmax of these 10, and the shared expert, the last slot, weighed by sigmoid(x @"
    " shared_expert_gate_weight.T); an expert is down(silu(gate(x)) * up(x)) of its MXFP4 weights, each"
    " linear's input quantized to MXFP4 per 32 values as aiter's fused MoE does. Where the experts are"
    " stored 768 wide the last 128 of their gate rows, up rows and down columns are padding, 0"
)
ATTENTION = (
    "The attention: qkv_proj of the mixed input gives a row's 24 heads of query and of gate (query | gate a"
    " head) and its 2 keys and 2 values; query and key are RMS-normalized (weight + 1) and rotated on their"
    " first 64 values by the row's positions (NeoX, interleaved mRoPE of sections 11, 11, 10); key and value"
    " are written at the row's slot, then the row attends, softmax(query . key / 16), 12 query heads to a KV"
    " head, {attended}, the token at slot req_to_token[row_requests[row], token]; the output, in bf16, times"
    " sigmoid(gate), in bf16, goes through o_proj."
)

# read by address and stride, a row after another, whatever stands between: the target's positions are the
# first rows of a longer buffer, the draft's one axis expanded, its selection the first places of a wider one
STRIDED = ("positions", "token_indices")
# the axes sglang sizes by its server and not by the call's kind
SERVER_AXES = (
    "slots",
    "lines",
    "places",
    "kv_slots",
    "ring_slots",
    "index_pages",
    "context_pages",
    "table_requests",
    "context",
)


def _packed(name: str, value: torch.Tensor) -> bool:
    """Whether a tensor is contiguous as far as it is read by its address: of STRIDED each row, else whole."""
    return (value[:1] if name in STRIDED else value).is_contiguous()


def _one_layer(sizes: dict[str, int], call: dict[str, Any]) -> bool:
    """Whether the sizes are of one layer, its tensors contiguous where they are read by address and its
    experts' weights marked shuffled, as the reference reads them.
    """
    width = sizes["w13_rows"] // 2  # of an expert, its padding included
    return (
        sizes["one"] == 1
        and sizes["streams"] == STREAMS
        and sizes["stream_dim"] == STREAMS * sizes["hidden"]
        and sizes["expert_slots"] == sizes["experts"] + 1
        and sizes["hidden"] == 2 * sizes["w13_bytes"] == 32 * sizes["w13_groups"]
        and width in (640, 768)
        and width == 2 * sizes["w2_bytes"]
        and sizes["w2_groups"] == 24
        and all(getattr(call[name], "is_shuffled", False) is True for name in ("w13_weight", "w2_weight"))
        and all(_packed(name, value) for name, value in call.items())
    )


def _one_attention(sizes: dict[str, int], call: dict[str, Any]) -> bool:
    """Whether the projections give whole heads, and the KV is of one dtype."""
    heads, head = sizes["o_cols"] // sizes["head_dim"], sizes["head_dim"]
    return (
        sizes["position_axes"] == 3
        and sizes["o_cols"] == heads * head
        and heads % sizes["kv_heads"] == 0
        and sizes["qkv_rows"] == 2 * (heads + sizes["kv_heads"]) * head
        and call["key_cache"].dtype == call["value_cache"].dtype
    )


class _LayerOperator(Operator):
    """What the three kinds share: what of a call their kernels are picked by."""

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """As Operator's, but a tensor goes by what a kernel, which reads it by address, goes by. Not by the
        axes the server sizes (SERVER_AXES), as sglang makes its pools after a spec has picked its kernels;
        nor by every mark on it, as torch.compile, which sglang's mixer runs in, marks weights it saw.
        """
        keys: dict[str, Any] = {}
        for name, value in call.items():
            if isinstance(value, torch.Tensor):
                sizes = zip(TENSORS[name].shape, value.shape, strict=False)
                keys[name] = (
                    value.dtype,
                    value.dim(),
                    tuple(size for axis, size in sizes if axis.name not in SERVER_AXES),
                    _packed(name, value),
                    getattr(value, "is_shuffled", False),
                )
        return super().fingerprint(call | keys)


class Qwen38GdnLayer(_LayerOperator):
    """A GDN layer of Qwen3.8-Flash-Next in a verify step, the states after each token kept as snapshots."""

    name = "sglang.qwen38_gdn_layer@1"
    requires = {"sglang": ">=1.0.0,<=1.0.1"}
    definition = Definition(
        description=(
            "A GDN layer of Qwen3.8-Flash-Next (sglang's Qwen4ExpLinearDecoderLayer) in a verify step of"
            " speculative decoding," + LAYER + "The attention, Qwen3_5GatedDeltaNet with intermediate_ssm and"
            " no ReplaySSM: in_proj_qkvz of the mixed input gives the queries, keys, values and the output's"
            " gate z, in_proj_ba the gates b and a. The queries, keys and values are convolved over a"
            " request's tokens channel by channel with conv_weight, the oldest first, then silu'd to bf16."
            " With q and k over their l2 norms (eps under the root), beta = sigmoid(b), g = -exp(a_log)"
            " softplus(a + dt_bias), a value head's [value, key] state S becomes exp(g) S + d k^T at each"
            " token, d = beta (v - exp(g) S k), in fp32 from the slot's state on; its output is S q /"
            " sqrt(key_dim) of the new S, in bf16. An output head is divided by its root mean square, times"
            " head_norm_weight and sigmoid(z), in bf16; out_proj takes the heads together. The state after"
            " each token is written to the request's line of ssm_window, in its dtype, and the tokens the"
            " convolution saw to that of conv_window; sglang's commit takes the accepted token's of both."
            + EXPERTS
        ),
        inputs={name: TENSORS[name] for name in (*MIX_IN, *GDN, *MOE)},
        outputs={"layer_out": LAYER_OUT},
    )
    reference = Qwen38GdnLayerReference
    baseline = Qwen38GdnLayerBaseline
    initializer = Qwen38GdnLayerInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the sizes are of one layer and of the requests' tokens."""
        if not super().supports(call):
            return False
        n = cls.axis_sizes(call)
        k_heads = (n["channels"] - n["o_cols"]) // (2 * n["key_dim"])
        return (
            _one_layer(n, call)
            and n["rows"] == n["requests"] * n["tokens"]
            and n["o_cols"] == n["v_heads"] * n["value_dim"]
            and n["channels"] == 2 * k_heads * n["key_dim"] + n["o_cols"]
            and n["v_heads"] == 3 * k_heads
            and n["qkvz_rows"] == n["channels"] + n["o_cols"]
            and n["gates"] == 2 * n["v_heads"]
            and n["taps"] == n["history"] + 1
            and n["window"] == n["history"] - 1 + n["tokens"]
            and call["ssm_state"].dtype == call["ssm_window"].dtype
        )


class Qwen38QsaIndexLayer(_LayerOperator):
    """A sparse attention layer of Qwen3.8-Flash-Next that selects the blocks it attends."""

    name = "sglang.qwen38_qsa_index_layer@1"
    requires = {"sglang": ">=1.0.0,<=1.0.1"}
    definition = Definition(
        description=(
            "A sparse attention layer of Qwen3.8-Flash-Next (sglang's Qwen4ExpAttentionDecoderLayer) in a"
            " verify step of speculative decoding, or the draft model's in a draft extend step, both of 4"
            " tokens a request, next to one another,"
            + LAYER
            + ATTENTION.format(
                attended="the 4 tokens of each of its blocks and those of its context's last, incomplete one"
            )
            + " Its blocks: index_qk_proj of the mixed input gives 4 index queries, normalized and rotated as"
            " the attention's, and an index key, which every row writes as it is to index_ring with its"
            " positions; then the key of the block a row completes, the mean of its 4 tokens' at"
            " index_group_slots, in bf16, normalized and rotated by the first one's positions, is written to"
            " index_keys. A row's candidates are the first block_counts[row] blocks of its context, block"
            " b's key index_keys[page_table[row, b // page_blocks], b % page_blocks]; a block scores the sum"
            " over the index queries of relu(query . key); the row takes the 512 highest, or all where it has"
            " no more." + EXPERTS
        ),
        inputs={name: TENSORS[name] for name in (*MIX_IN, *QSA_PROJECTIONS, *QSA_KV, *QSA_INDEX, *MOE)},
        outputs={"layer_out": LAYER_OUT, "blocks": BLOCKS},
    )
    reference = Qwen38QsaIndexLayerReference
    baseline = Qwen38QsaIndexLayerBaseline
    initializer = Qwen38QsaLayerInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the sizes are of one layer."""
        if not super().supports(call):
            return False
        n = cls.axis_sizes(call)
        return (
            _one_layer(n, call)
            and _one_attention(n, call)
            and n["rows"] % VERIFY_ROWS == 0
            and n["block_tokens"] == BLOCK_TOKENS
            and n["index_qk_rows"] % n["index_dim"] == 0
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        streams_in = call["hidden_states"]
        return {
            "layer_out": torch.empty(streams_in.shape, dtype=streams_in.dtype, device="meta"),
            "blocks": torch.empty((len(streams_in), TOP_BLOCKS), dtype=torch.int32, device="meta"),
        }


class Qwen38QsaLayer(_LayerOperator):
    """The sparse attention layer of Qwen3.8-Flash-Next's draft model on a selection it is given."""

    name = "sglang.qwen38_qsa_layer@1"
    requires = {"sglang": ">=1.0.0,<=1.0.1"}
    definition = Definition(
        description=(
            "A sparse attention layer of Qwen3.8-Flash-Next (sglang's Qwen4ExpAttentionDecoderLayer) in a"
            " draft decode step, of a token a request, which attends what the draft extend step before it"
            " selected and has no part in the index,"
            + LAYER
            + ATTENTION.format(attended="the tokens token_indices gives it")
            + EXPERTS
        ),
        inputs={name: TENSORS[name] for name in (*MIX_IN, *QSA_PROJECTIONS, *QSA_KV, "token_indices", *MOE)},
        outputs={"layer_out": LAYER_OUT},
    )
    reference = Qwen38QsaLayerReference
    baseline = Qwen38QsaLayerBaseline
    initializer = Qwen38QsaLayerInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the sizes are of one layer."""
        if not super().supports(call):
            return False
        n = cls.axis_sizes(call)
        return _one_layer(n, call) and _one_attention(n, call)
