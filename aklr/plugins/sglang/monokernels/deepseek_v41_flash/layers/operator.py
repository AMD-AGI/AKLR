# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's decoder layers in a step of at most 16 rows, an operator each. The kinds differ in
the compressed KV they attend beside their window: none, what a layer before selected, or what they select
themselves, two of them after writing the compressed KV and its index. They share the hyper-connections, the
attention and the MoE, so they share one table of tensors (TENSORS).

What a layer is given and leaves is the four residual streams with the MoE's output of the layer before not
added yet, as sglang's HcPending has it, but for that output: it is each rank's part, which the next layer's
kernel sums over the ranks before it adds it.
"""

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.layers.baseline import DeepseekV41LayerBaseline
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.layers.initializer import DeepseekV41LayerInitializer
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.layers.reference import (
    CANDIDATE_BLOCKS,
    DeepseekV41CandidateSourceLayerReference,
    DeepseekV41IndexLayerReference,
    DeepseekV41PairSourceLayerReference,
    DeepseekV41SparseLayerReference,
    DeepseekV41WindowLayerReference,
)

FP8 = (torch.float8_e4m3fn,)
FP4 = (torch.float4_e2m1fn_x2, torch.uint8)
BF16 = (torch.bfloat16,)
FP32 = (torch.float32,)
U8 = (torch.uint8,)
INT32 = (torch.int32,)
INT64 = (torch.int64,)

rows = Axis(name="rows", description="tokens of the step, a row each, a request's next to one another")
captured_rows = Axis(name="captured_rows", description="rows, or 0")
streams = Axis(name="streams", description="residual streams of a token (hc_mult): 4")
hidden = Axis(name="hidden", description="values of a stream: 5120")
stream_cols = Axis(name="stream_cols", description="the streams side by side: 20480")
mixes = Axis(name="mixes", description="a hyper-connection's weights: pre 4, post 4, comb 16")
mix_parts = Axis(name="mix_parts", description="pre, post and comb: 3")
hidden_blocks = Axis(name="hidden_blocks", description="32-blocks of hidden")
n_positions = Axis(name="n_positions", description="positions of the rotary table")
rope_pairs = Axis(name="rope_pairs", description="pairs of values a position turns: 32")
parts = Axis(name="parts", description="a cosine and a sine: 2")
q_lora = Axis(name="q_lora", description="the query's low rank: 1280")
q_lora_blocks = Axis(name="q_lora_blocks", description="32-blocks of q_lora")
head_dim = Axis(name="head_dim", description="values of a head, and of a KV entry: 512")
head_dim_blocks = Axis(name="head_dim_blocks", description="32-blocks of head_dim")
all_heads = Axis(name="all_heads", description="attention heads of all ranks: 64")
q_rows = Axis(name="q_rows", description="wq_b's outputs: this rank's 16 heads' 512 each")
q_blocks = Axis(name="q_blocks", description="32-blocks of q_rows")
o_group_cols = Axis(name="o_group_cols", description="what a group of wo_a takes, 8 heads' outputs: 4096")
o_rows = Axis(name="o_rows", description="wo_a's outputs on this rank: 1024 of each of its 2 groups")
o_blocks = Axis(name="o_blocks", description="32-blocks of o_rows")
window_pages = Axis(name="window_pages", description="pages of the window's KV cache")
window_page_bytes = Axis(name="window_page_bytes", description="bytes of a page: its entries, then padding")
window_width = Axis(
    name="window_width", description="window slots listed a row: 128, or 192 for the draft model's block"
)
kv_pages = Axis(name="kv_pages", description="pages of the compressed KV cache")
kv_page_bytes = Axis(name="kv_page_bytes", description="bytes of a page: its entries, then padding")
topk = Axis(name="topk", description="compressed entries a row attends at most: 512")
index_q_rows = Axis(name="index_q_rows", description="the indexer's wq_b's outputs: 32 heads of 128")
index_q_blocks = Axis(name="index_q_blocks", description="32-blocks of index_q_rows")
index_heads = Axis(name="index_heads", description="the indexer's heads: 32")
index_dim = Axis(name="index_dim", description="values of an index key: 128")
index_pages = Axis(name="index_pages", description="pages of the index")
one = Axis(name="one", description="1, as sglang shapes the tensor")
key_groups = Axis(name="key_groups", description="32-groups of an index key: 4")
page_keys = Axis(name="page_keys", description="keys of a page: 64")
group_bytes = Axis(name="group_bytes", description="bytes of a group's fp4 values, two a byte: 16")
context_pages = Axis(name="context_pages", description="pages of the longest context the server takes")
blocks = Axis(name="blocks", description="candidate blocks a row: 2048")
compress_rows = Axis(
    name="compress_rows", description="the compressor's outputs: 512, or 1024 with the score"
)
ring_rows = Axis(name="ring_rows", description="places where tokens wait for their pair: ring_size a request")
pair_cols = Axis(name="pair_cols", description="a token's 512 values, then its 512 scores")
routed = Axis(name="routed", description="routed experts: 384, 128 in the draft model")
experts = Axis(name="experts", description="expert slots: the routed ones, then the shared one")
gate_up_rows = Axis(name="gate_up_rows", description="an expert's gate rows on this rank, then its up rows")
hidden_bytes = Axis(name="hidden_bytes", description="bytes of hidden fp4 values, two a byte: 2560")
w13_rows = Axis(name="w13_rows", description="every expert's gate_up_rows")
inter_bytes = Axis(name="inter_bytes", description="bytes of an expert's intermediate values on this rank")
w2_rows = Axis(name="w2_rows", description="every expert's hidden rows")
inter_blocks = Axis(
    name="inter_blocks", description="32-blocks of an expert's intermediate values: 20, then 4 of padding"
)


def _every(what: str) -> str:
    return f"{what}; the same on every rank"


def _own(what: str) -> str:
    return f"{what}; this rank's shard"


def _norm(axis: Axis, of: str) -> Tensor:
    return Tensor(shape=(axis,), dtypes=BF16, description=_every(f"{of}'s weight"))


def _linear(outputs: Axis, inputs: Axis, of: str, *, own: bool = False) -> Tensor:
    description = f"{of}'s fp8 weight, row by row or, with shuffled, in the 16 x 16 tiles of aiter's shuffle"
    return Tensor(
        shape=(outputs, inputs), dtypes=FP8, description=_own(description) if own else _every(description)
    )


def _codes(outputs: Axis, inputs: Axis, *, own: bool = False) -> Tensor:
    description = "its scale code per 32 x 32 block: a scale is 2 ** (code - 127)"
    return Tensor(
        shape=(outputs, inputs), dtypes=U8, description=_own(description) if own else _every(description)
    )


def _expert_codes(outputs: Axis, inputs: Axis) -> Tensor:
    return Tensor(
        shape=(outputs, inputs),
        dtypes=U8,
        description=_own(
            "its scale code per 32 values of a row, as the fp8 weights', in the order of aiter's"
            " shuffle_scale (is_guinterleave=True)"
        ),
    )


def _mixer(name: str, of: str) -> dict[str, Tensor]:
    return {
        f"{name}_mix_weight": Tensor(
            shape=(mixes, stream_cols),
            dtypes=FP32,
            description=_every(f"what the {of}'s hyper-connection makes its weights of the streams with"),
        ),
        f"{name}_mix_scale": Tensor(
            shape=(mix_parts,), dtypes=FP32, description=_every("the scale of its pre, post and comb")
        ),
        f"{name}_mix_bias": Tensor(shape=(mixes,), dtypes=FP32, description=_every("the bias of each")),
    }


# every tensor and scalar the kinds take, the tensors sglang's own, as it holds them
TENSORS: dict[str, Tensor | Scalar] = {
    # what the layer before left
    "mlp_out": Tensor(
        shape=(rows, hidden),
        dtypes=BF16,
        description=(
            "this rank's part of the output of the layer before's MoE: the ranks' sum y is still to be added,"
            " streams'[i] = post[i] * y + sum_j comb[j][i] * streams[j]"
        ),
    ),
    "residual": Tensor(
        shape=(rows, streams, hidden),
        dtypes=BF16,
        description=_every("the streams before that sum is added"),
    ),
    "post": Tensor(shape=(rows, streams), dtypes=FP32, description=_every("the sum's weight in each stream")),
    "comb": Tensor(
        shape=(rows, streams, streams),
        dtypes=FP32,
        description=_every("comb[j][i], stream j's weight in stream i"),
    ),
    "pre": Tensor(
        shape=(rows, streams),
        dtypes=FP32,
        description=_every("each stream's weight in this layer's input, which the layer before made"),
    ),
    "captured": Tensor(
        shape=(captured_rows, hidden),
        dtypes=BF16,
        description=(
            "receives the mean of the streams entering the layer, which DSpark reads of some layers; of no"
            " rows where it is not read. Its rows may lie apart, as sglang keeps those layers' side by side"
        ),
        mutable=True,
    ),
    # the step
    "positions": Tensor(
        shape=(rows,), dtypes=INT64, description=_every("each row's position in its request")
    ),
    "window_out_slots": Tensor(
        shape=(rows,),
        dtypes=INT32,
        description=_every(
            "the slot of window_cache each row's entry is written at; 0 for a row a graph is padded with,"
            " whose rows of the outputs are not defined"
        ),
    ),
    "window_cache": Tensor(
        shape=(window_pages, window_page_bytes),
        dtypes=U8,
        description=_every(
            "the layer's KV of the last 128 tokens, each rank its own copy. A page holds its entries' 576"
            " bytes of values, then their 8 bytes of scale codes, then padding; the rows' are written"
        ),
        mutable=True,
    ),
    "window_slots": Tensor(
        shape=(rows, window_width),
        dtypes=INT32,
        description=_every("the slots of window_cache each row attends, then -1"),
    ),
    "window_lens": Tensor(shape=(rows,), dtypes=INT32, description=_every("how many these are")),
    # the attention's weights
    **_mixer("attn", "attention"),
    "input_norm_weight": _norm(hidden, "input_layernorm"),
    "freqs_cis": Tensor(
        shape=(n_positions, rope_pairs, parts),
        dtypes=FP32,
        description=_every("the rotary table, the cosine and the sine of each: sglang's complex one"),
    ),
    "q_a_weight": _linear(q_lora, hidden, "the query's first projection"),
    "q_a_codes": _codes(q_lora_blocks, hidden_blocks),
    "kv_weight": _linear(head_dim, hidden, "the KV entry's projection"),
    "kv_codes": _codes(head_dim_blocks, hidden_blocks),
    "q_norm_weight": _norm(q_lora, "q_norm"),
    "kv_norm_weight": _norm(head_dim, "kv_norm"),
    "q_b_weight": _linear(q_rows, q_lora, "wq_b", own=True),
    "q_b_codes": _codes(q_blocks, q_lora_blocks, own=True),
    "attn_sink": Tensor(
        shape=(all_heads,),
        dtypes=FP32,
        description=_every("each head's score of attending nothing, every rank's heads"),
    ),
    "o_a_weight": Tensor(
        shape=(o_rows, o_group_cols), dtypes=BF16, description=_own("wo_a's weight, its groups in turn")
    ),
    "o_b_weight": _linear(hidden, o_rows, "wo_b", own=True),
    "o_b_codes": _codes(hidden_blocks, o_blocks, own=True),
    # the compressed KV
    "kv_cache": Tensor(
        shape=(kv_pages, kv_page_bytes),
        dtypes=FP8,
        description=_every("the compressed KV the layer reads, each rank its own copy, as window_cache"),
    ),
    "topk_slots": Tensor(
        shape=(rows, topk),
        dtypes=INT32,
        description=_every("the slots of kv_cache each row attends, then -1"),
    ),
    "topk_lens": Tensor(shape=(rows,), dtypes=INT32, description=_every("how many these are")),
    # the index
    "index_q_weight": _linear(index_q_rows, q_lora, "the indexer's wq_b"),
    "index_q_codes": _codes(index_q_blocks, q_lora_blocks),
    "index_head_weight": Tensor(
        shape=(index_heads, hidden), dtypes=BF16, description=_every("the indexer's weights_proj's weight")
    ),
    "index_head_scale": Scalar(type=float, description="multiplies each index head's weight"),
    "index_keys": Tensor(
        shape=(index_pages, one, key_groups, page_keys, group_bytes),
        dtypes=FP4,
        description=_every("the index keys the layer scores, each rank its own copy"),
    ),
    "index_key_codes": Tensor(
        shape=(index_pages, one, key_groups, page_keys),
        dtypes=U8,
        description=_every(
            "a scale code per 32 values of a key: key k of a page has the place (k % 16) * 4 + k // 16"
        ),
    ),
    "page_table": Tensor(
        shape=(rows, context_pages),
        dtypes=INT32,
        description=_every("the pages of each row's request in the index and in kv_cache"),
    ),
    "compressed_lens": Tensor(
        shape=(rows,), dtypes=INT32, description=_every("compressed entries of each row's context")
    ),
    "candidate_blocks": Tensor(
        shape=(rows, blocks),
        dtypes=INT32,
        description=_every(
            "the blocks of 8 positions each row selects within, in any order, as the candidate source left"
            " them; not defined, and every block one, in a row whose context has no more than 2048 blocks"
        ),
    ),
    # the compressor
    "compress_weight": Tensor(
        shape=(compress_rows, hidden),
        dtypes=BF16,
        description=_every("the compressor's projection of a token's entry, then of its scores for a pair"),
    ),
    "compress_norm_weight": _norm(head_dim, "the compressor's norm"),
    "index_k_weight": Tensor(
        shape=(index_dim, head_dim), dtypes=BF16, description=_every("the indexer's wk's weight")
    ),
    "index_k_norm_weight": _norm(index_dim, "the indexer's k_norm"),
    "token_slots": Tensor(
        shape=(rows,),
        dtypes=INT64 + INT32,
        description=_every(
            "each row's slot of the uncompressed KV: its entry's of kv_cache times the ratio, plus the"
            " position's remainder; 0 for a row a graph is padded with, which writes nothing"
        ),
    ),
    "index_out_slots": Tensor(
        shape=(rows,),
        dtypes=INT64 + INT32,
        description=_every(
            "the slot of index_keys each row's key is written at; none is where it is under 1"
        ),
    ),
    "pending_pairs": Tensor(
        shape=(ring_rows, pair_cols),
        dtypes=FP32,
        description=_every(
            "the first tokens of pairs that wait for the second, each rank its own copy: a token's place is"
            " row_requests * ring_size + position % ring_size"
        ),
        mutable=True,
    ),
    "row_requests": Tensor(
        shape=(rows,), dtypes=INT64, description=_every("each row's request, by its number in the pool")
    ),
    "rows_per_request": Scalar(type=int, description="rows a request has in the step"),
    "ring_size": Scalar(type=int, description="places a request has in pending_pairs"),
    # the MoE
    **_mixer("mlp", "MoE"),
    "post_norm_weight": _norm(hidden, "post_attention_layernorm"),
    "router_weight": Tensor(shape=(routed, hidden), dtypes=BF16, description=_every("the MoE gate's weight")),
    "correction_bias": Tensor(
        shape=(routed,),
        dtypes=BF16 + FP32,
        description=_every("added to the scores to pick experts, not to weigh them"),
    ),
    "w13_weight": Tensor(
        shape=(experts, gate_up_rows, hidden_bytes),
        dtypes=FP4,
        description=_own(
            "each expert's gate rows and up rows, 16 of one and 16 of the other in turn, in fp4 in the"
            " 16 x 16 tiles of aiter's shuffle; past 576 values of an expert on a rank it is padding. The"
            " shared expert, which every row takes at weight 1, is the last"
        ),
    ),
    "w13_codes": _expert_codes(w13_rows, hidden_blocks),
    "w2_weight": Tensor(
        shape=(experts, hidden, inter_bytes),
        dtypes=FP4,
        description=_own("each expert's down, as w13_weight"),
    ),
    "w2_codes": _expert_codes(w2_rows, inter_blocks),
    "routed_per_row": Scalar(type=int, description="routed experts a row takes: 6, 3 in the draft model"),
    "shuffled": Scalar(
        type=bool, description="whether sglang keeps the fp8 weights in the 16 x 16 tiles of aiter's shuffle"
    ),
}

# the inputs of each kind, in the order of its function
STREAM = ("mlp_out", "residual", "post", "comb", "pre")
WINDOW = ("positions", "window_out_slots", "window_cache", "window_slots", "window_lens")
ATTENTION = (
    "attn_mix_weight",
    "attn_mix_scale",
    "attn_mix_bias",
    "input_norm_weight",
    "freqs_cis",
    "q_a_weight",
    "q_a_codes",
    "kv_weight",
    "kv_codes",
    "q_norm_weight",
    "kv_norm_weight",
    "q_b_weight",
    "q_b_codes",
    "attn_sink",
    "o_a_weight",
    "o_b_weight",
    "o_b_codes",
)
MOE = (
    "mlp_mix_weight",
    "mlp_mix_scale",
    "mlp_mix_bias",
    "post_norm_weight",
    "router_weight",
    "correction_bias",
    "w13_weight",
    "w13_codes",
    "w2_weight",
    "w2_codes",
    "routed_per_row",
    "shuffled",
)
COMPRESSED = ("kv_cache", "topk_slots", "topk_lens")
INDEX = (
    "index_q_weight",
    "index_q_codes",
    "index_head_weight",
    "index_head_scale",
    "index_keys",
    "index_key_codes",
    "page_table",
    "compressed_lens",
)
COMPRESSOR = (
    "compress_weight",
    "compress_norm_weight",
    "index_k_weight",
    "index_k_norm_weight",
    "token_slots",
    "index_out_slots",
)
PAIRS = ("pending_pairs", "row_requests", "rows_per_request", "ring_size")
# sized by the server and not by the model: a kernel reads them whatever their size
SIZED_BY_SERVER = (
    "window_cache",
    "kv_cache",
    "index_keys",
    "index_key_codes",
    "page_table",
    "pending_pairs",
    "freqs_cis",
)

OUTPUTS = {
    "mlp_out_new": Tensor(
        shape=(rows, hidden),
        dtypes=BF16,
        description="this rank's part of this layer's MoE's output, for the next layer to add",
        mutable=True,
    ),
    "residual_new": Tensor(
        shape=(rows, streams, hidden),
        dtypes=BF16,
        description="the streams with this layer's attention added, the same on every rank",
        mutable=True,
    ),
    "post_new": Tensor(
        shape=(rows, streams), dtypes=FP32, description="that output's weight in each stream", mutable=True
    ),
    "comb_new": Tensor(
        shape=(rows, streams, streams), dtypes=FP32, description="as comb, for that output", mutable=True
    ),
    "pre_new": Tensor(
        shape=(rows, streams), dtypes=FP32, description="as pre, for the next layer", mutable=True
    ),
}
SELECTED_BLOCKS = Tensor(
    shape=(rows, blocks),
    dtypes=INT32,
    description=(
        "2048 blocks of 8 positions of each row, for the index layers after it to select within: the one with"
        " its newest entry, always, and those with the best keys, in any order; not defined in a row whose"
        " context has no more blocks"
    ),
    mutable=True,
)

STEP = (
    " on one rank of 4, as sglang v1.0.0 computes it in a decode or verify step on gfx950 with"
    " --kv-cache-dtype fp8_e4m3: "
)
COMMON = (
    "The layer before's MoE output, summed over the ranks, is added to the streams. A hyper-connection makes"
    " pre, post and comb of the streams (comb by 20 rounds of Sinkhorn); the attention's input is the streams"
    " weighted by the pre before, normed. A row's query attends the entries of its window and its compressed"
    " ones, with its own written first; the output, summed over the ranks, is added to the streams by post"
    " and comb. The MoE takes them in the same way: a row's routed experts are the best by"
    " sqrt(softplus(logit)) plus a bias, weighed by it without the bias, renormalized, times 1.5,"
    " and the shared expert is added"
)
SELECT = (
    " The row's compressed entries are the 512 whose keys score best, sum over the index's heads of weight *"
    " max(q . k, 0), or all where there are no more"
)


def _inputs(names: tuple[str, ...], written: tuple[str, ...] = ()) -> dict[str, Tensor | Scalar]:
    """The named inputs, those the kind writes marked so."""
    inputs = {name: TENSORS[name] for name in names}
    for name in written:
        read = inputs[name]
        assert isinstance(read, Tensor)
        inputs[name] = Tensor(
            shape=read.shape,
            dtypes=read.dtypes,
            description=f"{read.description}. The layer writes it before it reads it",
            mutable=True,
        )
    return inputs


class _LayerOperator(DistOperator):
    """What the kinds share: the caches and tables a server sizes do not pick a kernel, nor how far apart the
    rows of captured lie.
    """

    baseline = DeepseekV41LayerBaseline
    initializer = DeepseekV41LayerInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        told: dict[str, Any] = {name: call[name].dtype for name in SIZED_BY_SERVER if name in call}
        if "captured" in call:
            told["captured"] = len(call["captured"]) > 0
        return super().fingerprint(call | told)


class DeepseekV41WindowLayer(_LayerOperator):
    """A layer that attends its window alone: layers 0 and 1, and the draft model's three."""

    name = "sglang.deepseek_v41_window_layer@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=f"One of DeepSeek-V4.1-Flash's layers without compressed KV,{STEP}{COMMON}",
        inputs=_inputs((*STREAM, *WINDOW, *ATTENTION, *MOE)),
        outputs=dict(OUTPUTS),
    )
    reference = DeepseekV41WindowLayerReference


class DeepseekV41SparseLayer(_LayerOperator):
    """A layer that attends its window and the compressed entries a layer before it selected."""

    name = "sglang.deepseek_v41_sparse_layer@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=f"One of DeepSeek-V4.1-Flash's layers that attend a selection given them,{STEP}{COMMON}",
        inputs=_inputs((*STREAM, *WINDOW, *COMPRESSED, *ATTENTION, *MOE, "captured")),
        outputs=dict(OUTPUTS),
    )
    reference = DeepseekV41SparseLayerReference


class DeepseekV41IndexLayer(_LayerOperator):
    """A layer that selects its compressed entries within the candidate source's blocks: 24, 28, 32, 36."""

    name = "sglang.deepseek_v41_index_layer@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            f"One of DeepSeek-V4.1-Flash's layers that select within the candidate blocks,{STEP}{COMMON}."
            f"{SELECT}, among those in the row's candidate blocks"
        ),
        inputs=_inputs(
            (*STREAM, *WINDOW, *COMPRESSED, *INDEX, "candidate_blocks", *ATTENTION, *MOE),
            written=("topk_slots",),
        ),
        outputs=dict(OUTPUTS),
    )
    reference = DeepseekV41IndexLayerReference


class DeepseekV41PairSourceLayer(_LayerOperator):
    """A layer that writes the compressed KV, an entry for two tokens, and selects of it: 2, 8 and 14."""

    name = "sglang.deepseek_v41_pair_source_layer@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            f"One of DeepSeek-V4.1-Flash's layers that compress pairs of tokens,{STEP}{COMMON}."
            " A row at an odd position makes, of its token and the one before, weighed by the softmax of"
            " their scores, an entry of kv_cache and its index key; one at an even position waits in"
            f" pending_pairs.{SELECT}"
        ),
        inputs=_inputs(
            (*STREAM, *WINDOW, *COMPRESSED, *INDEX, *COMPRESSOR, *PAIRS, *ATTENTION, *MOE),
            written=("kv_cache", "topk_slots", "index_keys", "index_key_codes"),
        ),
        outputs=dict(OUTPUTS),
    )
    reference = DeepseekV41PairSourceLayerReference


class DeepseekV41CandidateSourceLayer(_LayerOperator):
    """The layer that writes the KV of the layers after it, an entry a token, and leaves the index layers the
    blocks they select within: 20, the candidate source.
    """

    name = "sglang.deepseek_v41_candidate_source_layer@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            f"DeepSeek-V4.1-Flash's candidate source, layer 20,{STEP}{COMMON}."
            f" Each row makes an entry of kv_cache and its index key.{SELECT}. A block's score is its best"
            " key's"
        ),
        inputs=_inputs(
            (*STREAM, *WINDOW, *COMPRESSED, *INDEX, *COMPRESSOR, *ATTENTION, *MOE),
            written=("kv_cache", "topk_slots", "index_keys", "index_key_codes"),
        ),
        outputs=OUTPUTS | {"candidate_blocks_new": SELECTED_BLOCKS},
    )
    reference = DeepseekV41CandidateSourceLayerReference

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """No input has the axis blocks."""
        outputs = {f"{name}_new": torch.empty_like(call[name], device="meta") for name in STREAM}
        shape = (len(call["positions"]), CANDIDATE_BLOCKS)
        return outputs | {"candidate_blocks_new": torch.empty(shape, dtype=torch.int32, device="meta")}
