# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5.3's three kinds of decoder layer, an operator each: the dense layers that select their own KV
(layers 0 to 2), the MoE layers that select their own KV (layers 6, 10, ... 74) and the other MoE layers,
which attend to what the last selecting layer chose. The kinds share their attention, two of them the
indexer and two the experts, so they share one table of tensors (TENSORS), from which each takes its inputs
in the order of its own function, and one reference, baseline and initializer.
"""

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Tensor
from aklr.plugins.sglang.monokernels.glm53.layers.baseline import Glm53LayerBaseline
from aklr.plugins.sglang.monokernels.glm53.layers.initializer import Glm53LayerInitializer
from aklr.plugins.sglang.monokernels.glm53.layers.reference import (
    FP8_LINEARS,
    INDEX_TOPK,
    SHUFFLED,
    Glm53DenseIndexLayerReference,
    Glm53MoeIndexLayerReference,
    Glm53MoeLayerReference,
)

FP8 = (torch.float8_e4m3fn,)
BF16 = (torch.bfloat16,)
FP32 = (torch.float32,)
INT64 = (torch.int64,)
INT32 = (torch.int32,)

rows = Axis(name="rows", description="tokens of the step, a row each")
d_model = Axis(name="d_model", description="values of the stream's row: 6144")
d_model_blocks = Axis(name="d_model_blocks", description="128-blocks of d_model")
one = Axis(name="one", description="1, as sglang shapes the tensor")
kv_slots = Axis(name="kv_slots", description="entries of the KV cache: 64 an index page")
d_kv = Axis(name="d_kv", description="values of a KV entry: the latent's 512, then k_pe's 64")
n_positions = Axis(name="n_positions", description="positions the rotary tables hold")
d_rope_half = Axis(name="d_rope_half", description="pairs a position turns: 32")
qkv_a_rows = Axis(name="qkv_a_rows", description="qkv_a's outputs: q_lora + kv_lora + 64")
qkv_a_blocks = Axis(name="qkv_a_blocks", description="128-blocks of qkv_a's outputs, the last one short")
q_lora = Axis(name="q_lora", description="q_a's width: 2048")
q_lora_blocks = Axis(name="q_lora_blocks", description="128-blocks of q_lora")
kv_lora = Axis(name="kv_lora", description="the latent's width: 512")
heads = Axis(name="heads", description="attention heads on this rank: 8 of the 64")
q_b_rows = Axis(name="q_b_rows", description="q_b's outputs: this rank's heads' 192 + 64 each")
q_b_blocks = Axis(name="q_b_blocks", description="128-blocks of q_b's outputs")
d_nope = Axis(name="d_nope", description="a query head's values without rotation: 192")
d_v = Axis(name="d_v", description="a head's output width: 256")
o_cols = Axis(name="o_cols", description="o_proj's inputs: this rank's heads' outputs")
o_blocks = Axis(name="o_blocks", description="128-blocks of o_proj's inputs")
index_topk = Axis(name="index_topk", description="KV slots a row attends to: 2048")
max_pages = Axis(name="max_pages", description="pages a row's page table lists: its longest context's")
index_pages = Axis(name="index_pages", description="pages of the index cache, 64 keys each")
page_bytes = Axis(
    name="page_bytes", description="bytes of an index page: 64 keys' 128 values, then 64 fp32 scales"
)
index_heads = Axis(name="index_heads", description="the indexer's heads: 32")
d_index = Axis(name="d_index", description="values of an index key or head: 128")
index_q_rows = Axis(name="index_q_rows", description="wq_b's outputs: index_heads * d_index")
index_q_blocks = Axis(name="index_q_blocks", description="128-blocks of wq_b's outputs")
index_k_blocks = Axis(name="index_k_blocks", description="128-blocks of wk's outputs: 1")
routed = Axis(name="routed", description="routed experts: 256")
experts = Axis(name="experts", description="expert slots: the routed ones, then the shared one")
gate_up_rows = Axis(
    name="gate_up_rows",
    description="the gate and up outputs of an MLP or an expert on this rank: 2 * d_inter",
)
gate_up_blocks = Axis(name="gate_up_blocks", description="128-blocks of gate_up_rows")
d_inter = Axis(
    name="d_inter",
    description="the intermediate size of an MLP or an expert on this rank: 1536 of 12288, 256 of 2048",
)
d_inter_blocks = Axis(name="d_inter_blocks", description="128-blocks of d_inter")


def _every(what: str) -> str:
    return f"{what}; the same on every rank"


def _own(what: str) -> str:
    return f"{what}; this rank's shard"


def _norm(axis: Axis, of: str) -> Tensor:
    return Tensor(shape=(axis,), dtypes=BF16, description=_every(f"{of}'s weight"))


def _scale(*shape: Axis, own: bool = False) -> Tensor:
    description = "its scale per 128 x 128 block"
    return Tensor(shape=shape, dtypes=FP32, description=_own(description) if own else _every(description))


# every input of the three kinds by name, the tensors sglang's own, as it holds them
TENSORS = {
    "hidden_states": Tensor(
        shape=(rows, d_model), dtypes=BF16, description=_every("the stream entering the layer")
    ),
    "positions": Tensor(
        shape=(rows,), dtypes=INT64, description=_every("each row's position in its request")
    ),
    "out_cache_loc": Tensor(
        shape=(rows,),
        dtypes=INT64,
        description=_every("the slot each row's KV entry and index key are written at, no two alike"),
    ),
    "topk_indices": Tensor(
        shape=(rows, index_topk),
        dtypes=INT32,
        description=_every(
            "the KV slots each row attends to, as the last layer that selects left them: a row's slots"
            " first, no two alike, then -1"
        ),
    ),
    "page_table": Tensor(
        shape=(rows, max_pages),
        dtypes=INT32,
        description=_every(
            "each row's request's pages: the key at position p is in slot page_table[row, p // 64] * 64"
            " + p % 64; entries past the context are 0"
        ),
    ),
    "seq_lens": Tensor(
        shape=(rows,),
        dtypes=INT32,
        description=_every("keys each row scores: its position + 1, its own key the last"),
    ),
    "kv_cache": Tensor(
        shape=(kv_slots, one, d_kv),
        dtypes=FP8,
        description=_every("the layer's KV cache, each rank its own copy; the rows' entries are written"),
        mutable=True,
    ),
    "index_k_cache": Tensor(
        shape=(index_pages, page_bytes),
        dtypes=(torch.uint8,),
        description=_every(
            "the layer's index cache, each rank its own copy: a page is its 64 keys' E4M3 values in"
            " 16 x 16 tiles [key // 16, value // 16, key % 16, value % 16], then their fp32 scales, powers"
            " of two; the rows' keys are written, not Hadamard-rotated"
        ),
        mutable=True,
    ),
    "cos_cache": Tensor(
        shape=(n_positions, one, one, d_rope_half),
        dtypes=BF16,
        description=_every("the rotary table's cosines, the attention's"),
    ),
    "sin_cache": Tensor(
        shape=(n_positions, one, one, d_rope_half), dtypes=BF16, description=_every("its sines")
    ),
    "index_cos": Tensor(
        shape=(n_positions, d_rope_half),
        dtypes=BF16,
        description=_every("the indexer's rotary cosines; sglang's are a view of cos_cache"),
    ),
    "index_sin": Tensor(shape=(n_positions, d_rope_half), dtypes=BF16, description=_every("its sines")),
    "input_norm_weight": _norm(d_model, "input_layernorm"),
    "qkv_a_weight": Tensor(
        shape=(qkv_a_rows, d_model),
        dtypes=FP8,
        description=_every(
            "fused_qkv_a_proj_with_mqa's weight, shuffled in 16 x 16 tiles as aiter's shuffle_weight leaves"
            " it and marked is_shuffled, as every weight called shuffled here"
        ),
    ),
    "qkv_a_scale": _scale(qkv_a_blocks, d_model_blocks),
    "q_a_norm_weight": _norm(q_lora, "q_a_layernorm"),
    "kv_a_norm_weight": _norm(kv_lora, "kv_a_layernorm"),
    "q_b_weight": Tensor(
        shape=(q_b_rows, q_lora), dtypes=FP8, description=_own("q_b_proj's weight, shuffled")
    ),
    "q_b_scale": _scale(q_b_blocks, q_lora_blocks, own=True),
    "w_kc": Tensor(
        shape=(heads, d_nope, kv_lora),
        dtypes=FP8,
        description=_own(
            "the weight that absorbs q_nope into the latent, as sglang holds it: a view, not contiguous,"
            " of memory laid out [heads, kv_lora, d_nope]"
        ),
    ),
    "w_vc": Tensor(
        shape=(heads, kv_lora, d_v),
        dtypes=FP8,
        description=_own(
            "the weight from the latent to a head's output, a view of memory laid out [heads, d_v, kv_lora]"
        ),
    ),
    "w_scale": Tensor(shape=(), dtypes=FP32, description=_own("w_kc's and w_vc's one scale")),
    "o_weight": Tensor(shape=(d_model, o_cols), dtypes=FP8, description=_own("o_proj's weight, shuffled")),
    "o_scale": _scale(d_model_blocks, o_blocks, own=True),
    "wq_b_weight": Tensor(
        shape=(index_q_rows, q_lora), dtypes=FP8, description=_every("the indexer's wq_b weight, shuffled")
    ),
    "wq_b_scale": _scale(index_q_blocks, q_lora_blocks),
    "wk_weight": Tensor(
        shape=(d_index, d_model), dtypes=FP8, description=_every("the indexer's wk weight, shuffled")
    ),
    "wk_scale": _scale(index_k_blocks, d_model_blocks),
    "weights_proj_weight": Tensor(
        shape=(index_heads, d_model),
        dtypes=BF16,
        description=_every("the indexer's weights_proj weight: a gate for each head"),
    ),
    "k_norm_weight": Tensor(
        shape=(d_index,), dtypes=FP32, description=_every("the indexer's k_norm weight, a LayerNorm's")
    ),
    "k_norm_bias": Tensor(shape=(d_index,), dtypes=FP32, description=_every("its bias")),
    "post_norm_weight": _norm(d_model, "post_attention_layernorm"),
    "gate_up_weight": Tensor(
        shape=(gate_up_rows, d_model),
        dtypes=FP8,
        description=_own("the dense MLP's gate rows, then its up rows; shuffled"),
    ),
    "gate_up_scale": _scale(gate_up_blocks, d_model_blocks, own=True),
    "down_weight": Tensor(
        shape=(d_model, d_inter), dtypes=FP8, description=_own("the dense MLP's down, shuffled")
    ),
    "down_scale": _scale(d_model_blocks, d_inter_blocks, own=True),
    "router_weight": Tensor(
        shape=(routed, d_model), dtypes=BF16, description=_every("the MoE gate's weight")
    ),
    "correction_bias": Tensor(
        shape=(routed,),
        dtypes=FP32,
        description=_every("e_score_correction_bias: added to the scores to pick experts, not to weigh"),
    ),
    "w13_weight": Tensor(
        shape=(experts, gate_up_rows, d_model),
        dtypes=FP8,
        description=_own("each expert's gate rows, then its up rows; the shared expert the last; shuffled"),
    ),
    "w13_scale": _scale(experts, gate_up_blocks, d_model_blocks, own=True),
    "w2_weight": Tensor(
        shape=(experts, d_model, d_inter), dtypes=FP8, description=_own("each expert's down, shuffled")
    ),
    "w2_scale": _scale(experts, d_model_blocks, d_inter_blocks, own=True),
}

LAYER_OUT = Tensor(
    shape=(rows, d_model),
    dtypes=BF16,
    description="the stream leaving the layer, the same on every rank",
    mutable=True,
)
SELECTED = Tensor(
    shape=(rows, index_topk),
    dtypes=INT32,
    description=(
        "the KV slots each row attends to, which the layers after read until the next that selects: its"
        " 2048 best-scoring keys' in any order, or every key's in order, then -1, where it has no more than"
        " 2048"
    ),
    mutable=True,
)

# what the kinds' descriptions share
STEP = (
    " on one rank, from the whole stream to the whole stream, as sglang v1.0.0's"
    " DeepseekV2DecoderLayer.forward computes it in a decode or verify step on gfx950 with an fp8 KV cache: "
)
INDEXER = (
    " the indexer (aiter's fused fp8 index writer, no Hadamard transform), which writes each row's key"
    " LayerNorm(wk(x)), its first 64 values rotated, into the index cache in E4M3 at a power-of-two scale,"
    " scores the keys of the row's context, sum over the 32 heads of gate * relu(q . key), q a head of"
    " wq_b(q_lora) rotated alike, gate weights_proj(x), and takes its 2048 best as KV slots;"
)
ATTENTION = (
    " MLA, which writes each row's KV entry RMSNorm(latent) | rotated k_pe in E4M3 as it is (attn_mqa.k_scale"
    " is 1 for a checkpoint that carries no KV scale, as GLM-5.3's) and attends to the row's slots, this"
    " step's among them, each of the rank's heads of q_b(q_lora), its first 192 values times w_kc and its"
    " last 64 rotated, as the query, scores times 0.0625, the latent out times w_vc, then o_proj; the ranks'"
    " outputs summed onto the stream;"
)
MOE = (
    " the MoE on the normalized stream: each row's 8 routed experts by sigmoid(router logit) +"
    " correction_bias, weighed by their sigmoids over the sigmoids' sum times 2.5, and the shared expert"
    " (the last slot) at weight 1, an expert down(silu(gate) * up); the ranks' outputs summed onto the"
    " stream."
)
DENSE_MLP = (
    " the dense MLP on the normalized stream, down(silu(gate) * up), gate and up the halves of gate_up's"
    " output; the ranks' outputs summed onto the stream."
)
COMMON = (
    " The rotation turns pairs (2i, 2i + 1) by the rotary tables' row at the row's position. The RMSNorms'"
    " eps is 1e-5, the LayerNorm's 1e-6. The fp8 linears take their input in E4M3 per 128 values of a row."
    " The ranks are torch.distributed's group. sglang fuses a layer's input norm into the layer before; it"
    " is part of this operator all the same"
)
PREPARE = "the input norm, x = RMSNorm(hidden_states); q_a | latent | k_pe = qkv_a(x), q_lora = RMSNorm(q_a);"

DENSE_INDEX_INPUTS = (
    "hidden_states",
    "positions",
    "out_cache_loc",
    "kv_cache",
    "cos_cache",
    "sin_cache",
    "input_norm_weight",
    "qkv_a_weight",
    "qkv_a_scale",
    "q_a_norm_weight",
    "kv_a_norm_weight",
    "q_b_weight",
    "q_b_scale",
    "w_kc",
    "w_vc",
    "w_scale",
    "o_weight",
    "o_scale",
    "post_norm_weight",
    "wq_b_weight",
    "wq_b_scale",
    "wk_weight",
    "wk_scale",
    "weights_proj_weight",
    "k_norm_weight",
    "k_norm_bias",
    "index_cos",
    "index_sin",
    "index_k_cache",
    "page_table",
    "seq_lens",
    "gate_up_weight",
    "gate_up_scale",
    "down_weight",
    "down_scale",
)
MOE_INDEX_INPUTS = (
    "hidden_states",
    "positions",
    "out_cache_loc",
    "page_table",
    "seq_lens",
    "kv_cache",
    "index_k_cache",
    "cos_cache",
    "sin_cache",
    "input_norm_weight",
    "qkv_a_weight",
    "qkv_a_scale",
    "q_a_norm_weight",
    "kv_a_norm_weight",
    "q_b_weight",
    "q_b_scale",
    "w_kc",
    "w_vc",
    "w_scale",
    "o_weight",
    "o_scale",
    "wq_b_weight",
    "wq_b_scale",
    "wk_weight",
    "wk_scale",
    "weights_proj_weight",
    "k_norm_weight",
    "k_norm_bias",
    "post_norm_weight",
    "router_weight",
    "correction_bias",
    "w13_weight",
    "w13_scale",
    "w2_weight",
    "w2_scale",
)
MOE_INPUTS = (
    "hidden_states",
    "positions",
    "out_cache_loc",
    "topk_indices",
    "kv_cache",
    "cos_cache",
    "sin_cache",
    "input_norm_weight",
    "qkv_a_weight",
    "qkv_a_scale",
    "q_a_norm_weight",
    "kv_a_norm_weight",
    "q_b_weight",
    "q_b_scale",
    "w_kc",
    "w_vc",
    "w_scale",
    "o_weight",
    "o_scale",
    "post_norm_weight",
    "router_weight",
    "correction_bias",
    "w13_weight",
    "w13_scale",
    "w2_weight",
    "w2_scale",
)

# a cache or a table: sglang sizes them by its server (its KV slots, index pages, context, positions), and a
# kernel reads them by address, whatever their size
SIZED_BY_SERVER = (
    "page_table",
    "kv_cache",
    "index_k_cache",
    "cos_cache",
    "sin_cache",
    "index_cos",
    "index_sin",
)


def _by_dtype_where_sized_by_server(call: dict[str, Any]) -> dict[str, Any]:
    """call, a cache or a table (SIZED_BY_SERVER) as its dtype alone: what a layer's fingerprint is of."""
    return call | {name: getattr(call[name], "dtype", None) for name in SIZED_BY_SERVER if name in call}


def _fp8_linears_shuffled(call: dict[str, Any]) -> bool:
    """Whether the fp8 linear weights of a call are marked shuffled, as sglang's are: the reference reads
    them so.
    """
    weights = [call[f"{name}_weight"] for name in FP8_LINEARS if f"{name}_weight" in call]
    return all(getattr(weight, SHUFFLED, False) is True for weight in weights)


def _selected_outputs(sizes: dict[str, int]) -> dict[str, torch.Tensor]:
    """The outputs of a layer that selects its own KV, as meta tensors, from its axes' sizes: index_topk
    is no input's axis, it is GLM-5.3's 2048.
    """
    return {
        "layer_out": torch.empty((sizes["rows"], sizes["d_model"]), dtype=torch.bfloat16, device="meta"),
        "topk_indices": torch.empty((sizes["rows"], INDEX_TOPK), dtype=torch.int32, device="meta"),
    }


class Glm53DenseIndexLayer(DistOperator):
    """A dense layer of GLM-5.3 that selects its own KV."""

    name = "sglang.glm53_dense_index_layer@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "One of GLM-5.3's dense layers, which select their own KV (layers 0 to 2),"
            + STEP
            + PREPARE
            + INDEXER
            + ATTENTION
            + DENSE_MLP
            + COMMON
        ),
        inputs={name: TENSORS[name] for name in DENSE_INDEX_INPUTS},
        outputs={"layer_out": LAYER_OUT, "topk_indices": SELECTED},
    )
    reference = Glm53DenseIndexLayerReference
    baseline = Glm53LayerBaseline
    initializer = Glm53LayerInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """As Operator's, a cache or a table (SIZED_BY_SERVER) by its dtype alone."""
        return super().fingerprint(_by_dtype_where_sized_by_server(call))

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the fp8 linear weights are marked shuffled."""
        return super().supports(call) and _fp8_linears_shuffled(call)

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _selected_outputs(cls.axis_sizes(call))


class Glm53MoeIndexLayer(DistOperator):
    """An MoE layer of GLM-5.3 that selects its own KV."""

    name = "sglang.glm53_moe_index_layer@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "One of GLM-5.3's MoE layers that select their own KV (layers 6, 10, ... 74, and the draft"
            " model's layer in a draft extend step)," + STEP + PREPARE + INDEXER + ATTENTION + MOE + COMMON
        ),
        inputs={name: TENSORS[name] for name in MOE_INDEX_INPUTS},
        outputs={"layer_out": LAYER_OUT, "topk_indices": SELECTED},
    )
    reference = Glm53MoeIndexLayerReference
    baseline = Glm53LayerBaseline
    initializer = Glm53LayerInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """As Operator's, a cache or a table (SIZED_BY_SERVER) by its dtype alone."""
        return super().fingerprint(_by_dtype_where_sized_by_server(call))

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the fp8 linear weights are marked shuffled."""
        return super().supports(call) and _fp8_linears_shuffled(call)

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _selected_outputs(cls.axis_sizes(call))


class Glm53MoeLayer(DistOperator):
    """An MoE layer of GLM-5.3 that attends the KV it is handed."""

    name = "sglang.glm53_moe_layer@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "One of GLM-5.3's MoE layers whose attention reads the KV slots it is handed (topk_indices;"
            " -1: none): those the last layer that selects chose, or, of the draft model's layer in a draft"
            " decode step, those the draft extend step before it chose,"
            + STEP
            + PREPARE
            + ATTENTION
            + MOE
            + COMMON
        ),
        inputs={name: TENSORS[name] for name in MOE_INPUTS},
        outputs={"layer_out": LAYER_OUT},
    )
    reference = Glm53MoeLayerReference
    baseline = Glm53LayerBaseline
    initializer = Glm53LayerInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """As Operator's, a cache or a table (SIZED_BY_SERVER) by its dtype alone."""
        return super().fingerprint(_by_dtype_where_sized_by_server(call))

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the fp8 linear weights are marked shuffled."""
        return super().supports(call) and _fp8_linears_shuffled(call)
