# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GLM-5.3's three kinds of decoder layer, an operator each:
- the dense layers that select their own KV (layers 0 to 2);
- the MoE layers that select their own KV (layers 6, 10, ... 74);
- the other MoE layers, which attend to what the last selecting layer chose.

Each is from the whole stream entering a layer to the whole stream leaving it. The kinds share most of
their inputs, so one table (TENSORS) describes them all. The tensors are vLLM's own, as a server of 8 ranks
with fp8 weights and an fp8 KV cache holds them in a decode step, or in a step that verifies a draft's
tokens, in which a request has several rows.
"""

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Tensor
from aklr.plugins.vllm.models.glm53.mono.layers.baseline import Glm53LayerBaseline
from aklr.plugins.vllm.models.glm53.mono.layers.initializer import Glm53LayerInitializer
from aklr.plugins.vllm.models.glm53.mono.layers.reference import (
    EXPERT_WEIGHTS,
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
BYTES = (torch.uint8,)

rows = Axis(
    name="rows",
    description=(
        "tokens of the step, a row each: a request each in a decode step; in a step that verifies a draft's"
        " tokens, a request's last token and the draft's after it, rows one after another"
    ),
)
d_model = Axis(name="d_model", description="values of the stream's row: 6144")
d_model_blocks = Axis(name="d_model_blocks", description="128-blocks of d_model")
blocks = Axis(name="blocks", description="blocks of the server's KV cache")
block_slots = Axis(name="block_slots", description="slots of a block: 64")
kv_bytes = Axis(name="kv_bytes", description="bytes of a KV entry: the latent's 512, then k_pe's 64")
key_bytes = Axis(
    name="key_bytes", description="bytes a key takes of an index block: its 128 values, 4 of scale"
)
max_blocks = Axis(name="max_blocks", description="blocks a block table lists for a request: its longest's")
n_positions = Axis(name="n_positions", description="positions the rotary table holds")
d_rope = Axis(name="d_rope", description="values a position turns: 64, the table's 32 cosines, then 32 sines")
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
index_topk = Axis(name="index_topk", description="keys a row attends to: 2048")
d_index = Axis(name="d_index", description="values of an index key or head: 128")
index_q_rows = Axis(name="index_q_rows", description="wq_b's outputs: the indexer's 32 heads' d_index each")
index_q_blocks = Axis(name="index_q_blocks", description="128-blocks of wq_b's outputs")
index_k_rows = Axis(name="index_k_rows", description="wk's d_index outputs, then weights_proj's 32")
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


def _padded(out: Axis, into: Axis, of: str, own: bool = False) -> Tensor:
    description = f"{of}'s weight, as vLLM holds it: 256 bytes of padding after each row, so not contiguous"
    return Tensor(
        shape=(out, into), dtypes=FP8, description=_own(description) if own else _every(description)
    )


def _scale(*shape: Axis, own: bool = False) -> Tensor:
    description = "its scale per 128 x 128 block (weight_scale_inv)"
    return Tensor(shape=shape, dtypes=FP32, description=_own(description) if own else _every(description))


# Every input of the three kinds, by name.
TENSORS = {
    "hidden_states": Tensor(
        shape=(rows, d_model), dtypes=BF16, description=_every("the stream entering the layer")
    ),
    "positions": Tensor(
        shape=(rows,), dtypes=INT64, description=_every("each row's position in its request")
    ),
    "slot_mapping": Tensor(
        shape=(rows,),
        dtypes=INT64,
        description=_every(
            "the slot each row's KV entry is written at, and its index key where the layer has an indexer,"
            " no two alike; -1 for a padding row, for which nothing is written"
        ),
    ),
    "block_table": Tensor(
        shape=(rows, max_blocks),
        dtypes=INT32,
        description=_every(
            "the blocks that hold each row's request, in order, the same for each of a request's rows: what"
            " is at position p is in slot block_table[row, p // 64] * 64 + p % 64; a padding row's first is"
            " block 0, which no request holds"
        ),
    ),
    "seq_lens": Tensor(
        shape=(rows,),
        dtypes=INT32,
        description=_every(
            "keys each row scores: its position + 1, its own key the last, those of its request's rows"
            " before it in the step among them; of a padding row 0, or, where a CUDA graph is captured, 1"
            " to as many as a request has rows"
        ),
    ),
    "topk_indices": Tensor(
        shape=(rows, index_topk),
        dtypes=INT32,
        description=_every(
            "the keys each row attends to, as positions in its request, as the last layer that selects left"
            " them: a row's positions first, no two alike, then -1"
        ),
    ),
    "kv_cache": Tensor(
        shape=(blocks, block_slots, kv_bytes),
        dtypes=BYTES,
        description=_every(
            "the layer's KV cache, each rank its own copy, an entry its values in E4M3; the rows' entries"
            " are written"
        ),
        mutable=True,
    ),
    "index_k_cache": Tensor(
        shape=(blocks, block_slots, key_bytes),
        dtypes=BYTES,
        description=_every(
            "the layer's index cache, each rank its own copy: a block is its 64 keys' E4M3 values in"
            " 16 x 16 tiles [key // 16, value // 16, key % 16, value % 16], then their fp32 scales, powers"
            " of two; the rows' keys are written"
        ),
        mutable=True,
    ),
    "cos_sin_cache": Tensor(
        shape=(n_positions, d_rope),
        dtypes=BF16,
        description=_every("the rotary table, the attention's and the indexer's"),
    ),
    "input_norm_weight": _norm(d_model, "input_layernorm"),
    "qkv_a_weight": _padded(qkv_a_rows, d_model, "fused_qkv_a_proj"),
    "qkv_a_scale": _scale(qkv_a_blocks, d_model_blocks),
    "q_a_norm_weight": _norm(q_lora, "q_a_layernorm"),
    "kv_a_norm_weight": _norm(kv_lora, "kv_a_layernorm"),
    "q_b_weight": _padded(q_b_rows, q_lora, "q_b_proj", own=True),
    "q_b_scale": _scale(q_b_blocks, q_lora_blocks, own=True),
    "w_uk_t": Tensor(
        shape=(heads, d_nope, kv_lora),
        dtypes=BF16,
        description=_own(
            "the weight that absorbs q_nope into the latent (W_UK_T): a view, not contiguous, of kv_b_proj's"
            " weight in bf16, each head's d_nope rows, then its d_v"
        ),
    ),
    "w_uv": Tensor(
        shape=(heads, kv_lora, d_v),
        dtypes=BF16,
        description=_own("the weight from the latent to a head's output (W_UV): a view of the same"),
    ),
    "o_weight": _padded(d_model, o_cols, "o_proj", own=True),
    "o_scale": _scale(d_model_blocks, o_blocks, own=True),
    "post_norm_weight": _norm(d_model, "post_attention_layernorm"),
    "wq_b_weight": _padded(index_q_rows, q_lora, "the indexer's wq_b"),
    "wq_b_scale": _scale(index_q_blocks, q_lora_blocks),
    "wk_weights_proj_weight": Tensor(
        shape=(index_k_rows, d_model),
        dtypes=BF16,
        description=_every("the indexer's wk rows, then its weights_proj rows: a gate for each head"),
    ),
    "k_norm_weight": Tensor(
        shape=(d_index,), dtypes=FP32, description=_every("the indexer's k_norm weight, a LayerNorm's")
    ),
    "k_norm_bias": Tensor(shape=(d_index,), dtypes=FP32, description=_every("its bias")),
    "gate_up_weight": _padded(gate_up_rows, d_model, "the dense MLP's gate rows, then its up rows", own=True),
    "gate_up_scale": _scale(gate_up_blocks, d_model_blocks, own=True),
    "down_weight": _padded(d_model, d_inter, "the dense MLP's down", own=True),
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
        description=_own(
            "each expert's gate rows, then its up rows; the shared expert the last; shuffled in 16 x 16"
            " tiles as aiter's shuffle_weight leaves it and marked is_shuffled"
        ),
    ),
    "w13_scale": _scale(experts, gate_up_blocks, d_model_blocks, own=True),
    "w2_weight": Tensor(
        shape=(experts, d_model, d_inter),
        dtypes=FP8,
        description=_own("each expert's down, shuffled and marked alike"),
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
        "the keys each row attends to, as positions in its request, which the layers after read until the"
        " next that selects: its 2048 best-scoring keys' in any order, or every key's in order, then -1,"
        " where it has no more than 2048"
    ),
    mutable=True,
)

# what the kinds' descriptions share
STEP = (
    " on one rank, from the whole stream to the whole stream, as vLLM 0.35.0's"
    " DeepseekV32DecoderLayer.forward computes it on gfx950 with an fp8 KV cache in a decode step, or in"
    " one that verifies a draft's tokens, each row of which is computed as a decode step's would be once"
    " the request's rows before it are written: "
)
PREPARE = "the input norm, x = RMSNorm(hidden_states); q_a | latent | k_pe = qkv_a(x), q_lora = RMSNorm(q_a);"
INDEXER = (
    " the indexer, which writes each row's key LayerNorm(wk(x)), its first 64 values rotated, into the"
    " index cache in E4M3 at a power-of-two scale, scores the keys of the row's request, sum over the 32"
    " heads of gate * relu(q . key), q a head of wq_b(q_lora) rotated alike, gate weights_proj(x), and takes"
    " its 2048 best;"
)
ATTENTION = (
    " MLA, which writes each row's KV entry RMSNorm(latent) | rotated k_pe in E4M3 as it is and attends to"
    " the entries at the positions taken, this step's among them, each of the rank's heads of q_b(q_lora),"
    " its first 192 values times w_uk_t and its last 64 rotated, as the query, scores times 0.0625, the"
    " latent out times w_uv, then o_proj; the ranks' outputs summed onto the stream;"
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
    " The rotation turns pairs (2i, 2i + 1) by the rotary table's row at the row's position. The RMSNorms'"
    " eps is 1e-5, the LayerNorm's 1e-6. The ranks are torch.distributed's group. vLLM sums a layer's"
    " output over the ranks in the layer after, with its input norm; both are part of this operator all the"
    " same. A row whose slot_mapping is -1 is a padding row: vLLM fills a step up to the rows of its CUDA"
    " graph with them, and captures a graph on such rows alone. Nothing is written to the caches for it. At"
    " a capture it is given a key, the one at position 0 of block 0, or, where the graph is of a verifying"
    " step, block 0's first few, and is computed as any row. In a step"
    " filled up it is given none, and its layer_out is not defined: no top-k lists a position for it, vLLM's"
    " attention leaves it no output of its own, and nobody reads the row"
)

ATTENTION_WEIGHTS = (
    "input_norm_weight",
    "qkv_a_weight",
    "qkv_a_scale",
    "q_a_norm_weight",
    "kv_a_norm_weight",
    "q_b_weight",
    "q_b_scale",
    "w_uk_t",
    "w_uv",
    "o_weight",
    "o_scale",
    "post_norm_weight",
)
INDEXER_WEIGHTS = ("wq_b_weight", "wq_b_scale", "wk_weights_proj_weight", "k_norm_weight", "k_norm_bias")
DENSE_WEIGHTS = ("gate_up_weight", "gate_up_scale", "down_weight", "down_scale")
MOE_WEIGHTS = ("router_weight", "correction_bias", "w13_weight", "w13_scale", "w2_weight", "w2_scale")
SELECTING_STEP = (
    "hidden_states",
    "positions",
    "slot_mapping",
    "block_table",
    "seq_lens",
    "kv_cache",
    "index_k_cache",
    "cos_sin_cache",
)
HANDED_STEP = (
    "hidden_states",
    "positions",
    "slot_mapping",
    "block_table",
    "topk_indices",
    "kv_cache",
    "cos_sin_cache",
)
DENSE_INDEX_INPUTS = SELECTING_STEP + ATTENTION_WEIGHTS + INDEXER_WEIGHTS + DENSE_WEIGHTS
MOE_INDEX_INPUTS = SELECTING_STEP + ATTENTION_WEIGHTS + INDEXER_WEIGHTS + MOE_WEIGHTS
MOE_INPUTS = HANDED_STEP + ATTENTION_WEIGHTS + MOE_WEIGHTS
# The caches and tables. vLLM sizes them by its server (its KV blocks, context, positions). A kernel reads
# them by address, whatever their size.
SIZED_BY_SERVER = ("block_table", "kv_cache", "index_k_cache", "cos_sin_cache")


def _by_dtype_where_sized_by_server(call: dict[str, Any]) -> dict[str, Any]:
    """call with each cache or table (SIZED_BY_SERVER) replaced by its dtype. A layer's fingerprint is of
    this, so it does not depend on a server's sizes.
    """
    return call | {name: getattr(call[name], "dtype", None) for name in SIZED_BY_SERVER if name in call}


def _experts_shuffled(call: dict[str, Any]) -> bool:
    """Whether the experts' weights are marked shuffled, as vLLM's are: the reference reads them so."""
    return all(getattr(call[name], SHUFFLED, False) is True for name in EXPERT_WEIGHTS)


def _selected_outputs(sizes: dict[str, int]) -> dict[str, torch.Tensor]:
    """The outputs of a layer that selects its own KV, as meta tensors. index_topk is no input's axis, so
    it cannot be inferred: it is GLM-5.3's 2048.
    """
    return {
        "layer_out": torch.empty((sizes["rows"], sizes["d_model"]), dtype=torch.bfloat16, device="meta"),
        "topk_indices": torch.empty((sizes["rows"], INDEX_TOPK), dtype=torch.int32, device="meta"),
    }


class Glm53DenseIndexLayer(DistOperator):
    """A dense layer of GLM-5.3 that selects its own KV."""

    name = "vllm.glm53_dense_index_layer@1"
    requires = {"vllm": "==0.35.0"}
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
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _selected_outputs(cls.axis_sizes(call))


class Glm53MoeIndexLayer(DistOperator):
    """An MoE layer of GLM-5.3 that selects its own KV."""

    name = "vllm.glm53_moe_index_layer@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "One of GLM-5.3's MoE layers that select their own KV (layers 6, 10, ... 74),"
            + STEP
            + PREPARE
            + INDEXER
            + ATTENTION
            + MOE
            + COMMON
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
        """As Operator's, and the experts' weights are marked shuffled."""
        return super().supports(call) and _experts_shuffled(call)

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _selected_outputs(cls.axis_sizes(call))


class Glm53MoeLayer(DistOperator):
    """An MoE layer of GLM-5.3 that attends the KV it is handed."""

    name = "vllm.glm53_moe_layer@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "One of GLM-5.3's MoE layers whose attention reads the keys it is handed (topk_indices; -1:"
            " none), those the last layer that selects chose," + STEP + PREPARE + ATTENTION + MOE + COMMON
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
        """As Operator's, and the experts' weights are marked shuffled."""
        return super().supports(call) and _experts_shuffled(call)
