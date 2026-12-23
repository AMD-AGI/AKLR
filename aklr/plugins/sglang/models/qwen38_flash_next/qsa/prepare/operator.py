# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.prepare.baseline import (
    Qwen38QsaPrepareBaseline,
    Qwen38QsaPreparePrefillBaseline,
)
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.prepare.initializer import (
    Qwen38QsaPrepareInitializer,
    Qwen38QsaPreparePrefillInitializer,
)
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.prepare.reference import (
    Qwen38QsaPreparePrefillReference,
    Qwen38QsaPrepareReference,
)

BF16 = (torch.bfloat16,)
FP8 = (torch.float8_e4m3fn,)
F32 = (torch.float32,)
I32 = (torch.int32,)
I64 = (torch.int64,)

m = Axis(name="m", description="rows: the tokens of the step")
n = Axis(name="n", description="hidden size")
qkv = Axis(
    name="qkv", description="outputs of qkv_proj: 2 * h * d of queries and gate, kv * d of keys and of values"
)
iqk = Axis(name="iqk", description="outputs of index_qk_proj: the index's query heads, then its key's one")
h = Axis(name="h", description="query heads")
kv = Axis(name="kv", description="KV heads")
d = Axis(name="d", description="head size")
ih = Axis(name="ih", description="index query heads")
ikv = Axis(name="ikv", description="index key heads: 1")
e = Axis(name="e", description="index head size")
axes = Axis(name="axes", description="3: a token's temporal, height and width position")
places = Axis(name="places", description="positions of the rotary table")
rotary = Axis(name="rotary", description="rotated values of a head: cosines, then sines, of half as many")
slots = Axis(name="slots", description="tokens of the KV cache's pool")
ring = Axis(
    name="ring", description="places for index keys that wait for their block: 8 a request, sglang's own 4"
)
index_slots = Axis(name="index_slots", description="blocks of the index's pool")
ratio = Axis(name="ratio", description="tokens a block")
one = Axis(name="one", description="1")


PROJECTIONS: dict[str, Tensor | Scalar] = {
    "hidden_states": Tensor(shape=(m, n), dtypes=BF16, description="a row a token"),
    "qkv_proj_weight": Tensor(
        shape=(qkv, n), dtypes=FP8, description="qkv_proj.weight.T, in aiter's shuffle_weight(16, 16)"
    ),
    "qkv_proj_weight_scale": Tensor(shape=(qkv, one), dtypes=F32, description="qkv_proj.weight_scale"),
    "index_qk_proj_weight": Tensor(
        shape=(iqk, n), dtypes=FP8, description="index_qk_proj.weight.T, shuffled so"
    ),
    "index_qk_proj_weight_scale": Tensor(
        shape=(iqk, one), dtypes=F32, description="index_qk_proj.weight_scale"
    ),
    "q_norm_weight": Tensor(shape=(d,), dtypes=BF16, description="q_norm.weight"),
    "k_norm_weight": Tensor(shape=(d,), dtypes=BF16, description="k_norm.weight"),
    "index_q_norm_weight": Tensor(shape=(e,), dtypes=BF16, description="indexer.q_layernorm.weight"),
}
ROTATION: dict[str, Tensor | Scalar] = {
    "eps": Scalar(type=float, description="variance_epsilon of each of the four"),
    "positions": Tensor(shape=(axes, m), dtypes=I64, description="the rows' rotary positions"),
    "cos_sin_cache": Tensor(shape=(places, rotary), dtypes=F32, description="the rotary table"),
}


class Qwen38QsaPrepare(Operator):
    """What a Qwen3.8-Flash-Next sparse attention layer makes of its input in a step of speculative verify:
    the queries, the gate and the index's queries, and the keys and values it writes to its caches.
    """

    name = "sglang.qwen38_qsa_prepare@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "query, gate, index_query = the first part of the self_attention of sglang's"
            " Qwen4ExpAttentionDecoderLayer in a verify graph, its caches written: qkv_proj and index_qk_proj"
            " are Quark's FP8 linears of hidden_states, quantized to FP8 per row. qkv_proj gives a row's h"
            " heads of d query and d gate values each, its kv keys and its kv values. query and key are"
            " RMS-normalized (weight + 1) and rotated on their first rotary values by the row's positions"
            " (NeoX, interleaved mRoPE); key and value are written at cache_locations. index_qk_proj gives ih"
            " query heads, normalized and rotated the same way, and one index key, written as it is at"
            " index_ring_slots with its positions; then the index key of the block a row completes, the mean"
            " of the block's ratio keys at index_group_slots, normalized, rotated by its first token's"
            " positions, is written at index_write_slots. Slot 0 of each cache is nobody's: a row that writes"
            " there (one a graph is padded with, or one that completes no block) writes nothing that is read"
        ),
        inputs={
            **PROJECTIONS,
            "index_k_norm_weight": Tensor(shape=(e,), dtypes=BF16, description="indexer.k_layernorm.weight"),
            **ROTATION,
            "cache_locations": Tensor(shape=(m,), dtypes=I64, description="out_cache_loc"),
            "key_cache": Tensor(
                shape=(slots, kv, d),
                dtypes=FP8 + BF16,
                description="the layer's, FP8 without a scale",
                mutable=True,
            ),
            "value_cache": Tensor(
                shape=(slots, kv, d), dtypes=FP8 + BF16, description="of the keys' dtype", mutable=True
            ),
            "index_ring_slots": Tensor(shape=(m,), dtypes=I64, description="pending_ring_slots"),
            "index_ring": Tensor(
                shape=(ring, ikv, e), dtypes=BF16, description="the pool's key_state_buffer", mutable=True
            ),
            "index_ring_positions": Tensor(
                shape=(ring, axes), dtypes=I64, description="qsa_rope_position_buffer", mutable=True
            ),
            "index_group_slots": Tensor(
                shape=(m, ratio), dtypes=I32, description="graph_ring_group_locs, a block's first token first"
            ),
            "index_write_slots": Tensor(shape=(m,), dtypes=I32, description="graph_write_locs"),
            "index_keys": Tensor(
                shape=(index_slots, ikv, e), dtypes=BF16, description="the layer's index keys", mutable=True
            ),
        },
        outputs={
            "query": Tensor(shape=(m, h, d), dtypes=BF16, description="normalized and rotated", mutable=True),
            "gate": Tensor(shape=(m, h, d), dtypes=BF16, description="as projected", mutable=True),
            "index_query": Tensor(
                shape=(m, ih, e), dtypes=BF16, description="normalized and rotated", mutable=True
            ),
        },
    )

    reference = Qwen38QsaPrepareReference
    baseline = Qwen38QsaPrepareBaseline
    initializer = Qwen38QsaPrepareInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the projections give whole heads, and the caches are of one dtype."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return (
            call["key_cache"].dtype == call["value_cache"].dtype
            and sizes["ikv"] == 1
            and _gives_whole_heads(sizes, sizes["kv"])
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        made = _made(cls.axis_sizes(call), call["key_cache"].shape[1])
        return {name: made[name] for name in cls.definition.outputs}


class Qwen38QsaPreparePrefill(Operator):
    """What the layer makes of its input in a prefill step, where its caches are written elsewhere: sglang
    does it between the graphs of the step, at the slots of the batch that runs.
    """

    name = "sglang.qwen38_qsa_prepare_prefill@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "query, gate, index_query, key, value, index_key = the first part of the self_attention of"
            " sglang's Qwen4ExpAttentionDecoderLayer in a prefill step, as sglang.qwen38_qsa_prepare has it"
            " but for the writes to the caches: what they would write is returned, key normalized and"
            " rotated, value and index_key as projected"
        ),
        inputs={
            **PROJECTIONS,
            **ROTATION,
            "kv_heads": Scalar(type=int, description="the KV heads qkv_proj gives"),
        },
        outputs={
            "query": Tensor(shape=(m, h, d), dtypes=BF16, description="normalized and rotated", mutable=True),
            "gate": Tensor(shape=(m, h, d), dtypes=BF16, description="as projected", mutable=True),
            "index_query": Tensor(
                shape=(m, ih, e), dtypes=BF16, description="normalized and rotated", mutable=True
            ),
            "key": Tensor(shape=(m, kv, d), dtypes=BF16, description="normalized and rotated", mutable=True),
            "value": Tensor(shape=(m, kv, d), dtypes=BF16, description="as projected", mutable=True),
            "index_key": Tensor(shape=(m, ikv, e), dtypes=BF16, description="as projected", mutable=True),
        },
    )

    reference = Qwen38QsaPreparePrefillReference
    baseline = Qwen38QsaPreparePrefillBaseline
    initializer = Qwen38QsaPreparePrefillInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the projections give whole heads."""
        return super().supports(call) and _gives_whole_heads(cls.axis_sizes(call), call["kv_heads"])

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        made = _made(cls.axis_sizes(call), call["kv_heads"])
        return {name: made[name] for name in cls.definition.outputs}


def _gives_whole_heads(sizes: dict[str, int], kv_heads: int) -> bool:
    return (
        sizes["axes"] == 3
        and sizes["one"] == 1
        and sizes["qkv"] % (2 * sizes["d"]) == 0
        and sizes["qkv"] > 2 * kv_heads * sizes["d"] > 0
        and sizes["iqk"] % sizes["e"] == 0
        and sizes["iqk"] > sizes["e"]
    )


def _made(sizes: dict[str, int], kv_heads: int) -> dict[str, torch.Tensor]:
    """What the projections give, by an output's name, as meta tensors."""
    m, d, e = sizes["m"], sizes["d"], sizes["e"]
    heads = {
        "query": (sizes["qkv"] // d // 2 - kv_heads, d),
        "gate": (sizes["qkv"] // d // 2 - kv_heads, d),
        "index_query": (sizes["iqk"] // e - 1, e),
        "key": (kv_heads, d),
        "value": (kv_heads, d),
        "index_key": (1, e),
    }
    return {
        name: torch.empty((m, *head), dtype=torch.bfloat16, device="meta") for name, head in heads.items()
    }
