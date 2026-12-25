# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.models.glm53.dsa.layout import BLOCK, FP8, INDEX_DIM, PAGE, ROPE
from aklr.plugins.sglang.models.glm53.dsa.prepare.baseline import (
    Glm53DsaPrepareIndexPrefillBaseline,
    Glm53DsaPrepareIndexVerifyBaseline,
    Glm53DsaPreparePrefillBaseline,
    Glm53DsaPrepareVerifyBaseline,
)
from aklr.plugins.sglang.models.glm53.dsa.prepare.initializer import Glm53DsaPrepareInitializer
from aklr.plugins.sglang.models.glm53.dsa.prepare.reference import (
    Glm53DsaPrepareIndexReference,
    Glm53DsaPrepareReference,
)

BF16 = (torch.bfloat16,)
F32 = (torch.float32,)
I64 = (torch.int64,)

rows = Axis(name="rows", description="tokens of the step, those of a request one after another")
n = Axis(name="n", description="hidden size")
n_blocks = Axis(name="n_blocks", description="128-blocks of n")
qkv_a = Axis(name="qkv_a", description="outputs of qkv_a_proj: q_lora, latent and 2 * pairs together")
qkv_a_blocks = Axis(name="qkv_a_blocks", description="128-blocks of qkv_a, the last one half as large")
q_lora = Axis(name="q_lora", description="q_lora_rank")
q_lora_blocks = Axis(name="q_lora_blocks", description="128-blocks of q_lora")
q_b = Axis(name="q_b", description="outputs of q_b_proj: nope and 2 * pairs together, for each head")
q_b_blocks = Axis(name="q_b_blocks", description="128-blocks of q_b")
heads = Axis(name="heads", description="query heads on this GPU: 8, 16 or 64 of the 64")
nope = Axis(name="nope", description="values of a head that are not rotated")
latent = Axis(name="latent", description="kv_lora_rank")
pairs = Axis(name="pairs", description="pairs of values that are rotated")
d_kv = Axis(name="d_kv", description="values of a query head and of a KV entry: latent, then 2 * pairs")
positions_held = Axis(name="positions_held", description="positions of the rotary tables")
slots = Axis(name="slots", description="entries of the KV cache")
one = Axis(name="one", description="1")
index_heads = Axis(name="index_heads", description="query heads of the index")
index_dim = Axis(name="index_dim", description="values of an index query and of an index key: 128")
wq_b = Axis(name="wq_b", description="outputs of wq_b: index_heads * index_dim")
wq_b_blocks = Axis(name="wq_b_blocks", description="128-blocks of wq_b")
index_pages = Axis(name="index_pages", description="pages of the index cache")
page_bytes = Axis(name="page_bytes", description="bytes of a page of 64 index keys: 64 * (index_dim + 4)")


def _fp8_linear(
    name: str, outputs: Axis, output_blocks: Axis, inputs: Axis, input_blocks: Axis
) -> dict[str, Tensor | Scalar]:
    return {
        f"{name}_weight": Tensor(
            shape=(outputs, inputs),
            dtypes=(FP8,),
            description="FP8 codes in 16 x 16 tiles, as aiter's shuffle_weight leaves them, and marked so",
        ),
        f"{name}_weight_scale_inv": Tensor(
            shape=(output_blocks, input_blocks),
            dtypes=F32,
            description="a 128 x 128 block's values over its codes",
        ),
    }


QUERY_INPUTS: dict[str, Tensor | Scalar] = {
    "hidden_states": Tensor(shape=(rows, n), dtypes=BF16, description="normalized, not quantized"),
    **_fp8_linear("qkv_a_proj", qkv_a, qkv_a_blocks, n, n_blocks),
    "q_a_layernorm_weight": Tensor(shape=(q_lora,), dtypes=BF16, description="of q_lora's RMSNorm"),
    "kv_a_layernorm_weight": Tensor(shape=(latent,), dtypes=BF16, description="of the latent's RMSNorm"),
    "rms_norm_eps": Scalar(type=float, description="variance_epsilon of both"),
    **_fp8_linear("q_b_proj", q_b, q_b_blocks, q_lora, q_lora_blocks),
    "w_kc": Tensor(
        shape=(heads, nope, latent),
        dtypes=(FP8,),
        description="as sglang holds it: a view of memory laid out [heads, latent, nope]",
    ),
    "w_scale": Tensor(shape=(), dtypes=F32, description="w_kc's values over its codes"),
    "positions": Tensor(shape=(rows,), dtypes=I64, description="each row's place in its context"),
    "cos_cache": Tensor(shape=(positions_held, one, one, pairs), dtypes=BF16, description="rotary cosines"),
    "sin_cache": Tensor(shape=(positions_held, one, one, pairs), dtypes=BF16, description="rotary sines"),
    "out_cache_loc": Tensor(shape=(rows,), dtypes=I64, description="the slot each row writes"),
    "kv_cache": Tensor(
        shape=(slots, one, d_kv), dtypes=(FP8,), description="the layer's; it has no scale", mutable=True
    ),
}
INDEX_INPUTS: dict[str, Tensor | Scalar] = {
    **_fp8_linear("wq_b", wq_b, wq_b_blocks, q_lora, q_lora_blocks),
    **_fp8_linear("wk", index_dim, one, n, n_blocks),
    "weights_proj_weight": Tensor(shape=(index_heads, n), dtypes=BF16, description="makes the gates"),
    "k_norm_weight": Tensor(shape=(index_dim,), dtypes=BF16, description="of the keys' LayerNorm"),
    "k_norm_bias": Tensor(shape=(index_dim,), dtypes=BF16, description="of the keys' LayerNorm"),
    "k_norm_eps": Scalar(type=float, description="k_norm.variance_epsilon"),
    "index_k_cache": Tensor(
        shape=(index_pages, page_bytes),
        dtypes=(torch.uint8,),
        description=(
            "the layer's index cache. A page has the FP8 values of its 64 keys in 16 x 16 tiles [key // 16,"
            " value // 16, key % 16, value % 16], then their fp32 scales"
        ),
        mutable=True,
    ),
}
QUERY_OUTPUTS = {
    "query": Tensor(
        shape=(rows, heads, d_kv),
        dtypes=(FP8,),
        description="what w_kc makes, then the rotated values; it has no scale",
        mutable=True,
    )
}
INDEX_OUTPUTS = {
    "index_query": Tensor(
        shape=(rows, index_heads, index_dim), dtypes=(FP8,), description="without its scales", mutable=True
    ),
    "index_gates": Tensor(
        shape=(rows, index_heads),
        dtypes=F32,
        description="a head's weight times the scale of its query",
        mutable=True,
    ),
}

QUERY = (
    "qkv_a_proj makes of a row its q_lora, its latent and the key's values to rotate; q_lora and latent are"
    " RMS-normalized. latent and the rotated values are the row's KV entry, which is written to kv_cache at"
    " out_cache_loc. q_b_proj makes of q_lora the heads' values. query is a head's first values @ w_kc[head]"
    " * w_scale, then its other values, rotated. A rotation turns each pair (2i, 2i + 1) by angle i of the"
    " row's position. The FP8 linears and w_kc take their input in FP8, 128 values of a row at a scale of"
    " their own; a linear's output is rounded to bf16. The rows that pad a CUDA graph write slot 0, which"
    " nobody reads"
)
INDEX = (
    "wq_b makes of q_lora the index's queries, and wk of hidden_states the row's index key, which k_norm"
    " normalizes. Both are rotated on their first 2 * pairs values, go through a Hadamard transform times"
    " index_dim ** -0.5, and are quantized to FP8 at a scale of their own: the least power of two that brings"
    " their largest magnitude to 448 or below. Each step before that is rounded to bf16. The key and its"
    " scale are written to index_k_cache at out_cache_loc. index_gates is weights_proj_weight @ hidden_states"
    " times (index_heads * index_dim) ** -0.5 times the query's scale. A query at twice the scale with half"
    " the gate is the same query"
)
PREPARE = Definition(
    description=(
        "query = sglang's DeepseekV2AttentionMLA on gfx950 from the layer's input to the attention's queries,"
        f" with kv_cache written. {QUERY}"
    ),
    inputs=QUERY_INPUTS,
    outputs=QUERY_OUTPUTS,
)
PREPARE_INDEX = Definition(
    description=(
        "query, index_query, index_gates = sglang's DeepseekV2AttentionMLA on gfx950 from the layer's input"
        " to the attention's queries, and its Indexer up to the scores, with kv_cache and index_k_cache"
        " written."
        f" {QUERY}. {INDEX}"
    ),
    inputs=QUERY_INPUTS | INDEX_INPUTS,
    outputs=QUERY_OUTPUTS | INDEX_OUTPUTS,
)


class _Prepare(Operator):
    requires = {"sglang": "==1.0.0"}
    reference = Glm53DsaPrepareReference
    initializer = Glm53DsaPrepareInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the weights are held as sglang holds them, and the sizes fit one another."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        weights = [call[name] for name in call if f"{name}_scale_inv" in call]
        return (
            all(getattr(weight, "is_shuffled", False) is True for weight in weights)
            and call["w_kc"].transpose(1, 2).is_contiguous()
            and all(
                blocks == -(-sizes[name.removesuffix("_blocks")] // BLOCK)
                for name, blocks in sizes.items()
                if name.endswith("_blocks")
            )
            and sizes["one"] == 1
            and sizes["pairs"] * 2 == ROPE
            and sizes["qkv_a"] == sizes["q_lora"] + sizes["latent"] + ROPE
            and sizes["q_b"] == sizes["heads"] * (sizes["nope"] + ROPE)
            and sizes["d_kv"] == sizes["latent"] + ROPE
        )


class _PrepareIndex(_Prepare):
    reference = Glm53DsaPrepareIndexReference

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As _Prepare's, of the index's sizes too."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        return (
            sizes["index_dim"] == INDEX_DIM
            and sizes["wq_b"] == sizes["index_heads"] * INDEX_DIM
            and sizes["page_bytes"] == PAGE * (INDEX_DIM + 4)
        )


class Glm53DsaPrepareVerify(_Prepare):
    """What a layer of GLM-5.3's sparse attention makes of its input in verify and decode, if it attends the
    KV entries that an earlier layer selected: its queries and its KV entries.
    """

    name = "sglang.glm53_dsa_prepare_verify@1"
    definition = PREPARE
    baseline = Glm53DsaPrepareVerifyBaseline


class Glm53DsaPrepareIndexVerify(_PrepareIndex):
    """As Glm53DsaPrepareVerify, in a layer that selects KV entries itself: also its index's queries, gates
    and keys.
    """

    name = "sglang.glm53_dsa_prepare_index_verify@1"
    definition = PREPARE_INDEX
    baseline = Glm53DsaPrepareIndexVerifyBaseline


class Glm53DsaPreparePrefill(_Prepare):
    """As Glm53DsaPrepareVerify, in a prefill."""

    name = "sglang.glm53_dsa_prepare_prefill@1"
    definition = PREPARE
    baseline = Glm53DsaPreparePrefillBaseline


class Glm53DsaPrepareIndexPrefill(_PrepareIndex):
    """As Glm53DsaPrepareIndexVerify, in a prefill."""

    name = "sglang.glm53_dsa_prepare_index_prefill@1"
    definition = PREPARE_INDEX
    baseline = Glm53DsaPrepareIndexPrefillBaseline
