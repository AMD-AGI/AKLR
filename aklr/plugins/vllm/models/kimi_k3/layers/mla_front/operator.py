# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.vllm.models.kimi_k3.layers.mla_front.baseline import (
    KimiK3DSAFrontBaseline,
    KimiK3MLAFrontBaseline,
)
from aklr.plugins.vllm.models.kimi_k3.layers.mla_front.initializer import KimiK3MLAFrontInitializer
from aklr.plugins.vllm.models.kimi_k3.layers.mla_front.reference import (
    KimiK3DSAFrontReference,
    KimiK3MLAFrontReference,
)
from aklr.plugins.vllm.models.kimi_k3.layout import is_dense

m = Axis(name="m", description="tokens")
h = Axis(name="h", description="hidden size")
b = Axis(name="b", description="blocks the residual has room for")
q_latent = Axis(name="q_latent", description="q_lora_rank")
latent = Axis(name="latent", description="kv_lora_rank")
projected = Axis(name="projected", description="the columns fused_qkv_a_proj computes")
q_columns = Axis(name="q_columns", description="the columns q_b_proj computes: nope + rope a head")
owned = Axis(name="owned", description="attention heads of a rank")
nope = Axis(name="nope", description="a head's width without its rotary part")
columns = Axis(name="columns", description="the values of this rank's heads")
every = Axis(name="every", description="heads of the query: query_heads")
width = Axis(name="width", description="a head of the query: latent + rope")
rope = Axis(name="rope", description="a head's rotary part")


class KimiK3MLAFront(DistOperator):
    """An MLA layer of Kimi-K3 under context parallel decode, up to what its attention reads."""

    name = "vllm.kimi_k3_mla_front@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "p = prefix + delta rounded to bf16, which prefix then holds; with write_block, blocks[:,"
            " num_blocks] holds p too. A row r of blocks[:, :num_blocks] and p scores sum(r *"
            " res_norm_weight * res_qk_weight) * rsqrt(mean(r ** 2) + eps), and mix is the rows"
            " weighted by the softmax of their scores. x = mix * rsqrt(mean(mix ** 2) + eps) *"
            " input_norm_weight, in float32 up to its rounding to bf16. x @ qkv_weight.T is rounded to"
            " bf16: q_c = its first q_latent columns, normed as x is but by q_norm_weight; kv = the"
            " next latent columns, normed by kv_norm_weight; k_pe = the next rope columns. y = q_c @"
            " q_b_weight.T, nope then rope columns for each of this rank's heads, and a head's query"
            " is y's nope columns @ w_uk[head].T, then y's rope columns. Each product and each norm is"
            " rounded to bf16. gate = the last columns. query[:, i] is the query of head i % (owned *"
            " ranks) of the group, rank r's from r * owned on, each value clamped to +-448 and cast to"
            " e4m3. This is vLLM's attn_res, then its KimiK3MultiHeadLatentAttentionWrapper.forward up"
            " to its attention's forward_mqa (vllm/models/kimi_k3/amd/mla.py)"
        ),
        inputs={
            "prefix": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the sum of this block's layer outputs",
                mutable=True,
            ),
            "delta": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the layer output prefix does not have yet",
            ),
            "blocks": Tensor(
                shape=(m, b, h),
                dtypes=(torch.bfloat16,),
                description="the sums of the blocks before",
                mutable=True,
            ),
            "res_norm_weight": Tensor(
                shape=(h,),
                dtypes=(torch.bfloat16,),
                description="self_attention_res_norm.weight: the score norm's",
            ),
            "res_qk_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="self_attention_res_proj's one row"
            ),
            "input_norm_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="input_layernorm.weight"
            ),
            "qkv_weight": Tensor(
                shape=(projected, h), dtypes=(torch.bfloat16,), description="fused_qkv_a_proj.weight"
            ),
            "q_norm_weight": Tensor(
                shape=(q_latent,), dtypes=(torch.bfloat16,), description="q_a_layernorm.weight"
            ),
            "kv_norm_weight": Tensor(
                shape=(latent,), dtypes=(torch.bfloat16,), description="kv_a_layernorm.weight"
            ),
            "q_b_weight": Tensor(
                shape=(q_columns, q_latent), dtypes=(torch.bfloat16,), description="q_b_proj.weight"
            ),
            "w_uk": Tensor(
                shape=(owned, latent, nope),
                dtypes=(torch.bfloat16,),
                description="MLAAttention's W_UK_T, its last two dimensions swapped",
            ),
            "num_blocks": Scalar(type=int, description="the blocks written so far"),
            "write_block": Scalar(type=bool, description="whether p is written as a block"),
            "eps": Scalar(type=float, description="the variance_epsilon of all four norms"),
            "query_heads": Scalar(
                type=int, description="heads of the query, those the attention's kernel reads"
            ),
        },
        outputs={
            "query": Tensor(
                shape=(m, every, width),
                dtypes=(torch.float8_e4m3fn,),
                description="every head's query",
                mutable=True,
            ),
            "kv": Tensor(
                shape=(m, latent),
                dtypes=(torch.bfloat16,),
                description="what the KV cache takes",
                mutable=True,
            ),
            "k_pe": Tensor(
                shape=(m, rope), dtypes=(torch.bfloat16,), description="its rotary part", mutable=True
            ),
            "gate": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16,),
                description="the output gate before its sigmoid",
                mutable=True,
            ),
        },
    )

    reference = KimiK3MLAFrontReference
    baseline = KimiK3MLAFrontBaseline
    initializer = KimiK3MLAFrontInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        projected_columns = len(call["qkv_weight"])
        rope_columns = _rope(call)
        gate = projected_columns - len(call["q_norm_weight"]) - len(call["kv_norm_weight"]) - rope_columns
        return _rows(call, torch.float8_e4m3fn, gate)

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether blocks has room for the blocks read and written, and the tensors are contiguous."""
        return super().supports(call) and _has_room(call) and is_dense(call, blocks=2)


class KimiK3DSAFront(DistOperator):
    """A DSA layer of Kimi-K3.1 under context parallel decode."""

    name = "vllm.kimi_k3_dsa_front@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "p = prefix + delta rounded to bf16, which prefix then holds; with write_block, blocks[:,"
            " num_blocks] holds p too. A row r of blocks[:, :num_blocks] and p scores sum(r *"
            " res_norm_weight * res_qk_weight) * rsqrt(mean(r ** 2) + eps), and mix is the rows"
            " weighted by the softmax of their scores. x = mix * rsqrt(mean(mix ** 2) + eps) *"
            " input_norm_weight, in float32 up to its rounding to bf16. x @ qkv_weight.T is rounded to"
            " bf16: q_c = its first q_latent columns, normed as x is but by q_norm_weight; kv = the"
            " next latent columns, normed by kv_norm_weight; k_pe = the next rope columns. y = q_c @"
            " q_b_weight.T, nope then rope columns for each of this rank's heads, and a head's query"
            " is y's nope columns @ w_uk[head].T, then y's rope columns. Each product and each norm is"
            " rounded to bf16. gate = x @ gate_weight.T, rounded to bf16. query[:, i] is the query of"
            " head i % (owned * ranks) of the group, rank r's from r * owned on. This is vLLM's"
            " attn_res, then its MultiHeadLatentAttentionWrapper.forward up to its attention's"
            " forward_mqa, without the indexer (vllm/model_executor/layers/mla.py)"
        ),
        inputs={
            "prefix": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the sum of this block's layer outputs",
                mutable=True,
            ),
            "delta": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the layer output prefix does not have yet",
            ),
            "blocks": Tensor(
                shape=(m, b, h),
                dtypes=(torch.bfloat16,),
                description="the sums of the blocks before",
                mutable=True,
            ),
            "res_norm_weight": Tensor(
                shape=(h,),
                dtypes=(torch.bfloat16,),
                description="self_attention_res_norm.weight: the score norm's",
            ),
            "res_qk_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="self_attention_res_proj's one row"
            ),
            "input_norm_weight": Tensor(
                shape=(h,), dtypes=(torch.bfloat16,), description="input_layernorm.weight"
            ),
            "qkv_weight": Tensor(
                shape=(projected, h), dtypes=(torch.bfloat16,), description="fused_qkv_a_proj.weight"
            ),
            "q_norm_weight": Tensor(
                shape=(q_latent,), dtypes=(torch.bfloat16,), description="q_a_layernorm.weight"
            ),
            "kv_norm_weight": Tensor(
                shape=(latent,), dtypes=(torch.bfloat16,), description="kv_a_layernorm.weight"
            ),
            "q_b_weight": Tensor(
                shape=(q_columns, q_latent), dtypes=(torch.bfloat16,), description="q_b_proj.weight"
            ),
            "w_uk": Tensor(
                shape=(owned, latent, nope),
                dtypes=(torch.bfloat16,),
                description="MLAAttention's W_UK_T, its last two dimensions swapped",
            ),
            "num_blocks": Scalar(type=int, description="the blocks written so far"),
            "write_block": Scalar(type=bool, description="whether p is written as a block"),
            "eps": Scalar(type=float, description="the variance_epsilon of all four norms"),
            "query_heads": Scalar(
                type=int, description="heads of the query, those the attention's kernel reads"
            ),
            "gate_weight": Tensor(shape=(columns, h), dtypes=(torch.bfloat16,), description="g_proj.weight"),
        },
        outputs={
            "query": Tensor(
                shape=(m, every, width),
                dtypes=(torch.bfloat16,),
                description="every head's query",
                mutable=True,
            ),
            "kv": Tensor(
                shape=(m, latent),
                dtypes=(torch.bfloat16,),
                description="what the KV cache takes",
                mutable=True,
            ),
            "k_pe": Tensor(
                shape=(m, rope), dtypes=(torch.bfloat16,), description="its rotary part", mutable=True
            ),
            "gate": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16,),
                description="the output gate before its sigmoid",
                mutable=True,
            ),
            "q_c": Tensor(
                shape=(m, q_latent), dtypes=(torch.bfloat16,), description="for the indexer", mutable=True
            ),
            "x": Tensor(shape=(m, h), dtypes=(torch.bfloat16,), description="for the indexer", mutable=True),
        },
    )

    reference = KimiK3DSAFrontReference
    baseline = KimiK3DSAFrontBaseline
    initializer = KimiK3MLAFrontInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows = len(call["prefix"])
        return _rows(call, torch.bfloat16, len(call["gate_weight"])) | {
            name: torch.empty((rows, size), dtype=torch.bfloat16, device="meta")
            for name, size in (("q_c", len(call["q_norm_weight"])), ("x", call["prefix"].shape[1]))
        }

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether blocks has room for the blocks read and written, and the tensors are contiguous."""
        return super().supports(call) and _has_room(call) and is_dense(call, blocks=2)


def _rope(call: dict[str, Any]) -> int:
    heads, _, head_nope = call["w_uk"].shape
    return int(len(call["q_b_weight"]) // heads - head_nope)


def _rows(call: dict[str, Any], query_dtype: torch.dtype, gate: int) -> dict[str, torch.Tensor]:
    rows, kv, rope_columns = len(call["prefix"]), len(call["kv_norm_weight"]), _rope(call)
    shapes: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        "query": ((rows, call["query_heads"], kv + rope_columns), query_dtype),
        "kv": ((rows, kv), torch.bfloat16),
        "k_pe": ((rows, rope_columns), torch.bfloat16),
        "gate": ((rows, gate), torch.bfloat16),
    }
    return {name: torch.empty(shape, dtype=dtype, device="meta") for name, (shape, dtype) in shapes.items()}


def _has_room(call: dict[str, Any]) -> bool:
    return bool(0 <= call["num_blocks"] <= call["blocks"].shape[1] - call["write_block"])
