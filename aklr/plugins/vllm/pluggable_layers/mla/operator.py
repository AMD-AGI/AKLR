# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The forward of vLLM's MultiHeadLatentAttentionWrapper (vllm/model_executor/layers/mla.py) for a dense,
unquantized, single-GPU decode step, as DeepseekV2MLAAttention builds it for DeepSeek-V2-Lite and
GLM-4.7-Flash.
"""

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.pluggable_layers.mla.baseline import MultiHeadLatentAttentionBaseline
from aklr.plugins.vllm.pluggable_layers.mla.initializer import MultiHeadLatentAttentionInitializer
from aklr.plugins.vllm.pluggable_layers.mla.reference import MultiHeadLatentAttentionReference

BF16 = (torch.bfloat16,)
BF16_FP32 = (torch.bfloat16, torch.float32)
INT32 = (torch.int32,)
INT64 = (torch.int64,)
# The rotary embeddings DeepseekV2MLAAttention builds: deepseek_yarn, and the default
ROTARY_CLASSES = ("DeepseekScalingRotaryEmbedding", "RotaryEmbedding")

tokens = Axis(name="tokens", description="the step's tokens: a decode token of a request each")
hidden = Axis(name="hidden", description="hidden_size")
a_rows = Axis(
    name="a_rows",
    description="rows of the down projection: q_lora_rank + kv_lora_rank + qk_rope_head_dim with a q LoRA,"
    " else kv_lora_rank + qk_rope_head_dim",
)
q_lora = Axis(name="q_lora", description="q_lora_rank")
q_in = Axis(name="q_in", description="features into the query projection: q_lora_rank, else hidden_size")
q_rows = Axis(name="q_rows", description="num_heads * (qk_nope_head_dim + qk_rope_head_dim)")
kv_lora = Axis(name="kv_lora", description="kv_lora_rank")
kv_b_rows = Axis(name="kv_b_rows", description="num_heads * (qk_nope_head_dim + v_head_dim)")
o_in = Axis(name="o_in", description="num_heads * v_head_dim")
cache_positions = Axis(name="cache_positions", description="rows of the rotary table: the positions it holds")
rope = Axis(name="rope", description="qk_rope_head_dim: a cos, then a sin, for each rotated pair")
blocks = Axis(name="blocks", description="blocks of the KV cache")
block_slots = Axis(name="block_slots", description="tokens a block of the KV cache holds: the block size")
latent = Axis(name="latent", description="kv_lora_rank + qk_rope_head_dim: a cached token's latent and key")
max_blocks = Axis(name="max_blocks", description="width of the block table")


class MultiHeadLatentAttention(Operator):
    """vLLM's MultiHeadLatentAttentionWrapper.forward for a decode step of dense MLA on one GPU."""

    name = "vllm.multi_head_latent_attention@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "output: the forward of vLLM's MultiHeadLatentAttentionWrapper on a decode step, a token a"
            " request. With a q LoRA, a_weight is fused_qkv_a_proj's and the first q_lora_rank columns of"
            " hidden_states @ a_weight.T, RMS-normed by q_a_norm_weight, enter the query projection; else"
            " a_weight is kv_a_proj_with_mqa's and hidden_states enter it. The last kv_lora_rank +"
            " qk_rope_head_dim columns are the latent, RMS-normed by kv_a_norm_weight, and the key's"
            " rotary part. The query's last qk_rope_head_dim channels of each head and the key's rotary"
            " part are rotated by cos_sin_cache[positions], NeoX-style or GPT-J-style. The normed latent"
            " and the rotated key are written at slot_mapping into kv_cache, a slot is block_table entry"
            " * block_slots + offset, and each token attends the seq_lens cached tokens of its row of"
            " block_table: keys kv_b_weight's first qk_nope_head_dim rows of each head times the latent,"
            " plus the rotary part, values its last v_head_dim rows times the latent, scores times scale,"
            " softmax. The heads' outputs pass o_weight. positions and hidden_states are forward's"
            " arguments, with llama_4_scaling None and skip_o_proj False; the weights, scale, eps and"
            " rotary table what the layer holds; kv_cache the attention's, and slot_mapping, block_table"
            " and seq_lens the step's forward context for the layer. Left to vLLM: prefill, mixed and"
            " speculative steps, padding rows, quantized weights or cache, tensor, decode or prefill"
            " context parallelism, a sparse indexer, a gate, other rotary embeddings, compiled calls"
        ),
        inputs={
            "positions": Tensor(shape=(tokens,), dtypes=INT64, description="each token's position"),
            "hidden_states": Tensor(shape=(tokens, hidden), dtypes=BF16, description="the layer's input"),
            "a_weight": Tensor(
                shape=(a_rows, hidden),
                dtypes=BF16,
                description="fused_qkv_a_proj.weight with a q LoRA, else kv_a_proj_with_mqa.weight",
            ),
            "q_weight": Tensor(
                shape=(q_rows, q_in),
                dtypes=BF16,
                description="q_b_proj.weight with a q LoRA, else q_proj.weight",
            ),
            "kv_a_norm_weight": Tensor(shape=(kv_lora,), dtypes=BF16, description="kv_a_layernorm.weight"),
            "kv_b_weight": Tensor(shape=(kv_b_rows, kv_lora), dtypes=BF16, description="kv_b_proj.weight"),
            "o_weight": Tensor(shape=(hidden, o_in), dtypes=BF16, description="o_proj.weight"),
            "cos_sin_cache": Tensor(
                shape=(cache_positions, rope),
                dtypes=BF16_FP32,
                description="rotary_emb.cos_sin_cache: at each position, cos of each rotated pair, then sin",
            ),
            "kv_cache": Tensor(
                shape=(blocks, block_slots, latent),
                dtypes=BF16,
                description="mla_attn.kv_cache: each cached token's normed latent, then its rotated key; the"
                " step's tokens are written at their slots, the rest kept",
                mutable=True,
            ),
            "slot_mapping": Tensor(
                shape=(tokens,), dtypes=INT64, description="the forward context's slot of each token"
            ),
            "block_table": Tensor(
                shape=(tokens, max_blocks), dtypes=INT32, description="the decode metadata's block table"
            ),
            "seq_lens": Tensor(
                shape=(tokens,),
                dtypes=INT32,
                description="the decode metadata's cached tokens of each request, its own token the last",
            ),
            "num_heads": Scalar(type=int, description="num_heads: the heads of this GPU"),
            "qk_nope_head_dim": Scalar(type=int, description="qk_nope_head_dim"),
            "qk_rope_head_dim": Scalar(type=int, description="qk_rope_head_dim"),
            "v_head_dim": Scalar(type=int, description="v_head_dim"),
            "scale": Scalar(type=float, description="mla_attn.impl.scale: the scale of the scores"),
            "eps": Scalar(type=float, description="the variance_epsilon of both RMS norms"),
            "is_neox_style": Scalar(type=bool, description="rotary_emb.is_neox_style"),
            "rotary_class": Scalar(
                type=str,
                values=ROTARY_CLASSES,
                description="the vLLM class of rotary_emb, which computes the rotation in its own precision",
            ),
            "q_a_norm_weight": Tensor(
                shape=(q_lora,),
                dtypes=BF16,
                description="q_a_layernorm.weight; None without a q LoRA",
                optional=True,
            ),
        },
        outputs={
            "output": Tensor(shape=(tokens, hidden), dtypes=BF16, description="o_proj's output", mutable=True)
        },
    )

    reference = MultiHeadLatentAttentionReference
    baseline = MultiHeadLatentAttentionBaseline
    initializer = MultiHeadLatentAttentionInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the sizes agree with the scalars: the down projection's rows, the query's
        input, the heads of each projection, and the cache's latent.
        """
        if not super().supports(call):
            return False
        heads, nope, rotary, v = (
            call["num_heads"],
            call["qk_nope_head_dim"],
            call["qk_rope_head_dim"],
            call["v_head_dim"],
        )
        kv_lora_rank = call["kv_a_norm_weight"].shape[0]
        q_norm = call["q_a_norm_weight"]
        q_lora_rank = 0 if q_norm is None else q_norm.shape[0]
        q_input = call["hidden_states"].shape[1] if q_norm is None else q_lora_rank
        return (
            call["a_weight"].shape[0] == q_lora_rank + kv_lora_rank + rotary
            and call["q_weight"].shape == (heads * (nope + rotary), q_input)
            and call["kv_b_weight"].shape[0] == heads * (nope + v)
            and call["o_weight"].shape[1] == heads * v
            and call["cos_sin_cache"].shape[1] == rotary
            and call["kv_cache"].shape[2] == kv_lora_rank + rotary
        )
