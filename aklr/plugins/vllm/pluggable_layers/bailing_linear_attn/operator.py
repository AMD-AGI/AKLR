# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.pluggable_layers.bailing_linear_attn.baseline import (
    BailingLinearAttentionDecodeBaseline,
)
from aklr.plugins.vllm.pluggable_layers.bailing_linear_attn.initializer import (
    BailingLinearAttentionDecodeInitializer,
)
from aklr.plugins.vllm.pluggable_layers.bailing_linear_attn.reference import (
    BailingLinearAttentionDecodeReference,
)

tokens = Axis(name="tokens", description="the rows of q, k and v: the step's tokens, its decode tokens first")
heads = Axis(name="heads", description="attention heads on this GPU")
d = Axis(name="d", description="head_dim")
slots = Axis(name="slots", description="the states in kv_cache")
decodes = Axis(name="decodes", description="the entries of state_indices_tensor_d")
one = Axis(name="one", description="1")
rows = Axis(name="rows", description="num_decode_tokens")
width = Axis(name="width", description="heads times d")


class BailingLinearAttentionDecode(Operator):
    """One decode step of the linear attention of a Bailing layer on one GPU: _decode_infer of vLLM's
    BailingMoELinearAttention without speculative decoding, from the decode tokens' q, k and v and their
    states to their attention output, updating the states.
    """

    name = "vllm.bailing_linear_attention_decode@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "BailingMoELinearAttention._decode_infer (vllm/model_executor/layers/mamba/linear/"
            "bailing_linear_attn.py) where attn_metadata.state_indices_tensor_d is one index a request,"
            " so it runs linear_attention_decode, vLLM's Triton linear_decode_forward_triton"
            " (lightning_attn.py) on block_size 32. For each decode token b < num_decode_tokens and head h,"
            " with slot = state_indices_tensor_d[b]: in float32, state = k[b, h] outer v[b, h] +"
            " exp(-slope_rate[h]) * kv_cache[slot, h], the old state read in kv_cache's dtype;"
            " out[b, h * d:(h + 1) * d] = q[b, h] @ state, from the state before rounding; kv_cache[slot, h]"
            " = state rounded to kv_cache's dtype; every other slot is left as it is. A slot of -1 (vLLM's"
            " PAD_SLOT_ID, a request padded in by a full CUDA graph, at the end of the decode requests and"
            " counted in num_decodes) changes no state and leaves its output row unspecified, uninitialized"
            " in vLLM; the slots of the other tokens are distinct, as vLLM's requests own their states."
            " Rows of q, k and v past num_decode_tokens are a mixed step's prefill tokens, which this does"
            " not read."
            " q, k, v and the tensors are the method's arguments, state_indices_tensor_d, num_decode_tokens"
            " and num_decodes attn_metadata's, slope_rate the layer's tp_slope; the method's"
            " state_indices_tensor is read only when state_indices_tensor_d is None, which is not taken."
            " Not taken: speculative decoding (state_indices_tensor_d of two dims), a head_dim that is not"
            " a power of 2 and a multiple of 32, num_decodes other than num_decode_tokens"
        ),
        inputs={
            "q": Tensor(
                shape=(tokens, heads, d),
                dtypes=(torch.float32,),
                description="the queries, scaled by head_dim ** -0.5, a row a token",
            ),
            "k": Tensor(shape=(tokens, heads, d), dtypes=(torch.float32,), description="the keys"),
            "v": Tensor(shape=(tokens, heads, d), dtypes=(torch.float32,), description="the values"),
            "kv_cache": Tensor(
                shape=(slots, heads, d, d),
                dtypes=(torch.bfloat16, torch.float32),
                description="the layer's states, a d by d matrix a head: the model's dtype or"
                " --mamba-cache-dtype's. Written: the decode tokens' slots",
                mutable=True,
            ),
            "slope_rate": Tensor(
                shape=(heads, one, one), dtypes=(torch.float32,), description="the layer's tp_slope"
            ),
            "state_indices_tensor_d": Tensor(
                shape=(decodes,),
                dtypes=(torch.int32,),
                description="attn_metadata.state_indices_tensor_d: each decode request's slot in kv_cache",
            ),
            "num_decode_tokens": Scalar(type=int, description="attn_metadata.num_decode_tokens"),
            "num_decodes": Scalar(type=int, description="attn_metadata.num_decodes"),
        },
        outputs={
            "out": Tensor(
                shape=(rows, width),
                dtypes=(torch.float32,),
                description="the decode tokens' attention output, the heads side by side, a new tensor",
                mutable=True,
            ),
        },
    )

    reference = BailingLinearAttentionDecodeReference
    baseline = BailingLinearAttentionDecodeBaseline
    initializer = BailingLinearAttentionDecodeInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, a token a decode request, read off the first num_decodes slots, and a head_dim
        vLLM's kernel covers: tl.arange over it, and its blocks of 32.
        """
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        count = call["num_decode_tokens"]
        head_dim = sizes["d"]
        return (
            sizes["one"] == 1
            and 0 < count <= min(sizes["tokens"], sizes["decodes"])
            and call["num_decodes"] == count
            and head_dim % 32 == 0
            and head_dim & (head_dim - 1) == 0
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """out: num_decode_tokens rows of every head's d."""
        sizes = cls.axis_sizes(call)
        shape = (call["num_decode_tokens"], sizes["heads"] * sizes["d"])
        return {"out": torch.empty(shape, dtype=torch.float32, device="meta")}
