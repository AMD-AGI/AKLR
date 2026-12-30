# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.pluggable_layers.kimi_gdn_linear_attn.baseline import KimiDeltaAttentionDecodeBaseline
from aklr.plugins.vllm.pluggable_layers.kimi_gdn_linear_attn.initializer import (
    KimiDeltaAttentionDecodeInitializer,
)
from aklr.plugins.vllm.pluggable_layers.kimi_gdn_linear_attn.reference import (
    KimiDeltaAttentionDecodeReference,
)

tokens = Axis(name="tokens", description="the rows of the layer's call, past num_actual_tokens padding")
one = Axis(name="one", description="1: FLA's batch, the tokens packed along the next dim")
heads = Axis(name="heads", description="this GPU's KDA heads")
d = Axis(name="d", description="head_dim, the key and the value head dim")
qkv = Axis(name="qkv", description="3 * heads * d: this GPU's q, k and v channels")
projection = Axis(name="projection", description="heads * d")
slots = Axis(name="slots", description="the cache blocks of the layer's states; block 0 is the null block")
taps = Axis(name="taps", description="the conv state's columns: width - 1")
width = Axis(name="width", description="the short convolution's kernel size")
batch = Axis(name="batch", description="the entries of non_spec_state_indices_tensor")


class KimiDeltaAttentionDecode(Operator):
    """One plain decode step of the KDA core of vLLM's shared Kimi layer on one GPU."""

    name = "vllm.kimi_delta_attention_decode@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "KimiGatedDeltaNetAttention._forward (vllm/model_executor/layers/mamba/gdn/"
            "kimi_gdn_linear_attn.py) for a step of GDNAttentionMetadata without prefills or speculative"
            " decoding, which on ROCm runs causal_conv1d_update, kimi_k3/amd's"
            " fused_recurrent_kda_packed_decode and o_norm. For each row n < num_actual_tokens with"
            " slot = state_indices[n]: slot 0 (NULL_BLOCK_ID, a request padded in by a FULL CUDA graph) reads"
            " and writes no state, and its recurrent output is 0. Otherwise window = [conv_state[slot],"
            " mixed_qkv[n]] in the conv state's dtype; conv_state[slot] = window without its oldest column;"
            " x = silu(sum over the width of window * conv_weight in float32), rounded to mixed_qkv's dtype"
            " and split into q, k and v of heads x d. In float32: q and k l2-normalized with 1e-6 under the"
            " root, q times d ** -0.5; gate = -exp(A_log) * softplus(g1[0, n] + dt_bias) with PyTorch's"
            " threshold 20, or gate_lower_bound * sigmoid(exp(A_log) * (g1[0, n] + dt_bias)) where it is set;"
            " S = recurrent_state[slot] * exp(gate) along its key dim; v -= S @ k; v *= sigmoid(beta[0, n]);"
            " S += v outer k; o = S @ q, rounded to mixed_qkv's dtype; recurrent_state[slot] = S, rounded."
            " core_attn_out[0, n] = rmsnorm(o, norm_eps) * norm_weight * sigmoid(g2[n]) in float32, rounded."
            " Rows of core_attn_out at and past num_actual_tokens are unspecified: vLLM normalizes its"
            " uninitialized buffer there. The non-null slots of the rows are distinct, as requests own their"
            " states. conv_state is the (slot, channel, tap) view _forward makes of the layer's kv_cache[0],"
            " recurrent_state its kv_cache[1]; conv_weight the layer's conv1d.weight viewed as (qkv, width);"
            " norm_weight and norm_eps its o_norm's, with the sigmoid activation; state_indices,"
            " num_actual_tokens and num_decodes the step's metadata, the entries from num_decodes on 0 in a"
            " FULL CUDA graph. The other inputs are _forward's arguments. Left to vLLM: prefill, mixed and"
            " speculative steps, steps without this layer's metadata, a conv bias, conv state taps other than"
            " width - 1 and mixed_qkv whose dtype differs from the conv state's"
        ),
        inputs={
            "mixed_qkv": Tensor(
                shape=(tokens, qkv),
                dtypes=(torch.bfloat16, torch.float16),
                description="the projected q, k and v before the conv, a view of the layer's projection",
            ),
            "g1": Tensor(
                shape=(one, tokens, heads, d),
                dtypes=(torch.bfloat16, torch.float16),
                description="f_b_proj's raw gate",
            ),
            "g2": Tensor(
                shape=(tokens, heads, d),
                dtypes=(torch.bfloat16, torch.float16),
                description="the output gate",
            ),
            "beta": Tensor(
                shape=(one, tokens, heads),
                dtypes=(torch.bfloat16, torch.float16),
                description="the raw write strength",
            ),
            "core_attn_out": Tensor(
                shape=(one, tokens, heads, d),
                dtypes=(torch.bfloat16, torch.float16),
                description="the caller's buffer the step writes its normalized output into",
                mutable=True,
            ),
            "conv_state": Tensor(
                shape=(slots, qkv, taps),
                dtypes=(torch.bfloat16, torch.float16),
                description="the conv states. Written: the decoding requests' slots",
                mutable=True,
            ),
            "conv_weight": Tensor(
                shape=(qkv, width), dtypes=(torch.float32,), description="the conv1d weight"
            ),
            "recurrent_state": Tensor(
                shape=(slots, heads, d, d),
                dtypes=(torch.bfloat16, torch.float32),
                description="the KDA states, value by key. Written: the decoding requests' slots",
                mutable=True,
            ),
            "A_log": Tensor(shape=(heads,), dtypes=(torch.float32,), description="the layer's A_log"),
            "dt_bias": Tensor(
                shape=(projection,), dtypes=(torch.float32,), description="the layer's dt_bias"
            ),
            "norm_weight": Tensor(
                shape=(d,), dtypes=(torch.bfloat16, torch.float16), description="o_norm's weight"
            ),
            "state_indices": Tensor(
                shape=(batch,), dtypes=(torch.int32,), description="non_spec_state_indices_tensor"
            ),
            "num_actual_tokens": Scalar(type=int, description="the metadata's num_actual_tokens"),
            "num_decodes": Scalar(type=int, description="the metadata's num_decodes"),
            "norm_eps": Scalar(type=float, description="o_norm's eps"),
            "gate_lower_bound": Scalar(
                type=float,
                optional=True,
                description="the layer's gate_lower_bound; None for the softplus gate",
            ),
        },
        outputs={},
    )

    reference = KimiDeltaAttentionDecodeReference
    baseline = KimiDeltaAttentionDecodeBaseline
    initializer = KimiDeltaAttentionDecodeInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, with the sizes and dtypes the packed decode kernels take."""
        if not super().supports(call):
            return False
        sizes = cls.axis_sizes(call)
        activation = call["mixed_qkv"].dtype
        same_dtype = all(
            call[name].dtype == activation for name in ("g1", "g2", "beta", "core_attn_out", "conv_state")
        )
        return (
            same_dtype
            and sizes["one"] == 1
            and sizes["qkv"] == 3 * sizes["projection"] == 3 * sizes["heads"] * sizes["d"]
            and sizes["taps"] == sizes["width"] - 1
            and 2 <= sizes["width"] <= 7
            and 0 < call["num_actual_tokens"] <= min(sizes["tokens"], sizes["batch"])
            and 0 <= call["num_decodes"] <= sizes["batch"]
        )
