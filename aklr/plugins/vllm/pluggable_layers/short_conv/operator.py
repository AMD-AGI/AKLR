# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Tensor
from aklr.plugins.vllm.pluggable_layers.short_conv.baseline import ShortConvDecodeBaseline
from aklr.plugins.vllm.pluggable_layers.short_conv.initializer import ShortConvDecodeInitializer
from aklr.plugins.vllm.pluggable_layers.short_conv.reference import ShortConvDecodeReference

tokens = Axis(name="tokens", description="rows of hidden_states and output, decode tokens and any padding")
dim = Axis(name="dim", description="the layer's dim: its input and output features and its channels")
projected = Axis(name="projected", description="in_proj's outputs: B, C and x, dim each")
width = Axis(name="width", description="the convolution's taps: the layer's L_cache")
state_len = Axis(name="state_len", description="inputs a slot keeps: width - 1")
slots = Axis(name="slots", description="slots of the conv state cache, slot 0 vLLM's null block")
decodes = Axis(name="decodes", description="decode requests of the step, one token each")


class ShortConvDecode(Operator):
    """vLLM's ShortConv.forward_cuda on a step of decode requests only, one token each."""

    name = "vllm.short_conv_decode@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "vLLM's ShortConv.forward_cuda on a decode-only step without speculative tokens, at tensor"
            " parallel size 1 with unquantized projections and the conv state stored (state_len, dim) a"
            " slot. For the first decodes rows: B, C, x = in_proj(hidden_states) in thirds; Bx = B * x; the"
            " slot's state followed by Bx is convolved with each channel's taps and conv_bias; the state"
            " keeps the last state_len of them; output = out_proj(C * conv). Rows of output past decodes"
            " and slots not in state_indices are left as they are. state_indices holds distinct slots"
            " other than 0, and 0, vLLM's null block, for a row padded to a captured batch size: as"
            " causal_conv1d_update skips such a row, its conv is Bx unchanged, without taps or conv_bias,"
            " and no slot is written for it"
        ),
        inputs={
            "hidden_states": Tensor(
                shape=(tokens, dim), dtypes=(torch.bfloat16,), description="the layer's input"
            ),
            "output": Tensor(
                shape=(tokens, dim),
                dtypes=(torch.bfloat16,),
                description="the caller's buffer, its first decodes rows written",
                mutable=True,
            ),
            "conv_state": Tensor(
                shape=(slots, state_len, dim),
                dtypes=(torch.bfloat16,),
                description="the layer's kv_cache[0]: each slot's last state_len values of Bx",
                mutable=True,
            ),
            "state_indices": Tensor(
                shape=(decodes,),
                dtypes=(torch.int32,),
                description="each decode row's slot, 0 for a padded row: state_indices_tensor_d[:decodes, 0]",
            ),
            "in_proj_weight": Tensor(
                shape=(projected, dim), dtypes=(torch.bfloat16,), description="in_proj.weight"
            ),
            "conv_weight": Tensor(
                shape=(dim, width),
                dtypes=(torch.bfloat16,),
                description="conv.weight viewed as forward_cuda does",
            ),
            "out_proj_weight": Tensor(
                shape=(dim, dim), dtypes=(torch.bfloat16,), description="out_proj.weight"
            ),
            "in_proj_bias": Tensor(
                shape=(projected,),
                dtypes=(torch.bfloat16,),
                description="in_proj.bias; None without",
                optional=True,
            ),
            "conv_bias": Tensor(
                shape=(dim,), dtypes=(torch.bfloat16,), description="conv.bias; None without", optional=True
            ),
            "out_proj_bias": Tensor(
                shape=(dim,),
                dtypes=(torch.bfloat16,),
                description="out_proj.bias; None without",
                optional=True,
            ),
        },
        outputs={},
    )

    reference = ShortConvDecodeReference
    baseline = ShortConvDecodeBaseline
    initializer = ShortConvDecodeInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for a decode step of the sizes and widths vLLM's causal_conv1d_update takes."""
        if not super().supports(call):  # before axis_sizes, which a malformed call can make raise
            return False
        sizes = cls.axis_sizes(call)
        biases = [call[name] is None for name in ("in_proj_bias", "conv_bias", "out_proj_bias")]
        return (
            sizes["projected"] == 3 * sizes["dim"]
            and sizes["state_len"] == sizes["width"] - 1
            and 2 <= sizes["width"] <= 7
            and 1 <= sizes["decodes"] <= sizes["tokens"]
            and len(set(biases)) == 1
        )
