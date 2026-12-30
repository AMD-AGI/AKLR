# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Tensor
from aklr.plugins.vllm.pluggable_layers.mamba_mixer2.baseline import MambaMixer2DecodeBaseline
from aklr.plugins.vllm.pluggable_layers.mamba_mixer2.initializer import MambaMixer2DecodeInitializer
from aklr.plugins.vllm.pluggable_layers.mamba_mixer2.reference import MambaMixer2DecodeReference

rows = Axis(name="rows", description="one decode token per request")
slots = Axis(name="slots", description="cache blocks including null block zero")
projected = Axis(name="projected", description="gate, convolution channels and time steps")
channels = Axis(name="channels", description="x, B and C channels")
width = Axis(name="width", description="convolution taps")
history = Axis(name="history", description="previous samples per channel")
heads = Axis(name="heads", description="local SSM heads")
dim = Axis(name="dim", description="features per head")
state = Axis(name="state", description="SSM state dimension")
hidden = Axis(name="hidden", description="local heads times features")


class MambaMixer2Decode(Operator):
    """MambaMixer2.conv_ssm_forward on the Triton single-token path of one TP rank."""

    name = "vllm.mamba_mixer2_decode@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "For each distinct nonzero slot shift the convolution history, append xBC, apply depthwise"
            " convolution and SiLU in the projection buffer, then update the grouped SSM and write output."
            " Slot zero skips cache writes and convolution. The caller owns both states and the output."
        ),
        inputs={
            "projected_states": Tensor(
                shape=(rows, projected),
                dtypes=(torch.bfloat16,),
                mutable=True,
                description="gate | xBC | dt; xBC overwritten with activated convolution",
            ),
            "output": Tensor(
                shape=(rows, hidden), dtypes=(torch.bfloat16,), mutable=True, description="SSM result"
            ),
            "conv_state": Tensor(
                shape=(slots, channels, history),
                dtypes=(torch.bfloat16,),
                mutable=True,
                description="history in the channel-first view passed to causal_conv1d_update",
            ),
            "ssm_state": Tensor(
                shape=(slots, heads, dim, state),
                dtypes=(torch.bfloat16,),
                mutable=True,
                description="selective state, updated at the same slots",
            ),
            "indices": Tensor(
                shape=(rows, Axis(name="one", description="one state block per request")),
                dtypes=(torch.int32,),
                description="state_indices_tensor_d, zero for graph padding",
            ),
            "conv_weight": Tensor(
                shape=(channels, width), dtypes=(torch.bfloat16,), description="depthwise taps"
            ),
            "a": Tensor(shape=(heads,), dtypes=(torch.float32,), description="decay exponent"),
            "d": Tensor(shape=(heads,), dtypes=(torch.bfloat16,), description="skip coefficient"),
            "dt_bias": Tensor(
                shape=(heads,), dtypes=(torch.bfloat16,), description="time-step bias before softplus"
            ),
            "conv_bias": Tensor(
                shape=(channels,), dtypes=(torch.bfloat16,), optional=True, description="conv1d bias"
            ),
        },
        outputs={},
    )
    reference = MambaMixer2DecodeReference
    baseline = MambaMixer2DecodeBaseline
    initializer = MambaMixer2DecodeInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        _, heads, dim, state = call["ssm_state"].shape
        channels, width = call["conv_weight"].shape
        hidden = heads * dim
        if not state or channels <= hidden or (channels - hidden) % (2 * state):
            return False
        groups = (channels - hidden) // (2 * state)
        return (
            heads % groups == 0
            and width == 4
            and dim == 64
            and state in (64, 128)
            and call["indices"].shape[1] == 1
            and call["indices"].stride(-1) == 1
            and call["projected_states"].shape[1] == hidden + channels + heads
            and call["output"].shape[1] == hidden
            and call["conv_state"].shape[-1] == width - 1
            and call["conv_weight"].stride(-1) == 1
            and call["output"].is_contiguous()
            and call["projected_states"].is_contiguous()
        )
