# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The aiter provider's fused MoE mapping (``op_kwargs``): what AKLR's fused_moe takes of a call, what goes
back to aiter, and the activations SiTUv2 and SwiGLU are taken at. What the selector declines before the
mapping is in test_provider_moe."""

import enum
import importlib

import torch

moe = importlib.import_module("aklr.plugins.aiter.provider.fused_moe.selector")


class ActivationType(enum.Enum):
    Silu = 0
    Situv2 = 1
    Swiglu = 2


FP8, FP4 = torch.float8_e4m3fn, torch.float4_e2m1fn_x2


NONE_TAKEN = {
    "expert_mask": None,
    "quant_type": None,
    "doweight_stage1": False,
    "w1_scale": None,
    "w2_scale": None,
    "num_local_tokens": None,
    "dtype": None,
    "swiglu_limit": None,
    "beta": None,
    "linear_beta": None,
    "gate_mode": "separated",
    "intermediate_pad": 0,
    "output": None,
}


def mapped(activation, gate_up_interleave=None, rows=5, **changed):
    """``op_kwargs`` of a call on ``rows`` tokens: the op's keyword arguments, or why aiter computes it."""
    hidden = torch.zeros(rows, 8)
    w1 = torch.zeros(2, 16, 8, dtype=torch.uint8).view(FP4)
    if gate_up_interleave is not None:
        w1.gate_up_interleave = gate_up_interleave
    return moe.op_kwargs(hidden, w1, activation=activation, **(NONE_TAKEN | changed))


def test_the_callers_buffer_and_dtype_reach_the_op():
    out = torch.empty(5, 8)
    call = mapped(ActivationType.Silu, output=out, dtype=torch.bfloat16, swiglu_limit=0.0)
    assert call["out"] is out
    assert call["out_dtype"] is torch.bfloat16
    # vLLM's 0.0 is no limit
    assert call["swiglu_limit"] is None


def test_the_padding_of_the_experts_intermediate_size_reaches_the_op():
    assert mapped(ActivationType.Silu, gate_mode="interleave", intermediate_pad=64)["intermediate_pad"] == 64
