# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The aiter provider's fused MoE mapping (``op_kwargs``): what AKLR's fused_moe takes of a call, what goes
back to aiter, and the activations SiTUv2 and SwiGLU are taken at. What the selector declines before the
mapping is in test_provider_moe."""

import enum
import importlib

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason

moe = importlib.import_module("aklr.plugins.aiter.provider.fused_moe.selector")


class ActivationType(enum.Enum):
    Silu = 0
    Situv2 = 1
    Swiglu = 2


class QuantType(enum.Enum):
    No = 0
    per_1x32 = 1


FP8, FP4, BF16 = torch.float8_e4m3fn, torch.float4_e2m1fn_x2, torch.bfloat16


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


def bf16_mapped(
    activation=ActivationType.Silu, quant_type=QuantType.No, weights=BF16, hidden=BF16, **changed
):
    """``bf16_kwargs`` of a call on five tokens: fused_moe_bf16's keyword arguments, why aiter computes the
    call, or ``None`` for a call that is not an unquantized SiLU one."""
    w1 = (
        torch.zeros(2, 16, 8, dtype=torch.uint8).view(FP4)
        if weights is FP4
        else torch.zeros(2, 16, 8, dtype=weights)
    )
    call = NONE_TAKEN | {"quant_type": quant_type} | changed
    return moe.bf16_kwargs(torch.zeros(5, 8, dtype=hidden), w1, activation=activation, **call)


def test_an_unquantized_silu_call_on_bf16_weights_is_fused_moe_bf16s():
    out = torch.empty(5, 8, dtype=BF16)
    call = bf16_mapped(output=out, dtype=BF16, swiglu_limit=0.0)
    assert set(call) == {"out_dtype", "out"}
    assert call["out"] is out
    assert call["out_dtype"] is BF16


@pytest.mark.parametrize(
    "changed",
    [
        {"expert_mask": torch.ones(2, dtype=torch.int32)},
        {"doweight_stage1": True},
        {"w1_scale": torch.ones(2, 16, 1)},
        {"w2_scale": torch.ones(2, 8, 1)},
        {"num_local_tokens": torch.ones(1, dtype=torch.int32)},
        {"swiglu_limit": 7.0},
        {"beta": 1.0},
        {"linear_beta": 1.0},
        {"gate_mode": "interleave"},
    ],
    ids=lambda changed: next(iter(changed)),
)
def test_an_unquantized_silu_call_asking_for_more_goes_back_to_aiter(changed):
    assert bf16_mapped(**changed) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize(
    "call",
    [
        {"quant_type": QuantType.per_1x32, "weights": FP4},
        {"activation": ActivationType.Swiglu},
        {"weights": torch.float16},
        {"hidden": torch.float16},
    ],
    ids=["mxfp4", "swiglu", "fp16_weights", "fp16_activations"],
)
def test_any_other_call_is_not_fused_moe_bf16s(call):
    assert bf16_mapped(**call) is None
