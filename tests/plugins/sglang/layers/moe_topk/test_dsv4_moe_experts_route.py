# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of DeepSeek-V4.1's MoE experts (AiterRunnerCore.run, sglang 1.0.0) on stand-ins of sglang's modules and
of its aiter runner: the plain call goes to fused_moe; a call sglang 1.0.0 would write into the block's published
zero-copy output stays on sglang, which writes there."""

import sys
from enum import Enum
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.moe_topk import dsv4_moe_experts_route as route

(RUN,) = (
    declared.route
    for declared in hook.routes()
    if declared.target == "sglang.srt.layers.moe.moe_runner.aiter.AiterRunnerCore.run"
)

# DeepSeek-V4.1-Flash's target: hidden 5120, 384 routed experts and the shared one, top 6 and the shared one
ROWS, HIDDEN, EXPERTS, TOPK = 2, 5120, 385, 7


class AiterQuantType(Enum):
    PER_1X32 = "per_1x32"


class Op:
    """fused_moe's api: takes every call, records it."""

    def __init__(self):
        self.calls = []

    def fallback_reason(self, **kwargs):
        return None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16)


@pytest.fixture
def sglang(monkeypatch):
    """sglang's modules the route imports, on gfx950 with interleaved gate and up rows; returns the block's published
    zero-copy output (none by default), as sglang's zero_copy_context holds it."""
    published = SimpleNamespace(output=None)

    def get_moe_output_spec(shape, dtype, device):
        out = published.output
        if out is not None and out.shape == shape and out.dtype == dtype and out.device == device:
            return out
        return None

    modules = {
        "sglang.srt.layers.moe.moe_runner.aiter": dict(
            AiterQuantType=AiterQuantType,
            AiterRunnerOutput=lambda hidden_states: SimpleNamespace(hidden_states=hidden_states),
        ),
        "sglang.srt.runtime_context": dict(
            get_exec=lambda: SimpleNamespace(
                deterministic=SimpleNamespace(enable_deterministic_inference=False)
            )
        ),
        "sglang.srt.environ": dict(
            envs=SimpleNamespace(SGLANG_USE_AITER_MOE_GU_ITLV=SimpleNamespace(get=lambda: True))
        ),
        "sglang.srt.utils": dict(is_gfx95_supported=lambda: True),
        "sglang.srt.layers.zero_copy_context": dict(get_moe_output_spec=get_moe_output_spec),
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    layers = ModuleType("sglang.srt.layers")
    layers.zero_copy_context = sys.modules["sglang.srt.layers.zero_copy_context"]
    monkeypatch.setitem(sys.modules, layers.__name__, layers)
    return published


@pytest.fixture
def op(monkeypatch):
    stand_in = Op()
    monkeypatch.setattr(route, "fused_moe", stand_in)
    return stand_in


def call():
    """A plain DeepSeek-V4.1 call of the runner: MXFP4 experts, gate and up interleaved, a clamped SwiGLU, bf16
    rows, every expert on this rank."""
    runner = SimpleNamespace(
        config=SimpleNamespace(no_combine=False, activation="silu", gate_up_interleaved=True)
    )
    runner_input = SimpleNamespace(
        hidden_states=torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16),
        topk_weights=torch.zeros(ROWS, TOPK),
        topk_ids=torch.zeros(ROWS, TOPK, dtype=torch.int32),
        quant_type=AiterQuantType.PER_1X32,
        a1_scale=None,
        num_local_tokens=None,
        output=None,
        output_dtype=None,
    )
    quant_info = SimpleNamespace(
        w13_weight=torch.zeros(EXPERTS, 2, 1, dtype=torch.uint8),
        w2_weight=torch.zeros(EXPERTS, HIDDEN, 1, dtype=torch.uint8),
        w13_scale=torch.zeros(1),
        w2_scale=torch.zeros(1),
        fp8_activations=True,
        swiglu_limit=7.0,
        doweight_stage1=False,
        expert_mask=None,
        b13=None,
        b2=None,
        a13_scale=None,
        a2_scale=None,
        hidden_pad=0,
        fused_moe_kwargs={},
    )
    return RUN(runner, runner_input, quant_info, None)


def test_a_plain_call_goes_to_fused_moe(sglang, op):
    assert call().hidden_states.shape == (ROWS, HIDDEN)
    assert len(op.calls) == 1


def test_a_call_into_the_published_zero_copy_output_stays_with_sglang(sglang, op):
    """sglang 1.0.0's runner writes a block's MoE output into the buffer the block published, which the route's
    own output would not be."""
    sglang.output = torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16)
    assert call() is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls


def test_a_published_output_of_another_shape_is_not_this_calls(sglang, op):
    sglang.output = torch.zeros(ROWS + 1, HIDDEN, dtype=torch.bfloat16)
    call()
    assert len(op.calls) == 1
