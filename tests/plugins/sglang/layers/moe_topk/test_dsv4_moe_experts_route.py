# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DeepSeek-V4.1 MoE experts route on stand-ins of sglang 0.5.23's aiter runner: which calls it hands to
AKLR's ``fused_moe``, with what, and which it leaves to sglang."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.moe_topk import dsv4_moe_experts_route as route

TARGET = "sglang.srt.layers.moe.moe_runner.aiter.AiterRunnerCore.run"
(RUN,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

ROWS = 24  # one DSpark verify step of a batch of one on each of four DP ranks


class Op:
    """fused_moe's api: takes every call, records what it was handed."""

    def __init__(self):
        self.calls = []

    def fallback_reason(self, **kwargs):
        return None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return torch.ones(kwargs["hidden_states"].shape, dtype=torch.bfloat16)


@pytest.fixture
def op(monkeypatch):
    """sglang 0.5.23's aiter runner module, environment and runtime context, on a gfx95 server serving the
    interleaved gate-up layout; AKLR's fused_moe replaced by a recorder."""
    runner = ModuleType("sglang.srt.layers.moe.moe_runner.aiter")
    runner.AiterQuantType = SimpleNamespace(PER_1X32="per_1x32")
    runner.AiterRunnerOutput = lambda hidden_states: SimpleNamespace(hidden_states=hidden_states)
    environ = ModuleType("sglang.srt.environ")
    environ.envs = SimpleNamespace(SGLANG_USE_AITER_MOE_GU_ITLV=SimpleNamespace(get=lambda: True))
    utils = ModuleType("sglang.srt.utils")
    utils.is_gfx95_supported = lambda: True
    context = ModuleType("sglang.srt.runtime_context")
    exec_config = SimpleNamespace(deterministic=SimpleNamespace(enable_deterministic_inference=False))
    context.get_exec = lambda: exec_config
    for module in (runner, environ, utils, context):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    recorder = Op()
    monkeypatch.setattr(route, "fused_moe", recorder)
    return recorder


def call(experts, topk, global_experts=None, **overrides):
    """One call of AiterRunnerCore.run as DeepSeek-V4.1-Flash's MXFP4 experts reach it; ``global_experts`` set:
    under expert parallelism, with SGLang's expert mask over them."""
    mask = None
    if global_experts is not None:
        mask = torch.zeros(global_experts, dtype=torch.int32)
        mask[:experts] = 1
    runner_input = SimpleNamespace(
        hidden_states=torch.zeros(ROWS, 5120, dtype=torch.bfloat16),
        topk_ids=torch.zeros(ROWS, topk, dtype=torch.int32),
        topk_weights=torch.zeros(ROWS, topk, dtype=torch.float32),
        quant_type="per_1x32",
        a1_scale=None,
        num_local_tokens=None,
        output=None,
        output_dtype=None,
    )
    quant_info = SimpleNamespace(
        w13_weight=torch.empty(experts, 4608, 2560, dtype=torch.uint8, device="meta"),
        w2_weight=torch.empty(experts, 5120, 1152, dtype=torch.uint8, device="meta"),
        w13_scale=torch.empty(experts * 4608, 160, dtype=torch.uint8, device="meta"),
        w2_scale=torch.empty(experts * 5120, 72, dtype=torch.uint8, device="meta"),
        expert_mask=mask,
        fp8_activations=True,
        swiglu_limit=10.0,
        doweight_stage1=False,
        b13=None,
        b2=None,
        a13_scale=None,
        a2_scale=None,
        hidden_pad=0,
        fused_moe_kwargs=None,
    )
    for name, value in overrides.items():
        setattr(runner_input if hasattr(runner_input, name) else quant_info, name, value)
    runner = SimpleNamespace(
        config=SimpleNamespace(no_combine=False, activation="silu", gate_up_interleaved=True)
    )
    return RUN(runner, runner_input, quant_info, {}), quant_info


def test_expert_parallel_call_reaches_the_op_with_the_mask(op):
    out, quant_info = call(96, 6, global_experts=384)

    assert out.hidden_states.shape == (ROWS, 5120)
    assert len(op.calls) == 1
    assert op.calls[0]["expert_mask"] is quant_info.expert_mask


def test_rank_local_call_reaches_the_op_without_a_mask(op):
    call(385, 7)

    assert len(op.calls) == 1
    assert op.calls[0].get("expert_mask") is None


@pytest.mark.parametrize(
    ("experts", "topk", "global_experts", "overrides"),
    [
        (385, 7, 1540, {}),
        (96, 6, None, {}),
        (32, 3, 128, {}),
        (96, 6, 768, {}),
        (96, 6, 384, {"num_local_tokens": torch.full((1,), ROWS, dtype=torch.int32)}),
        (96, 6, 384, {"a1_scale": torch.ones(ROWS, 160)}),
    ],
    ids=[
        "shared-expert-fused-with-mask",
        "ep-shape-without-mask",
        "draft-experts-under-ep",
        "ep8-mask",
        "dispatcher-rows-received",
        "dispatcher-activation-scale",
    ],
)
def test_other_calls_stay_on_sglang(op, experts, topk, global_experts, overrides):
    out, _ = call(experts, topk, global_experts=global_experts, **overrides)

    assert out is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == []
