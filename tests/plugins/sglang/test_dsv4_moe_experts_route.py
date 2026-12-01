# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's MoE experts route: which calls of SGLang's aiter runner it takes.

These are the route's decisions, on stand-ins of the runner's dataclasses; the op behind it is the
schemas' to measure."""

import importlib
from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.locate import op_packages
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.moe_topk import dsv4_moe_experts_route as experts

TARGET = "sglang.srt.layers.moe.moe_runner.aiter.AiterRunnerCore.run"
HIDDEN, EXPERTS, TOPK, INTER = 5120, 385, 7, 640


@pytest.fixture(scope="module")
def route():
    """The declared route, as the plugin reaches it."""
    for package in op_packages():
        if package.startswith("aklr.plugins.sglang."):
            importlib.import_module(f"{package}.api")
    declared = [r for r in hook.routes() if r.target == TARGET]
    assert len(declared) == 1, declared
    return declared[0].route


@pytest.fixture
def serving(monkeypatch):
    """A server that asks for no batch-invariant results, as the route reads it."""
    context = pytest.importorskip("sglang.srt.runtime_context")
    monkeypatch.setattr(
        context,
        "get_exec",
        lambda: SimpleNamespace(deterministic=SimpleNamespace(enable_deterministic_inference=False)),
    )
    return context


@pytest.fixture
def asked(monkeypatch, serving):
    """SGLang hands aiter gate and up interleaved only on gfx95; the op's calls, which a machine
    without one cannot make, are recorded instead."""
    utils = pytest.importorskip("sglang.srt.utils")
    monkeypatch.setattr(utils, "is_gfx95_supported", lambda: True)
    calls = []
    stub = SimpleNamespace(
        fallback_reason=lambda **kwargs: calls.append(kwargs) or FallbackReason.NO_WORKLOAD
    )
    monkeypatch.setattr(experts, "fused_moe", stub)
    return calls


def call(rows=12, hidden=HIDDEN, n_experts=EXPERTS, topk=TOPK):
    """A call shaped as DeepSeek-V4.1's at TP4, as SGLang's aiter runner takes it."""
    aiter = pytest.importorskip("sglang.srt.layers.moe.moe_runner.aiter")
    empty = torch.empty(0)
    core = SimpleNamespace(
        config=SimpleNamespace(no_combine=False, activation="silu", gate_up_interleaved=True)
    )
    runner_input = SimpleNamespace(
        hidden_states=torch.empty((rows, hidden), dtype=torch.bfloat16),
        topk_ids=torch.empty((rows, topk), dtype=torch.int32),
        topk_weights=torch.empty((rows, topk), dtype=torch.float32),
        quant_type=aiter.AiterQuantType.PER_1X32,
        a1_scale=None,
        num_local_tokens=None,
        output_dtype=None,
        output=None,
    )
    quant_info = SimpleNamespace(
        w13_weight=torch.empty((n_experts, 2 * INTER, hidden // 2), dtype=torch.uint8),
        w2_weight=torch.empty((n_experts, hidden, INTER // 2), dtype=torch.uint8),
        w13_scale=empty,
        w2_scale=empty,
        a13_scale=None,
        a2_scale=None,
        b13=None,
        b2=None,
        expert_mask=None,
        doweight_stage1=False,
        hidden_pad=0,
        intermediate_pad=64,
        swiglu_limit=10.0,
        fp8_activations=True,
        fused_moe_kwargs=None,
    )
    return core, runner_input, quant_info


def test_the_route_reaches_the_op_at_this_models_shape(route, asked):
    assert route(*call(), {}) is FallbackReason.NO_WORKLOAD
    assert [kwargs["w1"].shape[0] for kwargs in asked] == [EXPERTS]


@pytest.mark.parametrize(
    ("hidden", "n_experts", "topk"),
    [(6144, EXPERTS, TOPK), (HIDDEN, 257, 9), (HIDDEN, EXPERTS, 6)],
    ids=["another hidden size", "another expert count", "another top-k"],
)
def test_another_models_moe_stays_on_sglang(route, asked, hidden, n_experts, topk):
    taken = route(*call(hidden=hidden, n_experts=n_experts, topk=topk), {})
    assert taken is FallbackReason.OUT_OF_CONTRACT
    assert asked == []


def test_deterministic_inference_keeps_this_moe_on_sglang(route, asked, serving, monkeypatch):
    """The op sums the top-k in the order its kernel reaches them, and a row count can change that,
    so a server asking for batch-invariant results is one this route leaves alone."""
    monkeypatch.setattr(
        serving,
        "get_exec",
        lambda: SimpleNamespace(deterministic=SimpleNamespace(enable_deterministic_inference=True)),
    )
    assert route(*call(), {}) is FallbackReason.OUT_OF_CONTRACT
    assert asked == []


def test_the_switch_turns_the_route_off(route, asked, monkeypatch):
    monkeypatch.setenv(experts.ENV_MOE_EXPERTS, "0")
    assert route(*call(), {}) is FallbackReason.OUT_OF_CONTRACT
    assert asked == []


def test_a_value_the_switch_does_not_have_is_an_error(route, asked, monkeypatch):
    """Read as "on", a typo would serve a path nobody asked for; read as "off" it would hide the
    route. It is neither."""
    monkeypatch.setenv(experts.ENV_MOE_EXPERTS, "yes")
    with pytest.raises(ValueError, match=experts.ENV_MOE_EXPERTS):
        route(*call(), {})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("expert_mask", True),
        ("b13", True),
        ("b2", True),
        ("a13_scale", True),
        ("a2_scale", True),
        ("hidden_pad", 64),
        ("fused_moe_kwargs", {"anything": 1}),
        ("swiglu_limit", 0.0),
        ("fp8_activations", False),
    ],
    ids=lambda v: str(v),
)
def test_a_call_the_op_does_not_take_stays_on_sglang(route, asked, field, value):
    """Every field of the runner's quant info that puts the call outside what the op computes."""
    import torch

    core, runner_input, quant_info = call()
    setattr(quant_info, field, torch.empty(0) if value is True else value)
    assert route(core, runner_input, quant_info, {}) is FallbackReason.OUT_OF_CONTRACT
    assert asked == []


@pytest.mark.parametrize("field", ["a1_scale", "num_local_tokens", "output", "output_dtype"], ids=lambda v: v)
def test_a_runner_input_the_op_does_not_take_stays_on_sglang(route, asked, field):
    import torch

    core, runner_input, quant_info = call()
    setattr(runner_input, field, torch.empty(0))
    assert route(core, runner_input, quant_info, {}) is FallbackReason.OUT_OF_CONTRACT
    assert asked == []


def test_sglangs_own_hooks_keep_the_call(route, asked):
    core, runner_input, quant_info = call()
    assert route(core, runner_input, quant_info, {}, hooks=object()) is (FallbackReason.OUT_OF_CONTRACT)
    assert asked == []
