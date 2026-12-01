# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's MoE experts route: which calls of SGLang's aiter runner it takes.

The monokernel runs SGLang's own MoE once per row count at its first eager forward so that no later
step compiles those kernels; the route has to stand aside there, or the kernels it serves instead
stay uncompiled. These are the route's decisions, on stand-ins of the runner's dataclasses; the op
behind it is the schemas' to measure."""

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
def asked(monkeypatch):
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


def test_the_route_stands_aside_while_sglangs_own_moe_is_warmed(route, asked):
    with experts.stand_aside():
        assert route(*call(), {}) is FallbackReason.OUT_OF_CONTRACT
    assert asked == []


def test_standing_aside_nests_and_ends_with_the_block(route, asked):
    with experts.stand_aside():
        with experts.stand_aside():
            assert route(*call(), {}) is FallbackReason.OUT_OF_CONTRACT
        assert route(*call(), {}) is FallbackReason.OUT_OF_CONTRACT
    assert asked == []
    assert route(*call(), {}) is FallbackReason.NO_WORKLOAD
    assert len(asked) == 1


@pytest.mark.parametrize(
    ("hidden", "n_experts", "topk"),
    [(6144, EXPERTS, TOPK), (HIDDEN, 257, 9), (HIDDEN, EXPERTS, 6)],
    ids=["another hidden size", "another expert count", "another top-k"],
)
def test_another_models_moe_stays_on_sglang(route, asked, hidden, n_experts, topk):
    assert route(*call(hidden=hidden, n_experts=n_experts, topk=topk), {}) is (
        FallbackReason.OUT_OF_CONTRACT
    )
    assert asked == []
