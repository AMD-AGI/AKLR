# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's MoE experts route: which calls of SGLang's aiter runner it takes.

The monokernel runs SGLang's own MoE once per row count at its first eager forward so that no later
step compiles those kernels; the route has to stand aside there, or the kernels it serves instead
stay uncompiled. These are the route's decisions, on stand-ins of the runner's dataclasses -- the op
itself is the schemas' to measure."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang.layers.moe_topk import dsv4_moe_experts_route as route

HIDDEN, EXPERTS, TOPK, INTER = 5120, 385, 7, 640


def _call(rows: int = 12, hidden: int = HIDDEN, experts: int = EXPERTS, topk: int = TOPK):
    """A call shaped as DeepSeek-V4.1's at TP4, with no tensor the route reads before the op."""
    from sglang.srt.layers.moe.moe_runner.aiter import AiterQuantType

    empty = torch.empty(0)
    core = SimpleNamespace(
        config=SimpleNamespace(
            no_combine=False, activation="silu", gate_up_interleaved=True, gemm1_alpha=None
        )
    )
    runner_input = SimpleNamespace(
        hidden_states=torch.empty((rows, hidden), dtype=torch.bfloat16),
        topk_ids=torch.empty((rows, topk), dtype=torch.int32),
        topk_weights=torch.empty((rows, topk), dtype=torch.float32),
        quant_type=AiterQuantType.PER_1X32,
        a1_scale=None,
        num_local_tokens=None,
        output_dtype=None,
        output=None,
    )
    quant_info = SimpleNamespace(
        w13_weight=torch.empty((experts, 2 * INTER, hidden // 2), dtype=torch.uint8),
        w2_weight=torch.empty((experts, hidden, INTER // 2), dtype=torch.uint8),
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


def _run(call, **kwargs):
    core, runner_input, quant_info = call
    return route._aiter_runner_run(core, runner_input, quant_info, {}, **kwargs)


def test_the_route_stands_aside_while_sglangs_own_moe_is_warmed(monkeypatch):
    monkeypatch.setattr(route, "_interleaved", lambda config: True)
    with route.stand_aside():
        assert _run(_call()) is FallbackReason.OUT_OF_CONTRACT


def test_standing_aside_ends_with_the_block(monkeypatch):
    monkeypatch.setattr(route, "_interleaved", lambda config: True)
    asked = []
    monkeypatch.setattr(
        route,
        "fused_moe",
        SimpleNamespace(fallback_reason=lambda **kw: asked.append(kw) or FallbackReason.NO_WORKLOAD),
    )
    with route.stand_aside():
        pass
    assert _run(_call()) is FallbackReason.NO_WORKLOAD
    assert [kw["w1"].shape[0] for kw in asked] == [EXPERTS]


def test_standing_aside_nests(monkeypatch):
    monkeypatch.setattr(route, "_interleaved", lambda config: True)
    with route.stand_aside():
        with route.stand_aside():
            assert _run(_call()) is FallbackReason.OUT_OF_CONTRACT
        assert _run(_call()) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize(
    ("hidden", "experts", "topk"),
    [(6144, EXPERTS, TOPK), (HIDDEN, 257, 9), (HIDDEN, EXPERTS, 6)],
    ids=["another hidden size", "another expert count", "another top-k"],
)
def test_another_models_moe_stays_on_sglang(monkeypatch, hidden, experts, topk):
    monkeypatch.setattr(route, "_interleaved", lambda config: True)
    monkeypatch.setattr(
        route, "fused_moe", SimpleNamespace(fallback_reason=lambda **kw: pytest.fail("asked the op"))
    )
    assert _run(_call(hidden=hidden, experts=experts, topk=topk)) is FallbackReason.OUT_OF_CONTRACT
