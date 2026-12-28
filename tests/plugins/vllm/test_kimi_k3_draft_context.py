# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's DSpark context projection split over the TP ranks (CPU): the route on
``K3DSparkForCausalLM.combine_hidden_states``. vLLM's layers, its GEMM and the TP group are stand-ins; every test
uses a draft model of its own, which the route keys its check by."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3.draft_context import api

CALLEE = "vllm.models.kimi_k3.nvidia.dspark_mla.K3DSparkForCausalLM.combine_hidden_states"
(ROUTE,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

TP, IN, OUT = 4, 96, 32
BF16 = torch.bfloat16


class Unquantized:
    pass


class Projection:
    def __init__(self):
        generator = torch.Generator().manual_seed(1)
        self.weight = (torch.randn(OUT, IN, generator=generator) * 0.1).to(BF16)
        self.bias, self.quant_method = None, Unquantized()

    def __call__(self, x):
        return (x.float() @ self.weight.float().T).to(BF16)


class Draft:
    """K3DSparkForCausalLM as the route reads it."""

    def __init__(self):
        self.model = SimpleNamespace(context_proj=Projection(), context_norm=lambda x: x * 0.5)

    def native(self, x):
        return self.model.context_norm(self.model.context_proj(x))


@pytest.fixture
def vllm(monkeypatch):
    """The TP group (rank 1 of TP), vLLM's GEMM, its own combine_hidden_states, no graph being captured. The group's
    all-gather puts every rank's columns of the last GEMM's rows side by side (``skew`` moves rank 0's)."""
    state = SimpleNamespace(rows=None, weight=None, capturing=False, gathers=0, skew=0.0, checked=[])

    def gemm(x, weight):
        state.rows = x
        return (x.float() @ weight.float().T).to(BF16)

    def all_gather(shard, dim):
        state.gathers += 1
        width = OUT // TP
        parts = [
            (state.rows.float() @ state.weight[r * width : (r + 1) * width].float().T).to(BF16)
            for r in range(TP)
        ]
        parts[0] = parts[0] + state.skew
        assert torch.equal(parts[1], shard)
        return torch.cat(parts, dim=-1)

    tp = SimpleNamespace(world_size=TP, rank_in_group=1, cpu_group=None, all_gather=all_gather)
    modules = {
        "vllm": types.ModuleType("vllm"),
        "vllm.distributed": types.ModuleType("vllm.distributed"),
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.layers": types.ModuleType("vllm.model_executor.layers"),
        "vllm.model_executor.layers.linear": types.ModuleType("vllm.model_executor.layers.linear"),
        "aiter": types.ModuleType("aiter"),
        "aiter.tuned_gemm": types.ModuleType("aiter.tuned_gemm"),
    }
    modules["vllm.distributed"].get_tp_group = lambda: tp
    modules["vllm.model_executor.layers.linear"].UnquantizedLinearMethod = Unquantized
    modules["aiter.tuned_gemm"].gemm_a16w16 = gemm
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)

    def native(draft, x):
        state.checked.append(x)
        return Draft.native(draft, x)

    monkeypatch.setattr(api, "original", lambda route: native)
    return state


def rows(n):
    return (torch.randn(n, IN, generator=torch.Generator().manual_seed(n)) * 0.2).to(BF16)


def serve(state, draft, x):
    state.weight = draft.model.context_proj.weight
    return ROUTE(draft, x)


def test_the_first_eager_call_checks_a_count_on_rows_of_its_own_and_a_capture_then_takes_the_split(vllm):
    draft, zeros = Draft(), torch.zeros(14, IN, dtype=BF16)
    assert torch.equal(serve(vllm, draft, zeros), draft.native(zeros))
    (probe,) = vllm.checked
    assert probe.shape == zeros.shape and probe.abs().max() > 0 and vllm.gathers == 2
    vllm.capturing = True
    x = rows(14)
    assert torch.equal(serve(vllm, draft, x), draft.native(x))
    assert vllm.gathers == 3 and len(vllm.checked) == 1


def test_rows_no_eager_call_checked_stay_vllms_in_a_capture(vllm):
    vllm.capturing = True
    assert serve(vllm, Draft(), rows(7)) is FallbackReason.NOT_WARMED
    assert vllm.gathers == 0


def test_rows_whose_split_is_not_vllms_stay_vllms_however_zero_the_call(vllm):
    vllm.skew = 100.0
    draft, x = Draft(), rows(7)
    assert serve(vllm, draft, torch.zeros(7, IN, dtype=BF16)) is FallbackReason.INACCURATE
    vllm.capturing = True
    assert serve(vllm, draft, x) is FallbackReason.INACCURATE


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("rows", FallbackReason.NO_WORKLOAD),
        ("width", FallbackReason.NO_WORKLOAD),
        ("dtype", FallbackReason.NO_WORKLOAD),
        ("quantized", FallbackReason.OUT_OF_CONTRACT),
        ("bias", FallbackReason.OUT_OF_CONTRACT),
        ("disabled", FallbackReason.DISABLED),
    ],
)
def test_each_condition_alone_keeps_vllms_projection(vllm, monkeypatch, change, reason):
    draft, x = Draft(), rows(7)
    if change == "rows":
        x = rows(65)
    elif change == "width":
        x = x[:, :-1]
    elif change == "dtype":
        x = x.float()
    elif change == "quantized":
        draft.model.context_proj.quant_method = object()
    elif change == "bias":
        draft.model.context_proj.bias = torch.zeros(OUT)
    else:
        monkeypatch.setattr(
            api.env, "disabled_contracts", lambda: frozenset({"kimi_k3_dspark_context_proj@1.0"})
        )
    assert serve(vllm, draft, x) is reason
    assert vllm.gathers == 0
