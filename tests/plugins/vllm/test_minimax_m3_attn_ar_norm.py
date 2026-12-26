# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's attention all-reduce and norm route (``allreduce_gemma_rms_norm_mxfp8`` in
``MiniMaxM3DecoderLayer.forward``) on stand-ins of vLLM's TP group, forward context and dual-batch overlap: the calls
the op takes, its result as vLLM's function returns it, and every other call handed back to vLLM."""

import enum
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.minimax_m3.attn_ar_norm import api

H = 6144
MODEL = "vllm.models.minimax_m3.amd.model"
DECLARED = {declared.callee: declared for declared in hook.routes()}
ROUTE = DECLARED[f"{MODEL}.allreduce_gemma_rms_norm_mxfp8"]
# vllm/model_executor/layers/fused_allreduce_gemma_rms_norm.py, vLLM 0.35.0: the function the route stands in for
VLLM_PARAMS = ["hidden_states", "residual", "norm", "return_normed"]


class _Mode(enum.Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2


class _Op:
    """The op as a recorder: the dispatcher serves ``rows``, a call returns its four outputs."""

    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def serving(self, *args, **kwargs):
        if args[0].shape[0] not in self.rows:
            return FallbackReason.NO_WORKLOAD
        return SimpleNamespace(misc={"module_name": "pkg_attn_ar_norm.kernel"})

    def __call__(self, hidden_states, residual, norm_weight, **kwargs):
        self.calls.append(kwargs)
        n = hidden_states.shape[0]
        return (
            torch.zeros(n, H, dtype=torch.float8_e4m3fn),
            torch.zeros(n, H // 32, dtype=torch.uint8),
            torch.zeros(n, H, dtype=torch.bfloat16),
            torch.zeros(n, H, dtype=torch.bfloat16),
        )


@pytest.fixture
def step(monkeypatch):
    """vLLM's TP group of 4, a forward context in FULL mode without dual-batch overlap, the op serving 384 rows, and
    its kernel's runtime setting the group up."""
    state = {"mode": _Mode.FULL, "dbo": False, "setups": [], "watches": [], "events": []}
    tp = SimpleNamespace(cpu_group=None, rank_in_group=0, world_size=4)
    modules = {
        "vllm": {},
        "vllm.config": {"CUDAGraphMode": _Mode},
        "vllm.distributed": {"get_tp_group": lambda: tp},
        "vllm.forward_context": {
            "is_forward_context_available": lambda: True,
            "get_forward_context": lambda: SimpleNamespace(cudagraph_runtime_mode=state["mode"]),
        },
        "vllm.v1": {},
        "vllm.v1.worker": {},
        "vllm.v1.worker.ubatching": {"dbo_enabled": lambda: state["dbo"]},
        "pkg_attn_ar_norm": {},
        "pkg_attn_ar_norm.runtime": {
            "setup": lambda cpu, rank, world, device: (
                state["setups"].append(world) or state["events"].append("setup") or SimpleNamespace()
            ),
            # the runtime's peer table and FAILED word come with its first comm
            "comm": lambda group, hidden: state["events"].append(f"comm {hidden}"),
        },
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        api.ranks,
        "watch",
        lambda group, what, cid: state["watches"].append(cid) or state["events"].append("watch"),
    )
    op = _Op({384})
    monkeypatch.setattr(api, "minimax_m3_attn_ar_norm", op)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    yield op, state
    api.forget()


def _call(rows=384, return_normed=True):
    hidden = torch.zeros(rows, H, dtype=torch.bfloat16)
    residual = torch.zeros(rows, H, dtype=torch.bfloat16)
    norm = SimpleNamespace(weight=torch.zeros(H, dtype=torch.bfloat16), variance_epsilon=1e-6)
    return ROUTE.route(hidden, residual, norm, return_normed=return_normed)


def test_the_route_is_on_the_decoder_layers_binding_with_vllms_parameters_for_vllm_0_35():
    import inspect

    assert ROUTE.caller == f"{MODEL}.MiniMaxM3DecoderLayer.forward"
    assert ROUTE.versions == ("0.35.0", "0.36.0")
    assert list(inspect.signature(ROUTE.route).parameters) == VLLM_PARAMS


def test_a_c48_step_takes_the_op_and_returns_vllms_four_results(step):
    op, state = step
    out = _call()
    assert len(out) == 4
    x_q, x_scale, normed, residual_out = out
    assert x_q.shape == (384, H) and x_q.dtype == torch.float8_e4m3fn
    assert x_scale.shape == (384, H // 32) and x_scale.dtype == torch.uint8
    assert normed.shape == residual_out.shape == (384, H) and normed.dtype == torch.bfloat16
    assert op.calls == [{"tp_size": 4, "eps": 1e-6}]
    # the group is set up once, at the first call, its comm made before the watch reads it, and watched after every
    # step
    assert state["setups"] == [4] and state["watches"] == ["minimax_m3_attn_ar_norm@1.0"]
    assert state["events"] == ["setup", f"comm {H}", "watch"]
    _call()
    assert state["setups"] == [4] and len(op.calls) == 2


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"rows": 256}, FallbackReason.NO_WORKLOAD),
        ({"rows": 300}, FallbackReason.NO_WORKLOAD),
        ({"return_normed": False}, FallbackReason.OUT_OF_CONTRACT),
        ({"mode": _Mode.PIECEWISE}, FallbackReason.OUT_OF_CONTRACT),
        ({"dbo": True}, FallbackReason.OUT_OF_CONTRACT),
        ({"capturing": True}, FallbackReason.NOT_WARMED),
    ],
    ids=[
        "the glue's rows",
        "rows no schema lists",
        "a dense layer's call",
        "a piecewise graph's step",
        "a dual-batch overlap step",
        "first reached in a capture",
    ],
)
def test_another_call_stays_vllms(step, monkeypatch, change, reason):
    op, state = step
    state["mode"] = change.get("mode", _Mode.FULL)
    state["dbo"] = change.get("dbo", False)
    if change.get("capturing"):
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert _call(change.get("rows", 384), change.get("return_normed", True)) is reason
    assert op.calls == [] and state["setups"] == []


def test_a_row_count_the_dispatcher_declines_stays_vllms(step, monkeypatch):
    op, state = step
    monkeypatch.setattr(api, "minimax_m3_attn_ar_norm", _Op(set()))
    assert _call(384) is FallbackReason.NO_WORKLOAD
    assert state["setups"] == []
