# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's prefill all-reduce route (vLLM's ``CudaCommunicator.all_reduce`` under its TP group's
``_all_reduce_out_place``) on stand-ins of vLLM's TP group, its forward context and ``kimi_k3_all_reduce``: the op
on a MiniMax-M3 prefill step's rows, vLLM's own all-reduce on every other call."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3 import all_reduce, prefill_ar
from aklr.plugins.vllm.models.minimax_m3.prefill_ar import CODEC, MIN_BYTES, WIDTH, takes

DECLARED = {declared.callee: declared for declared in hook.routes()}
ROUTE = DECLARED["vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator.all_reduce"]
ROWS = -(-MIN_BYTES // (WIDTH * 2))  # the fewest rows the route takes


def _layer(module):
    """A stand-in of an attention layer whose class is defined in ``module``."""
    return type("Attention", (), {"__module__": module})()


@pytest.fixture
def tp(monkeypatch):
    """vLLM's TP group of 4 with its device communicator, a forward context of MiniMax-M3's attention layers, the
    group set up and the op as recorders."""
    state = {"layers": {"model.layers.0.self_attn": _layer("vllm.models.minimax_m3.amd.model")}, "op": None}
    comm = object()
    distributed = ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: SimpleNamespace(world_size=4, device_communicator=comm)
    forward = ModuleType("vllm.forward_context")
    forward.is_forward_context_available = lambda: True
    forward.get_forward_context = lambda: SimpleNamespace(no_compile_layers=state["layers"])
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", forward)
    monkeypatch.setattr(prefill_ar, "kernel_group", lambda device, width, codec: object())

    def op(inp, tp_size, codec):
        state["op"] = (inp, tp_size, codec)
        return inp + 1

    monkeypatch.setattr(all_reduce, "kimi_k3_all_reduce", op)
    return comm, state


def test_the_route_is_on_the_tp_groups_device_communicator_for_vllm_0_35():
    assert ROUTE.caller == "vllm.distributed.parallel_state.GroupCoordinator._all_reduce_out_place"
    assert ROUTE.versions == ("0.35.0",)


def test_a_minimax_prefill_all_reduce_takes_the_op_at_the_codec(tp):
    comm, state = tp
    x = torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16)
    out = ROUTE.route(comm, x)
    assert torch.equal(out, x + 1)
    inp, tp_size, codec = state["op"]
    assert inp is x and tp_size == 4 and codec == CODEC


@pytest.mark.parametrize(
    "rows, width, dtype",
    [(ROWS - 1, WIDTH, torch.bfloat16), (ROWS, 7168, torch.bfloat16), (ROWS, WIDTH, torch.float32)],
    ids=["under 64 MiB", "another width", "float32"],
)
def test_another_all_reduce_stays_vllms(tp, rows, width, dtype):
    comm, state = tp
    assert ROUTE.route(comm, torch.zeros(rows, width, dtype=dtype)) is FallbackReason.OUT_OF_CONTRACT
    assert state["op"] is None


def test_another_models_all_reduce_stays_vllms(tp):
    comm, state = tp
    state["layers"] = {"model.layers.0.self_attn": _layer("vllm.models.glm5.amd.model")}
    assert ROUTE.route(comm, torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16)) is FallbackReason.OUT_OF_CONTRACT
    assert state["op"] is None


def test_another_groups_all_reduce_stays_vllms(tp):
    _, state = tp
    assert (
        ROUTE.route(object(), torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16))
        is FallbackReason.OUT_OF_CONTRACT
    )
    assert state["op"] is None


def test_a_width_the_tp_group_declines_stays_vllms(tp, monkeypatch):
    comm, state = tp
    monkeypatch.setattr(prefill_ar, "kernel_group", lambda device, width, codec: None)
    assert ROUTE.route(comm, torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16)) is FallbackReason.NO_WORKLOAD
    assert state["op"] is None


def test_a_rank_whose_dispatcher_declines_an_agreed_call_raises(tp, monkeypatch):
    comm, _ = tp
    monkeypatch.setattr(
        all_reduce, "kimi_k3_all_reduce", lambda inp, tp_size, codec: FallbackReason.NO_WORKLOAD
    )
    with pytest.raises(RuntimeError, match="declines"):
        ROUTE.route(comm, torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16))


def test_takes_only_eager_calls_with_the_contract_on(monkeypatch):
    x = torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16)
    assert takes(x, 4)
    assert not takes(x, 8)
    monkeypatch.setattr(env, "disabled_contracts", lambda: frozenset({"kimi_k3_all_reduce@1.0"}))
    assert not takes(x, 4)
    monkeypatch.undo()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not takes(x, 4)
