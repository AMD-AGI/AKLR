# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's prefill all-reduce entry (``prefill_ar``) inside a CUDA graph capture: the calls it takes there, and
what it leaves to vLLM without asking the TP group anything.

vLLM 0.35 replays a prefill step's graph segments (its breakable CUDA graphs): an all-reduce that stays vLLM's in the
capture stays vLLM's in every replay. The entry keeps, for the process, the TP group's verdict by width and the group
set up by kernel package; every test here makes its op's kernel a package of its own and clears the verdicts."""

import itertools
import sys
import types
from types import SimpleNamespace

import pytest
import torch

import aklr.plugins.vllm.models.kimi_k3.all_reduce as all_reduce_pkg
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.models.kimi_k3 import prefill_ar

TP, HIDDEN, ROWS = 8, 7168, 4
BF16 = torch.bfloat16
SERIAL = itertools.count(1)


class Op:
    """kimi_k3_all_reduce as the entry sees it: what its dispatcher answers (``reason``: None serves), the calls it
    was asked about (``asked``) and the calls it ran (``calls``); its out seven times its input, vLLM's eight."""

    def __init__(self):
        self.asked, self.calls, self.reason = [], [], None
        self.package = f"tests_prefill_ar_kernel_{next(SERIAL)}"

    def serving(self, inp, tp_size, codec):
        self.asked.append((tuple(inp.shape), tp_size, codec))
        if self.reason is not None:
            return self.reason
        return SimpleNamespace(misc={"module_name": f"{self.package}.kernel"})

    def __call__(self, inp, tp_size, codec):
        if self.reason is not None:
            return self.reason
        self.calls.append((tuple(inp.shape), tp_size, codec))
        return inp * 7


@pytest.fixture
def vllm_tp(monkeypatch):
    """vLLM's TP group as the entry reads it: TP 8, one pipeline stage, its CPU group settable (``cpu_group``), its
    all-reduce eight times its input; whether a graph is being captured settable (``capturing``); the gathers the
    entry asks the CPU group for (``gathers``)."""
    tp = SimpleNamespace(rank_in_group=0, world_size=TP, cpu_group=None, capturing=False, gathers=[])
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: tp.capturing)

    def all_gather_object(out, obj, group=None):
        tp.gathers.append(obj)
        out[:] = [obj] * len(out)

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    envs = types.ModuleType("vllm.envs")
    envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS = 300
    vllm = types.ModuleType("vllm")
    vllm.envs = envs
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: tp
    distributed.get_pp_group = lambda: SimpleNamespace(world_size=1)
    distributed.tensor_model_parallel_all_reduce = lambda t: t * 8
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.envs", envs)
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    monkeypatch.setattr(ranks, "watch", lambda group, what, contract_id: None)
    monkeypatch.setattr(prefill_ar, "MIN_BYTES", ROWS * HIDDEN * 2)
    yield tp
    prefill_ar.kernel_group.cache_clear()


@pytest.fixture
def op(monkeypatch, vllm_tp):
    """The op at the int4 codec, its kernel's runtime a module of its own whose setup makes a group the entry can
    watch."""
    fake = Op()
    monkeypatch.setattr(prefill_ar, "CODEC", "int4")
    runtime = types.ModuleType(f"{fake.package}.runtime")
    runtime.setup = lambda cpu_group, rank, world, device: SimpleNamespace(wait_seconds=10)
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(all_reduce_pkg, "kimi_k3_all_reduce", fake)
    return fake


def rows(n=ROWS):
    return torch.ones(n, HIDDEN, dtype=BF16)


def test_as_shipped_the_prefill_all_reduces_stay_vllms(vllm_tp, monkeypatch):
    """The default codec is bf16: the entry takes no call, so each runs on vLLM's own path, and one that reached the
    entry anyway is the TP group's own all-reduce, with the op never asked."""
    fake = Op()
    monkeypatch.setattr(all_reduce_pkg, "kimi_k3_all_reduce", fake)
    x = rows()
    assert prefill_ar.CODEC == "bf16" and not prefill_ar.takes(ROWS, HIDDEN, BF16)
    assert torch.equal(prefill_ar.all_reduce(x, "o_proj"), x * 8)
    assert fake.asked == [] and fake.calls == [] and vllm_tp.gathers == []


def test_a_width_agreed_outside_a_capture_is_the_entrys_inside_one(vllm_tp, op):
    """The width's first call, outside a capture, agrees the TP group's verdict and sets the group up; inside a
    capture later the entry takes that width's calls and runs the op, so the graph replays AKLR's all-reduce."""
    x = rows()
    assert torch.equal(prefill_ar.all_reduce(x, "o_proj"), x * 7)
    vllm_tp.capturing = True
    assert prefill_ar.takes(ROWS, HIDDEN, BF16)
    assert torch.equal(prefill_ar.all_reduce(x, "o_proj"), x * 7)
    assert len(op.calls) == 2


@pytest.mark.parametrize("declined", [False, True], ids=["never_reached", "declined"])
def test_inside_a_capture_a_width_the_group_did_not_agree_on_is_not_the_entrys(vllm_tp, op, declined):
    """A width no eager call agreed to serve (none reached it, or the group declined it there): inside a capture the
    entry does not take it, so its call stays vLLM's, and it asks neither the dispatcher nor the TP group anything (a
    collective inside a capture would hang or be recorded into the graph)."""
    vllm_tp.cpu_group = "the TP group's CPU group"
    if declined:
        op.reason = FallbackReason.NO_WORKLOAD
        x = rows()
        assert torch.equal(prefill_ar.all_reduce(x, "o_proj"), x * 8)
    asked = (len(vllm_tp.gathers), len(op.asked))
    vllm_tp.capturing = True
    assert not prefill_ar.takes(ROWS, HIDDEN, BF16)
    assert (len(vllm_tp.gathers), len(op.asked)) == asked and op.calls == []
