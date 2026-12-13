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
from aklr.core.platform import env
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
    """The op, its kernel's runtime a module of its own whose setup makes a group the entry can watch."""
    fake = Op()
    runtime = types.ModuleType(f"{fake.package}.runtime")
    runtime.setup = lambda cpu_group, rank, world, device: SimpleNamespace(wait_seconds=10)
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(all_reduce_pkg, "kimi_k3_all_reduce", fake)
    return fake


def rows(n=ROWS):
    return torch.ones(n, HIDDEN, dtype=BF16)


def test_a_width_agreed_outside_a_capture_is_the_entrys_inside_one(vllm_tp, op):
    """The width's first call, outside a capture, agrees the TP group's verdict and sets the group up; inside a
    capture later the entry takes that width's calls and runs the op, so the graph replays AKLR's all-reduce."""
    x = rows()
    assert torch.equal(prefill_ar.all_reduce(x, "o_proj"), x * 7)
    vllm_tp.capturing = True
    assert prefill_ar.takes(ROWS, HIDDEN, BF16)
    assert torch.equal(prefill_ar.all_reduce(x, "o_proj"), x * 7)
    assert len(op.calls) == 2


def test_a_width_first_reached_inside_a_capture_stays_vllms_without_asking_the_group(vllm_tp, op):
    """A width no eager call agreed: inside a capture the entry does not take it, and a call that reaches it anyway
    is vLLM's all-reduce, with no question to the dispatcher or the TP group (a collective inside a capture would
    hang or be recorded into the graph)."""
    vllm_tp.capturing, vllm_tp.cpu_group = True, "the TP group's CPU group"
    x = rows()
    assert not prefill_ar.takes(ROWS, HIDDEN, BF16)
    assert torch.equal(prefill_ar.all_reduce(x, "o_proj"), x * 8)
    assert vllm_tp.gathers == [] and op.asked == [] and op.calls == []


def test_a_call_the_dispatcher_declines_inside_a_capture_stays_vllms(vllm_tp, op):
    """Of a width the group agreed, a call the dispatcher declines inside a capture (a Point no eager call warmed:
    not_warmed) is vLLM's all-reduce. Every rank warmed the same Points, so every rank declines it alike; outside a
    capture the agreed width's calls are the op's."""
    x = rows()
    prefill_ar.all_reduce(x, "o_proj")
    vllm_tp.capturing = True
    op.reason = FallbackReason.NOT_WARMED
    assert torch.equal(prefill_ar.all_reduce(x, "o_proj"), x * 8)
    assert len(op.calls) == 1


def test_while_exporting_a_declined_width_is_not_counted_inside_a_capture(vllm_tp, op, monkeypatch):
    """While exporting, each eager call of a width the group declined still reaches the dispatcher, so the export
    counts it; a call inside a capture does not (the capture is no call the model makes, and its replays reach no
    Python), and stays vLLM's."""
    monkeypatch.setenv("AKLR_EXPORT", "1")
    env.reset_cache("AKLR_EXPORT")
    op.reason = FallbackReason.NO_WORKLOAD
    x = rows()
    prefill_ar.all_reduce(x, "o_proj")
    prefill_ar.all_reduce(x, "o_proj")
    asked = len(op.asked)
    assert asked == 2
    vllm_tp.capturing = True
    assert torch.equal(prefill_ar.all_reduce(x, "o_proj"), x * 8)
    assert len(op.asked) == asked
