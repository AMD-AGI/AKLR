# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the route of an op that vLLM's TP ranks call together decides with (``aklr.plugins.vllm.ranks``): verdicts
every rank of the TP group's CPU group gets alike, and the watch that stops a step once a rank gave up a wait."""

import functools
import gc
import sys
import types
import weakref
from types import SimpleNamespace

import pytest
import torch

import aklr.plugins.vllm as plugin
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import ranks

GROUP = object()


class Op:
    """An op as the helpers see it: what its dispatcher answers (``serving``: a reason, else the kernel that serves),
    what a call returns, and how often each was asked."""

    def __init__(self, serving=None, out=None):
        self.asked, self.calls = 0, 0
        self.answer, self.out = serving, out

    def serving(self, *args, **kwargs):
        self.asked += 1
        if self.answer is not None:
            return self.answer
        return SimpleNamespace(misc={"module_name": "tests_ranks_kernel.kernel"})

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.out


@pytest.fixture
def peers(monkeypatch):
    """A CPU group of three ranks, this one rank 0: ``answers`` holds what ranks 1 and 2 put into the next
    collective, ``gathered`` what this rank put into each."""
    state = SimpleNamespace(answers=[None, None], gathered=[])

    def all_gather_object(object_list, obj, group=None):
        assert group is GROUP
        state.gathered.append(obj)
        object_list[:] = [obj, *state.answers]

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 3)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    return state


def test_alone_a_rank_decides_without_a_collective(peers):
    assert ranks.all_ranks(True, None) and not ranks.all_ranks(False, None)
    assert peers.gathered == []


def test_every_rank_of_a_group_gets_the_groups_verdict(peers):
    peers.answers = [True, True]
    assert ranks.all_ranks(True, GROUP)
    peers.answers = [True, False]
    assert not ranks.all_ranks(True, GROUP)
    peers.answers = [True, True]
    assert not ranks.all_ranks(False, GROUP)
    assert peers.gathered == [True, True, False]


def test_where_a_peer_declines_every_rank_gets_that_ranks_reason(peers):
    """This rank's dispatcher serves; the first rank, in rank order, whose declines decides, and the verdict is
    kept for the key's later calls."""
    op, verdicts = Op(), {}
    peers.answers = [FallbackReason.NO_WORKLOAD.value, FallbackReason.NOT_QUALIFIED.value]
    assert ranks.agreed(op, (), {}, "key", GROUP, verdicts) == (FallbackReason.NO_WORKLOAD, None)
    assert peers.gathered == [None]
    assert ranks.agreed(op, (), {}, "key", GROUP, verdicts) == (FallbackReason.NO_WORKLOAD, None)
    assert op.asked == 1 and len(peers.gathered) == 1


def test_where_every_rank_serves_the_verdict_is_the_kernels_package(peers):
    op, verdicts = Op(), {}
    assert ranks.agreed(op, (), {}, "key", GROUP, verdicts) == (None, "tests_ranks_kernel")
    assert ranks.agreed(op, (), {}, "key", None, verdicts) == (None, "tests_ranks_kernel")
    assert op.asked == 1


@pytest.mark.parametrize("who", ["this rank", "a peer"])
def test_a_point_that_is_not_warmed_is_asked_again(peers, who):
    """NOT_WARMED is a verdict for this call alone: a Point warms at its first eager call."""
    op, verdicts = Op(), {}
    if who == "this rank":
        op.answer = FallbackReason.NOT_WARMED
    else:
        peers.answers = [None, FallbackReason.NOT_WARMED.value]
    assert ranks.agreed(op, (), {}, "key", GROUP, verdicts) == (FallbackReason.NOT_WARMED, None)
    assert verdicts == {}
    op.answer, peers.answers = None, [None, None]
    assert ranks.agreed(op, (), {}, "key", GROUP, verdicts) == (None, "tests_ranks_kernel")
    assert op.asked == 2 and "key" in verdicts


def test_a_rank_that_declines_an_agreed_call_raises():
    """The other ranks have launched the kernel and wait for this one."""
    out = torch.zeros(1)
    assert ranks.served(Op(out=out), (), {}, "an op", "an_op@1.0") is out
    with pytest.raises(RuntimeError, match=r"an op: this rank's dispatcher declines \(not_qualified\)"):
        ranks.served(Op(out=FallbackReason.NOT_QUALIFIED), (), {}, "an op", "an_op@1.0")


def test_an_operand_off_the_dispatchers_alignment_is_copied():
    on = torch.zeros(64, dtype=torch.uint8)
    off = on[1:]
    kept, copied = ranks.aligned(on, off)
    assert kept is on and copied is not off and torch.equal(copied, off)
    assert copied.data_ptr() % ranks.ALIGN == 0


def test_a_missing_reduction_does_not_agree():
    theirs = torch.randn(4, 64).to(torch.bfloat16)
    assert ranks.agrees(theirs, theirs)
    assert ranks.agrees((theirs.float() * (1 + 2.0**-9)).to(torch.bfloat16), theirs)
    assert not ranks.agrees(theirs / 8, theirs)


def test_rows_whose_squares_overflow_float32_are_still_compared():
    """A row of 2**68 squares past float32's range: a zero or doubled row must still not agree."""
    theirs = torch.full((2, 64), 2.0**68, dtype=torch.bfloat16)
    assert ranks.agrees(theirs, theirs)
    assert not ranks.agrees(torch.zeros_like(theirs), theirs)
    assert not ranks.agrees(theirs * 2, theirs)


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_an_out_that_is_not_finite_does_not_agree(bad):
    theirs = torch.randn(4, 64).to(torch.bfloat16)
    ours = theirs.clone()
    ours[1, 3] = bad
    assert not ranks.agrees(ours, theirs) and not ranks.agrees(theirs, ours)


class Hip:
    """The kernel runtime's copy of a group's FAILED word to the host."""

    def __init__(self):
        self.failed = 0

    def copy_word(self, host, word, stream):
        host[0] = self.failed


@pytest.fixture
def runtime(monkeypatch):
    """A kernel package's runtime, whose ``setup`` hands out a group state and keeps it as the device's (``GROUPS``,
    as the kernel's runtime does; ``default_group`` its cached group over torch.distributed's default group;
    ``every_rank_compiled`` its barrier after a build's first launch, cached by group and build); vLLM's TP group; no
    graph being captured; no step watch but the test's."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    tp = SimpleNamespace(rank_in_group=0, world_size=8, cpu_group=None)
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: tp
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    module = types.ModuleType("tests_ranks_kernel.runtime")
    module.setups, module.state = [], SimpleNamespace(hip=Hip(), failed_word=0, peer_table=torch.zeros(1))
    module.GROUPS = {}

    def setup(cpu_group, rank, world, device):
        if device in module.GROUPS:
            return module.GROUPS[device]
        module.setups.append((cpu_group, rank, world, device))
        if module.state is not None:
            module.GROUPS[device] = module.state
        return module.state

    module.setup = setup
    module.default_group = functools.cache(lambda device_index: setup(None, 0, 8, torch.device("cpu")))
    module.every_rank_compiled = functools.cache(lambda group, launch: None)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(plugin, "AFTER_STEP", [])
    groups: dict = {}
    yield module, groups
    ranks.forget(groups)


def test_a_group_is_set_up_once_and_watched_after_every_step(runtime):
    module, groups = runtime
    device = torch.device("cpu")
    first = ranks.group(device, "tests_ranks_kernel", groups, "an op", "an_op@1.0")
    assert (
        first is module.state
        and ranks.group(device, "tests_ranks_kernel", groups, "an op", "an_op@1.0") is first
    )
    assert module.setups == [(None, 0, 8, device)] and plugin.AFTER_STEP == [ranks.after_step]
    ranks.after_step()()  # no rank gave up: the step's check passes
    module.state.hip.failed = 1
    with pytest.raises(RuntimeError, match="an op: a TP rank gave up an in-kernel wait"):
        ranks.after_step()()


def test_a_group_that_cannot_be_set_up_is_not_watched(runtime):
    module, groups = runtime
    module.state = None
    assert ranks.group(torch.device("cpu"), "tests_ranks_kernel", groups, "an op", "an_op@1.0") is None
    assert plugin.AFTER_STEP == [] and ranks.after_step() is None


def test_a_forgotten_group_is_no_longer_watched(runtime):
    module, groups = runtime
    ranks.group(torch.device("cpu"), "tests_ranks_kernel", groups, "an op", "an_op@1.0")
    module.state.hip.failed = 1
    ranks.forget(groups)
    assert groups == {} and ranks.after_step() is None


def test_a_forgotten_group_is_set_up_anew_by_its_kernels_runtime(runtime):
    """After a reload the next call gets a new group, not the runtime's old one with its peer mappings and FAILED
    word: the runtime's group of the device and its cached default group are forgotten too."""
    module, groups = runtime
    device = torch.device("cpu")
    old = ranks.group(device, "tests_ranks_kernel", groups, "an op", "an_op@1.0")
    assert module.default_group(0) is old
    ranks.forget(groups)
    assert module.GROUPS == {} and module.default_group.cache_info().currsize == 0
    module.state = SimpleNamespace(hip=Hip(), failed_word=0, peer_table=torch.zeros(1))
    assert ranks.group(device, "tests_ranks_kernel", groups, "an op", "an_op@1.0") is module.state
    assert len(module.setups) == 2


def test_a_forgotten_group_is_freed(runtime):
    """Nothing of the kernel's runtime keeps a forgotten group, so its device memory goes: not the cache of its
    barrier after a build's first launch, whose key is the group."""

    class State:
        hip, failed_word, peer_table = Hip(), 0, torch.zeros(1)

    module, groups = runtime
    module.state = State()
    state = weakref.ref(ranks.group(torch.device("cpu"), "tests_ranks_kernel", groups, "an op", "an_op@1.0"))
    module.every_rank_compiled(state(), "a build")
    module.state = None
    ranks.forget(groups)
    gc.collect()
    assert state() is None


def test_a_runtime_without_the_barrier_is_forgotten_too(runtime):
    module, groups = runtime
    del module.every_rank_compiled
    ranks.group(torch.device("cpu"), "tests_ranks_kernel", groups, "an op", "an_op@1.0")
    ranks.forget(groups)
    assert groups == {} and module.GROUPS == {}


def test_inside_a_graph_capture_a_step_has_no_check(runtime, monkeypatch):
    module, groups = runtime
    ranks.group(torch.device("cpu"), "tests_ranks_kernel", groups, "an op", "an_op@1.0")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert ranks.after_step() is None
