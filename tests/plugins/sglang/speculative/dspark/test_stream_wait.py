# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The forward stream's wait for the scheduler's stream (speculative/dspark's api, its shared-read event route, sglang
1.0.0), on stand-in streams and events: the host waits for the event first and for a bounded time, the device wait is
always asked for, on the event of that call, an event recorded into a graph is not queried, and only
DeepSeek-V4.1-Flash's DSpark runners with the WAR barrier off take it."""

import contextlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.plugins.sglang import hook
from aklr.plugins.sglang.speculative.dspark import api

_RUNNER = "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner"
ROUTES = {declared.target: declared.route for declared in hook.routes()}
PUBLISH_READ_DONE = ROUTES[f"{_RUNNER}._publish_read_done"]
SGLANG_S = object()  # what sglang's own call returns


class Event:
    """An event that is complete from the query after ``polls`` others on; ``None``: never."""

    def __init__(self, polls):
        self.polls, self.queries = polls, 0

    @property
    def complete(self):
        return self.polls is not None and self.queries > self.polls

    def query(self):
        self.queries += 1
        assert self.queries < 1000, "waits for ever"
        return self.complete


class Stream:
    """A stream that records ``event`` and keeps the waits issued on it: the event, and whether it was seen complete."""

    def __init__(self, event=None, recording=False):
        self.event, self.recording, self.waits = event, recording, []

    def record_event(self):
        return self.event

    def wait_event(self, event):
        self.waits.append((event, event.complete))

    def wait_stream(self, other):
        self.wait_event(other.record_event())


@pytest.fixture
def sglang(monkeypatch):
    """ROCm, a process that built DeepSeek-V4.1-Flash, the WAR barrier off, a clock that moves by 1 us a look."""
    state = SimpleNamespace(barrier=False, current=None, now=0.0)

    @contextlib.contextmanager
    def current(stream):
        before, state.current = state.current, stream
        yield
        state.current = before

    def perf_counter():
        state.now += 1e-6
        return state.now

    utils = ModuleType("sglang.srt.managers.utils")
    utils.is_war_barrier_enabled = lambda: state.barrier
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    monkeypatch.setattr(torch.version, "hip", "7.15")
    monkeypatch.setattr(torch.cuda, "stream", current)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.current.recording)
    monkeypatch.setattr(api, "serves_flash", lambda: True)
    monkeypatch.setattr(api, "time", SimpleNamespace(perf_counter=perf_counter))
    return state


def forward_stream(spec_algorithm="DSPARK"):
    """The forward stream of a runner after a replay, and what the replay's shared-read event route returned."""
    spec = SimpleNamespace(is_dspark=lambda: spec_algorithm == "DSPARK")
    forward = Stream()
    model_runner = SimpleNamespace(spec_algorithm=spec, forward_stream=forward, shared_read_done_event=None)
    returned = PUBLISH_READ_DONE(
        lambda self, in_graph: SGLANG_S, SimpleNamespace(model_runner=model_runner), False
    )
    return forward, returned


@pytest.mark.parametrize("polls", [0, 3])
def test_the_device_wait_is_issued_once_the_event_is_complete(sglang, polls):
    forward, _ = forward_stream()
    scheduler = Stream(Event(polls))
    forward.wait_stream(scheduler)
    assert forward.waits == [(scheduler.event, True)]


def test_an_event_still_pending_after_the_host_s_time_is_waited_for_on_the_device(sglang):
    forward, _ = forward_stream()
    scheduler = Stream(Event(None))
    forward.wait_stream(scheduler)
    assert forward.waits == [(scheduler.event, False)]
    assert 90 <= scheduler.event.queries <= 110  # 100 us, a query each


def test_a_stream_does_not_wait_for_itself_on_the_host(sglang):
    forward, _ = forward_stream()
    forward.event = Event(None)
    forward.wait_stream(forward)
    assert forward.event.queries == 0
    assert forward.waits == [(forward.event, False)]


def test_an_event_recorded_into_a_graph_is_waited_for_and_not_queried(sglang):
    forward, _ = forward_stream()
    second = Stream(Event(None), recording=True)
    forward.wait_stream(second)
    assert second.event.queries == 0
    assert forward.waits == [(second.event, False)]


@pytest.mark.parametrize(
    ("hip", "spec_algorithm", "barrier", "taken"),
    [
        ("7.15", "DSPARK", False, True),
        (None, "DSPARK", False, False),
        ("7.15", "EAGLE3", False, False),
        ("7.15", "DSPARK", True, False),
    ],
)
def test_only_dspark_runners_with_the_barrier_off_wait_on_the_host(
    sglang, monkeypatch, hip, spec_algorithm, barrier, taken
):
    monkeypatch.setattr(torch.version, "hip", hip)
    sglang.barrier = barrier
    forward, returned = forward_stream(spec_algorithm)
    assert returned is (None if taken else SGLANG_S)
    scheduler = Stream(Event(2))
    forward.wait_stream(scheduler)
    # sglang's own wait does not look whether the event is complete
    assert forward.waits == [(scheduler.event, taken)]
