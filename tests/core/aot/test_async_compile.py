# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
import time
from threading import Event, Thread

import pytest

from aklr.core.aot.async_compile import AsyncCompile


def test_submit_returns_a_future_holding_the_result_after_wait():
    with AsyncCompile(2) as compile:
        future = compile.submit("unit", pow, 2, exp=10)
        compile.wait()
        assert future.done()
    assert future.result() == 1024


def test_a_repeated_key_returns_the_first_future_without_running_again():
    calls = []
    with AsyncCompile(2) as compile:
        first = compile.submit("unit", calls.append, "first")
        again = compile.submit("unit", calls.append, "again")
        compile.wait()
    assert again is first
    assert calls == ["first"]


def test_submit_at_capacity_returns_at_once_and_a_repeated_key_finds_the_first_future():
    started, release = Event(), Event()
    seen = {}

    def busy():
        started.set()
        release.wait()

    with AsyncCompile(1) as compile:
        first = compile.submit("busy", busy)
        started.wait()

        def submit(key):
            future = compile.submit(key, int)
            seen[key] = (future, first.done(), future.running())

        threads = [Thread(target=submit, args=(key,)) for key in ("next", "busy")]
        for thread in threads:
            thread.start()
        try:
            for thread in threads:
                thread.join(timeout=5)
        finally:
            release.set()
            for thread in threads:
                thread.join()
    queued, busy_done, queued_running = seen["next"]
    assert (busy_done, queued_running) == (False, False)
    assert queued is not first
    assert seen["busy"][:2] == (first, False)
    assert queued.result() == 0


def test_wait_raises_the_first_failure_after_every_unit_finished():
    finished = []
    with AsyncCompile(2) as compile:
        compile.submit("broken", int, "not a number")
        compile.submit("fine", finished.append, "fine")
        with pytest.raises(ValueError, match="not a number"):
            compile.wait()
        assert finished == ["fine"]


def test_leaving_the_block_finishes_running_work_then_refuses_new_units():
    with pytest.raises(LookupError, match="body failed"), AsyncCompile(1) as compile:
        future = compile.submit("unit", time.sleep, 0.05)
        raise LookupError("body failed")
    assert future.done()
    for key in ("unit", "later", "later"):
        with pytest.raises(RuntimeError, match="AsyncCompile is closed"):
            compile.submit(key, int)
