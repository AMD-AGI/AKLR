# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
import os
import sys
import time
from pathlib import Path
from threading import Event, Lock, Thread

import pytest

from aklr.core.aot.async_compile import AsyncCompile, ProcessResult, available_resources, default_workers

GIB = 2**30


def test_submit_returns_a_future_holding_the_result_after_wait():
    with AsyncCompile(2) as compile:
        future = compile.submit("unit", pow, 2, exp=10)
        results = compile.wait()
        assert future.done()
    assert future.result() == 1024
    assert results == [1024]


def test_light_tasks_do_not_starve_a_waiting_heavy_task():
    started = []
    started_lock = Lock()
    release_first = Event()
    first_entered = Event()
    second_entered = Event()

    def first_heavy():
        first_entered.set()
        release_first.wait(timeout=10)
        return "h1"

    def second_heavy():
        second_entered.set()
        time.sleep(0.15)
        return "h2"

    def record(name):
        with started_lock:
            started.append(name)
        return name

    with AsyncCompile(4) as compile:
        compile.submit("h1", first_heavy, slots=2)
        compile.submit("h2", second_heavy, slots=2)
        assert first_entered.wait(timeout=5) and second_entered.wait(timeout=5)
        compile.submit("h3", record, "h3", slots=2)
        time.sleep(0.05)
        for i in range(4):
            compile.submit(f"l{i}", record, f"l{i}", slots=1)
        release_first.set()
        compile.wait()
    assert started[0] == "h3", started


def test_a_repeated_key_returns_the_first_future_without_running_again():
    calls = []
    with AsyncCompile(2) as compile:
        first = compile.submit("unit", calls.append, "first")
        again = compile.submit("unit", calls.append, "again")
        results = compile.wait()
    assert again is first
    assert calls == ["first"]
    assert len(results) == 1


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


def test_one_worker_runs_the_units_in_the_order_they_were_submitted():
    order = []
    with AsyncCompile(1) as compile:
        for key in ("heaviest", "middle", "lightest"):
            compile.submit(key, lambda k=key: (order.append(k), k)[1])
        results = compile.wait()
    assert order == ["heaviest", "middle", "lightest"]
    assert results == ["heaviest", "middle", "lightest"]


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


class SlotMeter:
    """Units that hold their slots a moment and note the most slots held at once."""

    def __init__(self):
        self.lock = Lock()
        self.held = self.most = 0

    def unit(self, slots, fail=False):
        with self.lock:
            self.held += slots
            self.most = max(self.most, self.held)
        time.sleep(0.05)
        with self.lock:
            self.held -= slots
        if fail:
            raise RuntimeError("the unit failed")
        return slots


def test_units_of_several_slots_run_only_as_many_at_once_as_the_workers_hold():
    meter = SlotMeter()
    with AsyncCompile(4) as compile:
        futures = [compile.submit(index, meter.unit, 2, slots=2) for index in range(6)]
        results = compile.wait()
    assert results == [future.result() for future in futures] == [2] * 6
    assert meter.most == 4


def test_units_of_one_slot_fill_what_a_larger_unit_leaves_and_never_more():
    meter = SlotMeter()
    with AsyncCompile(4) as compile:
        for index in range(3):
            compile.submit(("heavy", index), meter.unit, 3, slots=3)
        for index in range(8):
            compile.submit(("light", index), meter.unit, 1)
        compile.wait()
    assert meter.most == 4


def test_a_unit_asking_more_slots_than_the_workers_runs_alone():
    meter = SlotMeter()
    with AsyncCompile(2) as compile:
        big = compile.submit("big", meter.unit, 2, slots=10)
        small = compile.submit("small", meter.unit, 1, slots=0)
        compile.wait()
    assert (big.result(), small.result()) == (2, 1)
    assert meter.most == 2


def test_a_failed_unit_gives_its_slots_back():
    meter = SlotMeter()
    with AsyncCompile(2) as compile:
        failed = compile.submit("failed", meter.unit, 2, True, slots=2)
        after = [compile.submit(index, meter.unit, 2, slots=2) for index in range(2)]
        with pytest.raises(RuntimeError, match="the unit failed"):
            compile.wait()
    assert isinstance(failed.exception(), RuntimeError)
    assert [future.result(timeout=5) for future in after] == [2, 2]


def python(code, *args):
    return [sys.executable, "-c", code, *map(str, args)]


def test_async_compile_has_no_redundant_submit_subprocess_wrapper():
    assert not hasattr(AsyncCompile, "submit_subprocess")


def test_a_subprocess_ends_in_its_exit_status_and_its_log(tmp_path):
    log = tmp_path / "unit.log"
    with AsyncCompile(2) as compile:
        done = compile.submit(
            "done", compile.run_subprocess, "done", python("print('compiled')"), log_path=log
        )
        crashed = compile.submit(
            "crashed",
            compile.run_subprocess,
            "crashed",
            python("import sys; print('the compiler crashed'); sys.exit(3)"),
        )
        again = compile.submit("done", compile.run_subprocess, "done", python("import sys; sys.exit(9)"))
        results = compile.wait()
    assert again is done
    assert isinstance(done.result(), ProcessResult)
    assert results == [done.result(), crashed.result()]
    assert (done.result().key, done.result().returncode, done.result().timed_out) == ("done", 0, False)
    assert "compiled" in log.read_text() and "compiled" in done.result().log_tail
    assert crashed.result().returncode == 3 and "the compiler crashed" in crashed.result().log_tail
    assert done.result().elapsed_secs >= 0 and not done.result().not_started


def test_a_subprocess_gets_its_own_environment_and_session():
    code = (
        "import os, sys; sys.exit(0 if os.environ.get('UNIT') == '1' and os.getsid(0) == os.getpid() else 4)"
    )
    with AsyncCompile(1) as compile:
        future = compile.submit(
            "env", compile.run_subprocess, "env", python(code), env=os.environ | {"UNIT": "1"}
        )
    assert future.result().returncode == 0


def test_a_subprocess_past_its_timeout_is_killed_with_its_whole_process_group(tmp_path):
    child = tmp_path / "child.pid"
    code = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "open(sys.argv[1], 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    started = time.monotonic()
    with AsyncCompile(1) as compile:
        future = compile.submit("hung", compile.run_subprocess, "hung", python(code, child), timeout_secs=2)
    result = future.result()
    assert result.timed_out and result.returncode is None
    assert time.monotonic() - started < 30
    pid = int(child.read_text())
    for _ in range(50):
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except FileNotFoundError:
            break
        state = stat.rsplit(")", 1)[-1].split()[0]
        if state == "Z":
            break
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail(f"the hung unit's child {pid} outlived it")


def test_a_subprocess_that_cannot_start_ends_in_its_error(tmp_path):
    with AsyncCompile(1) as compile:
        future = compile.submit(
            "missing", compile.run_subprocess, "missing", [str(tmp_path / "no-such-program")]
        )
    result = future.result()
    assert result.returncode is None and "FileNotFoundError" in result.error


def test_no_subprocess_starts_once_the_budget_is_spent(tmp_path):
    marker = tmp_path / "ran"
    with AsyncCompile(1, budget_secs=0) as compile:
        future = compile.submit(
            "late",
            compile.run_subprocess,
            "late",
            python("open(__import__('sys').argv[1], 'w')", marker),
        )
    result = future.result()
    assert result.not_started and result.returncode is None
    assert not marker.exists()


def test_a_subprocess_timeout_is_cut_to_what_the_budget_leaves():
    started = time.monotonic()
    with AsyncCompile(1, budget_secs=1) as compile:
        future = compile.submit(
            "slow",
            compile.run_subprocess,
            "slow",
            python("import time; time.sleep(30)"),
            timeout_secs=600,
        )
    assert future.result().timed_out
    assert time.monotonic() - started < 20


AFFINITY = len(os.sched_getaffinity(0))


@pytest.mark.parametrize(
    ("files", "budget"),
    [
        ({"cpu.max": "200000 100000\n", "memory.max": "68719476736\n"}, (min(AFFINITY, 2), 64 * GIB)),
        ({"cpu.max": "max 100000\n", "memory.max": "max\n"}, (AFFINITY, 512 * GIB)),
        (
            {
                "cpu/cpu.cfs_quota_us": "150000\n",
                "cpu/cpu.cfs_period_us": "100000\n",
                "memory/memory.limit_in_bytes": "34359738368\n",
            },
            (1, 32 * GIB),
        ),
        (
            {
                "cpu/cpu.cfs_quota_us": "-1\n",
                "cpu/cpu.cfs_period_us": "100000\n",
                "memory/memory.limit_in_bytes": "9223372036854771712\n",
            },
            (AFFINITY, 512 * GIB),
        ),
        ({"cpu.max": "garbled\n", "memory.max": "unknown\n"}, (AFFINITY, 512 * GIB)),
        ({}, (AFFINITY, 512 * GIB)),
    ],
    ids=[
        "cgroup v2 limits",
        "cgroup v2 unlimited",
        "cgroup v1 limits",
        "cgroup v1 unlimited",
        "unreadable",
        "no cgroup",
    ],
)
def test_the_cpus_and_memory_are_the_tightest_known_limits(tmp_path, files, budget):
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: {1024 * GIB // 1024} kB\nMemAvailable: {512 * GIB // 1024} kB\n")
    assert available_resources(tmp_path, meminfo) == budget


@pytest.mark.parametrize(
    ("cpus", "memory", "workers"),
    [(64, 1024 * GIB, 8), (32, 1024 * GIB, 4), (64, 40 * GIB, 2), (4, 512 * GIB, 1), (2, 1 * GIB, 1)],
    ids=["cpu bound", "32 cpus", "memory bound", "few cpus", "at least one"],
)
def test_the_default_workers_fit_the_cpus_and_memory(cpus, memory, workers):
    assert default_workers(cpus, memory) == workers


def test_cancelled_queued_work_does_not_block_the_next_submission():
    release = Event()
    with AsyncCompile(1) as pool:
        first = pool.submit("first", release.wait, 10)
        assert pool.submit("cancelled", int, 1).cancel()
        last = pool.submit("last", int, 2)
        release.set()
        assert first.result(timeout=2)
        assert last.result(timeout=2) == 2
