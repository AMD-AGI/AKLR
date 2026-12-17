# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Timing a driver: a driver past its time takes what it started with it, and only scored workloads are scored."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from kernelforge.utils import timing

HANGS = """
import subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
Path(sys.argv[1]).write_text(str(child.pid))
print("started", flush=True)
time.sleep(600)
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    status = Path(f"/proc/{pid}/stat")
    return not (status.is_file() and status.read_text().split()[2] == "Z")


def test_a_driver_past_its_time_takes_what_it_started_with_it(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(timing, "_STACK_GRACE_SEC", 0.5)
    monkeypatch.setattr(timing, "_TERM_GRACE_SEC", 0.5)
    driver = tmp_path / "driver.py"
    driver.write_text(HANGS)
    pid_file = tmp_path / "child.pid"
    completed = timing.run_driver(driver, [str(pid_file)], timeout=2.0)
    assert completed.timed_out and "started" in completed.stdout
    child = int(pid_file.read_text())
    for _ in range(50):
        if not _alive(child):
            break
        time.sleep(0.1)
    assert not _alive(child)


def test_the_workloads_a_driver_tags_unscored_are_not_timed(tmp_path: Path):
    driver = tmp_path / "driver.py"
    driver.write_text('print("case_ms: m=8 1.0 unscored")\nprint("case_ms: m=16 2.0")\n')
    assert timing.time_once(driver, warmup=1, iters=1, timeout=30) == {"m=16": 2.0}


def test_paired_timing_starts_no_run_past_its_deadline(tmp_path: Path):
    driver = tmp_path / "driver.py"
    driver.write_text('print("case_ms: m=16 2.0")\n')
    with pytest.raises(timing.TimingError, match="deadline"):
        timing.time_pairs(driver, driver, pairs=1, warmup=1, iters=1, deadline=time.monotonic() - 1)
