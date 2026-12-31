# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Timing a driver: a driver past its time takes what it started with it, and only scored workloads are scored."""

from __future__ import annotations

import os
import math
import random
import statistics
import subprocess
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


# Each run of either kernel reads 6% slow every other time: the noise a 1.5% gain is lost in.
NOISY = """
import sys
from pathlib import Path
runs = Path(sys.argv[0]).with_name("runs")
n = int(runs.read_text()) if runs.is_file() else 0
runs.write_text(str(n + 1))
print(f"case_ms: m=16 {SCALE * (1.06 if n % 2 else 1.0)}")
"""
FAILS_ONCE = """
import sys
from pathlib import Path
failed = Path(sys.argv[0]).with_name("failed")
if not failed.is_file():
    failed.touch()
    sys.exit(1)
print("case_ms: m=16 2.0")
"""


def _run() -> dict:
    return {"rng": random.Random(0), "warmup": 1, "iters": 1, "deadline": time.monotonic() + 120, "timeout": 30}


def test_a_gain_inside_the_kept_kernels_own_noise_is_not_kept(tmp_path: Path):
    for name, scale in (("kept", 1.0), ("candidate", 0.985)):
        (tmp_path / f"{name}.py").write_text(f"SCALE = {scale}\n" + NOISY)
    run = _run()
    floor = timing.null_floor(tmp_path / "kept.py", **run)
    verdict = timing.paired_keep(tmp_path / "candidate.py", tmp_path / "kept.py", pairs=3, floor=floor, **run)
    assert floor > 0.02 and not verdict["kept"]


def test_a_run_that_fails_is_timed_again_in_a_fresh_process(tmp_path: Path):
    driver = tmp_path / "driver.py"
    driver.write_text(FAILS_ONCE)
    assert timing.paired_keep(driver, driver, pairs=2, floor=0.0, **_run())["scores"] == [1.0, 1.0]


def _git_workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "kernel.py").write_text("x = 1\n")
    (workspace / "driver.py").write_text("")
    for args in (
        ("init", "-q"),
        ("config", "user.name", "test"),
        ("config", "user.email", "test@local"),
        ("add", "-A"),
        ("commit", "-qm", "base"),
    ):
        subprocess.run(["git", "-C", str(workspace), *args], check=True)
    return workspace


def test_a_symlinked_bytecode_cache_is_removed_from_a_checkout(tmp_path: Path, monkeypatch):
    workspace = _git_workspace(tmp_path)
    trees = tmp_path / "trees"
    target = timing.checkout_tree(workspace, "HEAD", trees)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "altered.pyc").write_bytes(b"changed")
    (target / "__pycache__").symlink_to(outside, target_is_directory=True)
    assert timing.checkout_tree(workspace, "HEAD", trees) == target
    assert not (target / "__pycache__").exists()
    assert (outside / "altered.pyc").is_file()
    (target / "__pycache__").mkdir()
    monkeypatch.setattr(timing.shutil, "rmtree", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("denied")))
    with pytest.raises(timing.TimingError, match="bytecode cache"):
        timing.checkout_tree(workspace, "HEAD", trees)


def test_student_t_bound_uses_the_actual_degrees_of_freedom():
    scores = [1.0 + index / 1000 for index in range(10)]
    expected = statistics.fmean(scores) - 1.83311293265363 * statistics.stdev(scores) / math.sqrt(10)
    assert timing.bounds(scores)[0] == pytest.approx(expected)


def test_time_once_keeps_stdout_findings_before_noisy_stderr(tmp_path: Path):
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import sys\n"
        'print("aklr_findings: m=8 numeric_mismatch")\n'
        'print("allclose: False")\n'
        'print("warning " * 1000, file=sys.stderr)\n'
        "sys.exit(1)\n"
    )
    with pytest.raises(timing.TimingError) as caught:
        timing.time_once(driver, warmup=1, iters=1, timeout=30)
    assert "aklr_findings: m=8 numeric_mismatch" in str(caught.value)


def test_an_incomplete_checkout_is_refused_then_rebuilt(workspace: Path, tmp_path: Path):
    trees = tmp_path / "trees"
    target = timing.checkout_tree(workspace, "HEAD", trees)
    (target / "driver.py").unlink()
    with pytest.raises(timing.TimingError, match="driver.py"):
        timing.checkout_tree(workspace, "HEAD", trees)
    restored = timing.checkout_tree(workspace, "HEAD", trees)
    assert (restored / "driver.py").read_bytes() == (workspace / "driver.py").read_bytes()


def test_only_a_loss_can_stop_the_keep_trial_early(monkeypatch):
    scores = iter([1.01] * 3 + [0.97] * 2 + [0.98] * 3)
    monkeypatch.setattr(timing, "_pair", lambda *_args, **_kwargs: ({"a": 1.0}, {"a": 1.0}, next(scores)))
    first, second = [timing.paired_keep(Path("new"), Path("old"), pairs=3, floor=0, **_run()) for _ in range(2)]
    assert len(first["scores"]) == 5 and not first["kept"]
    assert len(second["scores"]) == 3 and not second["kept"]


def test_paired_scores_use_one_anchor_across_multiple_workloads(monkeypatch):
    rng = random.Random(825)
    first, second = Path("new"), Path("old")
    runs = {}
    monkeypatch.setattr(timing, "_arm", lambda name, driver, **kwargs: runs[driver])
    for _ in range(50):
        anchor = {str(i): rng.uniform(0.5, 10) for i in range(4)}
        for driver in first, second:
            runs[driver] = {k: rng.uniform(0.5, 10) for k in anchor}
        expected = timing.mean_case_speedup(anchor, runs[first]) / timing.mean_case_speedup(anchor, runs[second])
        result = timing.paired_keep(first, second, pairs=3, floor=0, rng=rng, anchor=anchor)
        assert result["lower"] == pytest.approx(expected)
        assert result["kept"] == (expected >= 1 + timing.MIN_MARGIN)
        assert timing.null_floor(first, rng=rng, anchor=anchor) == pytest.approx(0.0)


def test_a_failed_checkout_install_never_returns_a_stale_path(workspace: Path, tmp_path: Path, monkeypatch):
    def fail(*_):
        raise OSError("install failed")
    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(timing.TimingError, match="install failed"):
        timing.checkout_tree(workspace, "HEAD", tmp_path / "trees")


def test_screening_cannot_admit_a_candidate_rejected_by_five_pairs(monkeypatch):
    rng = random.Random(825)
    monkeypatch.setattr(timing, "_pair", lambda *a, **k: ({"a": 1.0}, {"a": 1.0}, next(observations)))
    for _ in range(500):
        sample = [rng.gauss(1.0009, 0.002) for _ in range(5)]
        observations = iter(sample)
        result = timing.paired_keep(Path("a"), Path("b"), pairs=3, floor=0.001, rng=rng)
        if result["kept"]:
            assert timing.bounds(sample)[0] >= 1.001
