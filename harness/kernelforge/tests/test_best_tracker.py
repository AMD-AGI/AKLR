# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for run-mode best-kernel tracking.

Run mode has no revert, so the on-disk kernel at exit can be slower than the best it
measured. The tracker must keep the fastest verified kernel and restore it on exit.
"""

from __future__ import annotations

from kernel_agents.orchestrator.best_tracker import BestKernelTracker


def test_restore_best_when_final_drifts(tmp_path):
    # Sequence where the LAST recorded kernel is the slowest (the on-disk drift case).
    t = BestKernelTracker()
    t.record("A: 6us", 6.0)      # fast
    t.record("B: 9us", 9.0)      # slower
    t.record("C: 20us", 20.0)    # final on disk — worst
    assert t.best_ms == 6.0 and t.best_src == "A: 6us"

    kf = tmp_path / "kernel.py"
    kf.write_text("C: 20us")     # whatever drifted onto disk
    assert t.restore_to(kf) is True
    assert kf.read_text() == "A: 6us"   # restored to the fastest verified kernel


def test_ignores_broken_and_none_and_zero():
    t = BestKernelTracker()
    assert t.record("good", 8.0) is True
    assert t.record("broken", None, correct=False) is False   # failed correctness
    assert t.record("nobench", None) is False                 # unbenchable
    assert t.record("bad", 0.0) is False                      # non-positive
    assert t.record("also-broken", 3.0, correct=False) is False
    assert t.best_ms == 8.0 and t.best_src == "good"          # best never overwritten


def test_record_returns_true_only_on_new_best():
    t = BestKernelTracker()
    assert t.record("k1", 10.0) is True     # first is a best
    assert t.record("k2", 12.0) is False    # slower
    assert t.record("k3", 9.5) is True      # new best
    assert t.record("k4", 9.5) is False     # tie is not strictly better
    assert t.best_ms == 9.5 and t.best_src == "k3"


def test_restore_noop_when_nothing_recorded(tmp_path):
    t = BestKernelTracker()
    kf = tmp_path / "kernel.py"
    kf.write_text("original")
    assert t.restore_to(kf) is False        # nothing to restore
    assert kf.read_text() == "original"     # file untouched
    assert t.has_best is False


def test_snapshot_written_on_each_new_best(tmp_path):
    snap = tmp_path / "kernel.py.best"
    t = BestKernelTracker(snapshot_path=str(snap))
    t.record("A: 6us", 6.0)
    assert snap.read_text() == "A: 6us"     # sidecar written immediately
    t.record("B: 9us", 9.0)                 # slower — no new best
    assert snap.read_text() == "A: 6us"     # sidecar unchanged
    t.record("C: 4us", 4.0)                 # new best
    assert snap.read_text() == "C: 4us"     # sidecar advanced


def test_best_survives_early_exit(tmp_path):
    # Simulate a hard kill: record a best, snapshot persists, but restore_to is NEVER called
    # (the exit handler was bypassed). Recovery from the sidecar must still restore the best.
    snap = tmp_path / "kernel.py.best"
    kf = tmp_path / "kernel.py"
    kf.write_text("drifted-or-mid-edit")    # whatever was on disk when killed
    t = BestKernelTracker(snapshot_path=str(snap))
    t.record("BEST: 5us", 5.0)
    del t                                    # process died; in-memory tracker gone
    assert BestKernelTracker.recover(str(snap), str(kf)) is True
    assert kf.read_text() == "BEST: 5us"


def test_recover_noop_without_snapshot(tmp_path):
    kf = tmp_path / "kernel.py"
    kf.write_text("original")
    assert BestKernelTracker.recover(str(tmp_path / "missing.best"), str(kf)) is False
    assert kf.read_text() == "original"
    # an empty snapshot is also ignored (never clobber the kernel with nothing)
    empty = tmp_path / "empty.best"
    empty.write_text("   \n")
    assert BestKernelTracker.recover(str(empty), str(kf)) is False
    assert kf.read_text() == "original"
