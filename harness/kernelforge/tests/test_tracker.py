# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for experiment tracker."""

import json
import tempfile
from pathlib import Path

from kernel_agents.tracker import Experiment, ExperimentTracker


def test_create_experiment():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tmpdir)
        exp = tracker.create(
            task_id="test_gemm",
            backend="triton",
            fellow="triton-fellow",
            description="Test GEMM experiment",
            target_wall_ms=1.0,
            baseline_wall_ms=2.0,
            noise_floor_pct=0.5,
        )
        assert exp.experiment_id
        assert exp.task_id == "test_gemm"
        assert exp.backend == "triton"
        assert exp.noise_floor_pct == 0.5
        assert (Path(tmpdir) / f"{exp.experiment_id}.json").exists()


def test_log_iteration():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tmpdir)
        exp = tracker.create(task_id="test", backend="hip")

        it = tracker.log_iteration(
            exp.experiment_id,
            config={"BLOCK_M": 128, "BLOCK_N": 128},
            snr_db=35.0,
            wall_ms=1.5,
            wait_mfma_ratio=3.2,
            vgpr=240,
            decision="Try BLOCK_K=128",
        )
        assert it.iteration_id == 1
        assert it.snr_db == 35.0

        # Log another iteration
        it2 = tracker.log_iteration(
            exp.experiment_id,
            config={"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128},
            snr_db=34.5,
            wall_ms=1.2,
            decision="Improved. Try num_stages=3",
        )
        assert it2.iteration_id == 2

        # Verify persistence
        loaded = tracker.get(exp.experiment_id)
        assert len(loaded.iterations) == 2
        assert loaded.iterations[1].wall_ms == 1.2


def test_update_iteration_persists_agent_rationale():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tmpdir)
        exp = tracker.create(task_id="test", backend="flydsl")
        tracker.log_iteration(exp.experiment_id, wall_ms=1.5, decision="REVERT")

        tracker.update_iteration(
            exp.experiment_id,
            1,
            agent_rationale="try waves_per_eu=2",
            revert_reason="no speedup",
        )

        loaded = tracker.get(exp.experiment_id)
        assert loaded.iterations[0].agent_rationale == "try waves_per_eu=2"
        assert loaded.iterations[0].revert_reason == "no speedup"


def test_best_iteration():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tmpdir)
        exp = tracker.create(task_id="test", backend="hip", target_wall_ms=1.0)

        # Iteration 1: passes SNR, mediocre perf
        tracker.log_iteration(exp.experiment_id, snr_db=35.0, wall_ms=2.0)
        # Iteration 2: fails SNR — should be excluded from best
        tracker.log_iteration(exp.experiment_id, snr_db=15.0, wall_ms=0.5)
        # Iteration 3: passes SNR, best perf
        tracker.log_iteration(exp.experiment_id, snr_db=32.0, wall_ms=1.1)

        best = tracker.get_best(exp.experiment_id)
        assert best is not None
        assert best.iteration_id == 3
        assert best.wall_ms == 1.1


def test_reverted_measurements_never_become_best_or_plateau_evidence():
    exp = Experiment(experiment_id="test")
    exp.add_iteration(snr_db=40.0, wall_ms=1.0, decision="KEEP")
    exp.add_iteration(snr_db=40.0, wall_ms=0.1, decision="REVERT")
    exp.add_iteration(snr_db=40.0, wall_ms=1.0, decision="REVERT")

    assert exp.best_iteration().wall_ms == 1.0
    assert not exp.is_plateaued(n=2)


def test_plateau_detection():
    exp = Experiment(experiment_id="test")
    # Add 3 iterations with <2% variance
    exp.add_iteration(snr_db=30.0, wall_ms=1.00)
    exp.add_iteration(snr_db=31.0, wall_ms=0.99)
    exp.add_iteration(snr_db=30.5, wall_ms=0.995)
    assert exp.is_plateaued(n=3, threshold=0.02)

    # Add iteration with significant improvement → no longer plateaued
    exp.add_iteration(snr_db=30.0, wall_ms=0.80)
    assert not exp.is_plateaued(n=3, threshold=0.02)


def test_gate_check():
    exp = Experiment(experiment_id="test", target_wall_ms=1.0)
    assert not exp.is_gate_met()

    exp.add_iteration(snr_db=35.0, wall_ms=1.5)  # above target
    assert not exp.is_gate_met()

    exp.add_iteration(snr_db=35.0, wall_ms=0.9)  # below target
    assert exp.is_gate_met()


def test_speedup():
    exp = Experiment(experiment_id="test", baseline_wall_ms=2.0)
    exp.add_iteration(snr_db=30.0, wall_ms=1.0)
    assert exp.speedup_vs_baseline() == 2.0


def test_summary_table():
    exp = Experiment(
        experiment_id="test",
        target_wall_ms=1.0,
        baseline_wall_ms=2.0,
    )
    exp.add_iteration(snr_db=35.0, wall_ms=1.5, decision="initial")
    exp.add_iteration(snr_db=33.0, wall_ms=0.9, decision="optimized")

    table = exp.summary_table()
    assert "Iter" in table
    assert "0.900" in table
    assert "Gate (1.0 ms): MET" in table


def test_list_experiments():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = ExperimentTracker(tmpdir)
        tracker.create(task_id="exp1", backend="hip")
        tracker.create(task_id="exp2", backend="triton")

        exps = tracker.list_experiments()
        assert len(exps) == 2


def test_list_experiments_ignores_other_json_artifacts(tmp_path):
    tracker = ExperimentTracker(tmp_path)
    expected = tracker.create(task_id="decode", backend="flydsl")
    (tmp_path / "decode.roofline.json").write_text(
        json.dumps({"version": 1, "status": "engineering"})
    )
    (tmp_path / "decode.run.json").write_text(
        json.dumps({"version": 1, "task_id": "decode", "outcome": "reject"})
    )

    experiments = tracker.list_experiments()

    assert [experiment.experiment_id for experiment in experiments] == [
        expected.experiment_id
    ]
