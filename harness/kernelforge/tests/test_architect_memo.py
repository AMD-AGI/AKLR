# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the architect strategy memo."""

import json
import tempfile
from pathlib import Path

from kernel_agents.learning.architect_memo import (
    _load_experiments,
    _relevant_experiments,
    build_strategy_memo,
)


def _write_experiment(d: Path, exp_id: str, task_id: str, backend: str,
                      wall_ms: float | None, target_wall_ms: float | None = None,
                      baseline_wall_ms: float | None = None,
                      created_at: str = "2026-04-01T00:00:00") -> None:
    """Helper: persist a synthetic Experiment JSON the tracker can re-load."""
    body = {
        "experiment_id": exp_id,
        "task_id": task_id,
        "backend": backend,
        "fellow": "",
        "description": "",
        "target_wall_ms": target_wall_ms,
        "baseline_wall_ms": baseline_wall_ms,
        "created_at": created_at,
        "iterations": [],
    }
    if wall_ms is not None:
        body["iterations"].append({
            "iteration_id": 1,
            "timestamp": created_at,
            "config": {},
            "wall_ms": wall_ms,
            "snr_db": 40.0,        # always passes the 30 dB gate
            "passed_correctness": True,
            "pmc_diagnosis": "",
        })
    (d / f"{exp_id}.json").write_text(json.dumps(body))


def test_memo_empty_when_no_history():
    """No experiments, no tuning context → empty string (caller suppresses)."""
    with tempfile.TemporaryDirectory() as tmp:
        memo = build_strategy_memo(
            operation="attention_backward",
            shape={"M": 4096, "N": 4096},
            backends=["hip", "triton"],
            experiments_dir=Path(tmp),
        )
        assert memo == ""


def test_memo_includes_matching_experiments():
    """Memo lists experiments whose task_id contains the operation token."""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        _write_experiment(d, "exp-001", "sla_attention_backward", "hip",
                          wall_ms=33.84, created_at="2026-04-01")
        _write_experiment(d, "exp-002", "sla_attention_backward", "triton",
                          wall_ms=46.71, created_at="2026-04-02")
        _write_experiment(d, "exp-003", "gemm_fp16", "flydsl",
                          wall_ms=0.48, created_at="2026-04-03")

        memo = build_strategy_memo(
            operation="attention_backward",
            shape={"M": 4096},
            backends=["hip", "triton"],
            experiments_dir=d,
        )
        # The two SLA experiments match; gemm does not
        assert "sla_attention_backward" in memo
        assert "gemm_fp16" not in memo
        # Recommendation hint surfaces the lowest wall_ms backend
        assert "hip" in memo
        assert "33.840ms" in memo or "33.84" in memo


def test_memo_falls_back_to_recent_when_operation_unmatched():
    """If no experiment matches the operation name, surface recent ones
    instead of an empty memo — better signal than no signal.
    """
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        _write_experiment(d, "exp-1", "unrelated_op", "hip", wall_ms=1.0,
                          created_at="2026-04-01")
        _write_experiment(d, "exp-2", "different_thing", "triton", wall_ms=2.0,
                          created_at="2026-04-02")

        memo = build_strategy_memo(
            operation="rare_unique_operation_name",
            shape={},
            backends=["hip"],
            experiments_dir=d,
        )
        # Fallback engaged: recent experiments included as generic context
        assert "unrelated_op" in memo or "different_thing" in memo
        # And the header makes the no-match status honest, not misleading
        assert "no operation-name match" in memo
        # No recommendation hint when the fallback list isn't a real match
        assert "Recommendation hint" not in memo


def test_memo_ignores_corrupt_experiment_files():
    """A malformed JSON file must not break dispatch — silently skip it."""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        _write_experiment(d, "good", "moe_gemm", "hip", wall_ms=0.5)
        (d / "bad.json").write_text("{ not valid json")
        (d / "incomplete.json").write_text("{}")  # no experiment_id

        # Should not raise
        experiments = _load_experiments(d)
        # The good one loads; the bad ones are silently skipped
        assert any(e.task_id == "moe_gemm" for e in experiments)
        # `incomplete.json` may either be skipped (missing required fields)
        # or load with defaults — either is acceptable as long as no crash


def test_memo_caps_at_max_relevant():
    """Don't dump 20 past experiments into the prompt — cap at max_relevant."""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for i in range(10):
            _write_experiment(d, f"exp-{i:03d}", "matching_op", "hip",
                              wall_ms=float(i + 1),
                              created_at=f"2026-04-{i+1:02d}")
        relevant, exact = _relevant_experiments(
            _load_experiments(d), "matching_op", max_n=3
        )
        assert exact is True
        assert len(relevant) == 3
        # Most recent first
        assert relevant[0].experiment_id == "exp-009"


def test_memo_recommendation_picks_lowest_wall_ms():
    """The 'Recommendation hint' line names the backend with the lowest
    wall_ms across matched experiments — that's the decision-relevant
    summary, not the most-recent or most-common backend.
    """
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        _write_experiment(d, "old-fast", "moe_mxfp4", "flydsl",
                          wall_ms=0.620, created_at="2026-01-01")
        _write_experiment(d, "new-slow", "moe_mxfp4", "hip",
                          wall_ms=0.823, created_at="2026-04-01")

        memo = build_strategy_memo(
            operation="moe_mxfp4",
            shape={"tokens": 2048},
            backends=["hip", "flydsl"],
            experiments_dir=d,
        )
        # flydsl is OLDER but FASTER — must be the recommendation
        assert "Recommendation hint: backend `flydsl`" in memo


def test_memo_includes_tuning_db_context_when_provided():
    """Caller-supplied tuning DB context is appended verbatim — keeps
    architect_memo decoupled from TuningDatabase internals.
    """
    with tempfile.TemporaryDirectory() as tmp:
        memo = build_strategy_memo(
            operation="some_op",
            shape={},
            backends=None,
            experiments_dir=Path(tmp),
            tuning_db_context="## Tuning DB\nBest config: BLOCK_M=128",
        )
        assert "Best config: BLOCK_M=128" in memo
