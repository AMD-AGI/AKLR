# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the perf gate — the stage-6 speed-vs-incumbent decision logic."""

from kernel_agents.pipeline.perf_gate import (
    WRONG_METRIC_MODES,
    e2e_confirmation_note,
    evaluate_speed,
)


def test_faster_passes():
    c = evaluate_speed(10.0, 27.0, min_speedup=1.05)
    assert c.verdict == "FASTER"
    assert c.passed
    assert round(c.speedup, 2) == 2.70


def test_slower_fails_the_a16w8_case():
    # a16w8: candidate 27us vs incumbent a8w8+quant ~11us -> SLOWER, rejected.
    c = evaluate_speed(27.0, 11.0, min_speedup=1.05)
    assert c.verdict == "SLOWER"
    assert not c.passed


def test_neutral_within_margin_fails():
    # A wash (within 5%) must NOT bank — it risks regressing under serial e2e.
    c = evaluate_speed(10.0, 10.2, min_speedup=1.05)
    assert c.verdict == "NEUTRAL"
    assert not c.passed


def test_missing_incumbent_is_hard_fail():
    # No incumbent time -> cannot prove a win. This is the exact hole a16w8 slipped
    # through (correctness measured, speed-vs-incumbent never was).
    c = evaluate_speed(10.0, None, min_speedup=1.05)
    assert c.verdict == "NO_INCUMBENT"
    assert not c.passed
    assert "cannot prove" in c.details.lower()


def test_missing_candidate_is_hard_fail():
    c = evaluate_speed(None, 10.0)
    assert c.verdict == "NO_INCUMBENT"
    assert not c.passed


def test_provisional_note_only_on_pass_and_lists_all_modes():
    win = evaluate_speed(10.0, 30.0)
    note = e2e_confirmation_note(win)
    assert "PROVISIONAL" in note
    for name, _why in WRONG_METRIC_MODES:
        assert name in note
    # No provisional banner for a non-win.
    assert e2e_confirmation_note(evaluate_speed(30.0, 10.0)) == ""


def test_margin_is_tunable():
    # 1.5x speedup passes a 1.05 gate but fails a strict 2.0 gate.
    assert evaluate_speed(10.0, 15.0, min_speedup=1.05).passed
    assert not evaluate_speed(10.0, 15.0, min_speedup=2.0).passed
