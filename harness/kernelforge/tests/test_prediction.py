# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for decision-observability: falsifiable-prediction scoring + escalation.

Numbers are attainment fractions of the MAF roofline (0..1), the same currency the
loop already computes via _roofline_frac().
"""
from kernel_agents.loop.prediction import (
    CALIBRATED,
    CONTINUE,
    DIRECTION_WRONG,
    OVER_OPTIMISTIC,
    PROBE,
    RE_ATTRIBUTE,
    UNDER_PREDICTED,
    Calibration,
    escalation_policy,
    score_prediction,
)


# --- scoring ------------------------------------------------------------------
def test_calibrated_when_close():
    s = score_prediction(0.85, 0.83)
    assert s.verdict == CALIBRATED and s.abs_error <= 0.05


def test_over_optimistic_and_under_predicted():
    assert score_prediction(0.90, 0.70).verdict == OVER_OPTIMISTIC   # +0.20
    assert score_prediction(0.70, 0.85).verdict == UNDER_PREDICTED   # -0.15


def test_direction_wrong_is_the_strongest_signal():
    # predicted a jump 0.62 -> 0.80, but the edit landed at 0.60 (no real gain).
    s = score_prediction(0.80, 0.60, prior=0.62)
    assert s.verdict == DIRECTION_WRONG


def test_direction_wrong_vs_over_optimistic_hinges_on_prior():
    # same prediction 0.80; the verdict turns on whether the edit improved on prior 0.62.
    improved = score_prediction(0.80, 0.72, prior=0.62)   # 0.62->0.72: helped, just less
    assert improved.verdict == OVER_OPTIMISTIC
    stalled = score_prediction(0.80, 0.60, prior=0.62)    # 0.62->0.60: predicted gain, regressed
    assert stalled.verdict == DIRECTION_WRONG


# --- escalation ---------------------------------------------------------------
def test_escalation_continue_when_calibrated():
    scores = [score_prediction(0.70, 0.71), score_prediction(0.80, 0.82)]
    assert escalation_policy(scores).action == CONTINUE


def test_direction_wrong_triggers_a_probe():
    scores = [score_prediction(0.80, 0.60, prior=0.62)]
    e = escalation_policy(scores)
    assert e.action == PROBE and "falsify" in e.reason.lower()


def test_strong_over_optimism_triggers_a_probe():
    scores = [score_prediction(0.90, 0.70)]          # 0.20 > 2*tol
    assert escalation_policy(scores).action == PROBE


def test_persistent_miscalibration_triggers_re_attribution():
    # three misses in a row -> the attribution itself is wrong.
    scores = [
        score_prediction(0.90, 0.70),
        score_prediction(0.88, 0.72),
        score_prediction(0.85, 0.71),
    ]
    e = escalation_policy(scores)
    assert e.action == RE_ATTRIBUTE and "attribution" in e.reason.lower()


def test_empty_history_continues():
    assert escalation_policy([]).action == CONTINUE


# --- calibration accumulator (the paper figure) -------------------------------
def test_calibration_stats_detect_systematic_optimism():
    cal = Calibration()
    for p, a in [(0.90, 0.70), (0.85, 0.68), (0.80, 0.66)]:
        cal.add(score_prediction(p, a))
    assert cal.n == 3
    assert cal.bias > 0                    # systematically over-optimistic
    assert round(cal.mae, 3) == round((0.20 + 0.17 + 0.14) / 3, 3)
    assert cal.hit_rate == 0.0             # none within tol
    assert cal.curve() == [(0.90, 0.70), (0.85, 0.68), (0.80, 0.66)]


def test_calibration_hit_rate_counts_calibrated():
    cal = Calibration()
    cal.add(score_prediction(0.70, 0.71))   # calibrated
    cal.add(score_prediction(0.90, 0.70))   # miss
    assert cal.hit_rate == 0.5


def test_empty_calibration_is_none():
    cal = Calibration()
    assert cal.n == 0 and cal.mae is None and cal.bias is None and cal.hit_rate is None
