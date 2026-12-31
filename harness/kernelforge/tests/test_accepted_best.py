# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from kernel_agents.accepted_best import compare_results


def _decode(value):
    return {"shape": {"comparison": {"flydsl_us": value}}}


def _prefill(value):
    return {"shape": {"device_time_us": {"flydsl": {"median": value}}}}


def test_compare_results_accepts_material_gain_without_regression():
    rows = compare_results(
        {**_decode(10.0), "other": {"comparison": {"flydsl_us": 20.0}}},
        {**_decode(9.7), "other": {"comparison": {"flydsl_us": 20.05}}},
        backend="flydsl",
        min_improvement_pct=2.0,
        max_regression_pct=0.5,
    )
    assert len(rows) == 2


def test_compare_results_rejects_regression():
    try:
        compare_results(
            _prefill(10.0),
            _prefill(10.1),
            backend="flydsl",
            min_improvement_pct=2.0,
            max_regression_pct=0.5,
        )
    except ValueError as exc:
        assert "regression" in str(exc)
    else:
        raise AssertionError("regression was accepted")


def test_compare_results_rejects_noise_only_change():
    try:
        compare_results(
            _decode(10.0),
            _decode(9.9),
            backend="flydsl",
            min_improvement_pct=2.0,
            max_regression_pct=0.5,
        )
    except ValueError as exc:
        assert "no material improvement" in str(exc)
    else:
        raise AssertionError("noise-only change was accepted")


def test_compare_results_rejects_nonpositive_nonfinite_or_boolean_latency():
    for invalid in (0.0, float("nan"), float("inf"), True):
        try:
            compare_results(
                _decode(invalid),
                _decode(9.0),
                backend="flydsl",
                min_improvement_pct=2.0,
                max_regression_pct=0.5,
            )
        except ValueError as exc:
            assert "missing flydsl median latency" in str(exc)
        else:
            raise AssertionError(f"invalid latency {invalid!r} was accepted")
