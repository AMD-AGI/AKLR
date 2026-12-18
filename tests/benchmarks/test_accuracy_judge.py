# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""References, thresholds and verdicts."""

from __future__ import annotations

import pytest
from accuracy import judge
from accuracy.model_config import group_path
from accuracy.runtime import pending_results, rebuild_stale_reference, switches
from accuracy.sweep import summarize
from utils.files import read_json

from tests.benchmarks.accuracy_results import GROUP, make_plan, make_results

REFERENCE = [(96.0, [99.0, 97.0, 93.0]), (96.2, [99.3, 97.0, 93.4]), (96.4, [99.0, 97.3, 92.6])]


@pytest.fixture
def planned(tmp_path):
    make_plan(tmp_path / "plan")
    return tmp_path


def results_with(planned, **kwargs):
    return make_results(planned / "plan", planned / "results", **kwargs)


def test_the_threshold_is_mean_less_three_sigma_or_the_minimum_tolerance(planned):
    reference = judge.build_reference(results_with(planned, reference=REFERENCE), "https://run")
    assert reference["complete"] and reference["repeats"] == 3 and reference["run_url"] == "https://run"
    gsm8k = reference["gsm8k"]
    assert gsm8k["mean"] == pytest.approx(96.2) and gsm8k["sd"] == pytest.approx(0.2)
    assert gsm8k["tolerance"] == 1.0 and gsm8k["threshold"] == pytest.approx(95.2)
    long = reference["niah"]["131072"]
    assert long["sd"] == pytest.approx(0.4) and long["tolerance"] == pytest.approx(2.0)
    noisy = judge.reference_metric([{"status": "ok", "score": s} for s in (90.0, 92.0, 94.0)], 1.0, 3)
    assert noisy["tolerance"] == pytest.approx(6.0) and noisy["threshold"] == pytest.approx(86.0)


def test_a_reference_with_a_failed_repeat_is_incomplete(planned):
    runs = [*REFERENCE[:2], (None, [99.0, 97.0, 93.0])]
    reference = judge.build_reference(results_with(planned, reference=runs))
    assert not reference["complete"] and reference["gsm8k"]["status"] == "failed"
    assert reference["niah"]["8192"]["status"] == "ok"
    assert judge.verdict(results_with(planned, reference=runs), reference)["status"] == "pending"


def test_daily_scores_pass_at_or_above_their_threshold(planned):
    results = results_with(planned, reference=REFERENCE, daily=(95.2, [99.0, 94.0, 91.0]))
    decided = judge.verdict(results, judge.build_reference(results))
    assert decided["gsm8k"]["status"] == "pass" and decided["gsm8k"]["threshold"] == pytest.approx(95.2)
    assert decided["niah"]["32768"]["status"] == "fail" and decided["niah"]["131072"]["status"] == "pass"
    assert decided["niah_status"] == "fail" and decided["status"] == "fail"


def test_no_reference_is_pending_and_a_failed_evaluation_is_an_error(planned):
    results = results_with(planned, daily=(96.0, [None, 97.0, 93.0]))
    decided = judge.verdict(results, None)
    assert decided["gsm8k"] == {
        "score": 96.0,
        "conc": 48,
        "other": {"flexible-extract": 96.0},
        "status": "pending",
    }
    assert (
        decided["niah"]["8192"]["status"] == "error" and "lm-eval exited" in decided["niah"]["8192"]["error"]
    )
    assert decided["status"] == "error"
    assert judge.verdict(results_with(planned, daily=None), None)["status"] == "error"


def test_lengths_beyond_the_context_are_not_applicable(planned):
    results = results_with(planned, reference=REFERENCE, daily=(96.0, [99.0, 97.0, 93.0]))
    results["run"]["max_model_len"] = 65536
    reference = judge.build_reference(results)
    assert reference["niah"]["131072"] == {"status": "n/a"} and reference["complete"]
    decided = judge.verdict(results, reference)
    assert decided["niah"]["131072"] == {"status": "n/a"} and decided["status"] == "pass"


def test_worst_status_order():
    assert judge.worst(["pass", "n/a", "pending"]) == "pending"
    assert judge.worst(["fail", "error"]) == "error"
    assert judge.worst(["n/a"]) == "n/a" and judge.worst([]) == "n/a"


def test_phases_switch_aklr_off_for_the_reference_and_on_for_daily(planned):
    planned_group = read_json(planned / "plan" / group_path(*GROUP) / "plan.json")
    results = pending_results(planned_group, {"id": "7"})
    assert list(results["phases"]) == ["reference", "daily"]
    assert results["phases"]["reference"]["switches"] == switches("sglang", "disabled")
    assert switches("sglang", "disabled") == {
        "AKLR_DISABLE": "1",
        "AKLR_SGLANG_PLUGIN": "0",
        "AKLR_AITER_PLUGIN": "0",
    }
    assert results["phases"]["daily"]["repeats"] == 1 and results["phases"]["reference"]["repeats"] == 3


@pytest.mark.parametrize(
    ("mode", "reference", "rebuilt"),
    [
        ("auto", {"weights": {"repo": "r", "revision": "a" * 40}}, False),
        ("auto", {"weights": {"repo": "r", "revision": "b" * 40}}, True),
        ("auto", {"key": "published before revisions were recorded"}, True),
        ("daily", {"weights": {"repo": "r", "revision": "b" * 40}}, False),
    ],
    ids=["same-revision", "other-revision", "unrecorded", "daily-never-builds"],
)
def test_mode_auto_rebuilds_a_reference_served_on_other_weights(planned, mode, reference, rebuilt):
    """The hub cache holds one unpinned copy of the weights; a reference on another copy judges nothing."""
    group = read_json(planned / "plan" / group_path(*GROUP) / "plan.json")
    group.update(mode=mode, reference=reference, phases=[{"name": "daily", "mode": "enabled", "repeats": 1}])
    results = pending_results(group, {"id": "7"})
    rebuild_stale_reference(group, results, "a" * 40)
    expected = ["reference", "daily"] if rebuilt else ["daily"]
    assert [phase["name"] for phase in group["phases"]] == expected and list(results["phases"]) == expected
    if rebuilt:
        assert results["phases"]["reference"]["repeats"] == 3
        assert results["phases"]["reference"]["switches"] == switches("sglang", "disabled")


def test_sweep_summary_counts_each_phase(planned, capsys):
    results_with(planned, reference=REFERENCE, daily=(None, [99.0, 97.0, 93.0]))
    out = planned / "results" / group_path(*GROUP)
    assert summarize(out, 0) == 0
    text = capsys.readouterr().out
    assert "Partial success" in text
    assert (
        "| reference | AKLR disabled | 12 | 0 | 0 |" in text
        and "| daily | AKLR enabled | 3 | 1 | 0 |" in text
    )
