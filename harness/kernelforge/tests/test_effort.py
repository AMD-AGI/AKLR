# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for per-run effort accounting."""

from __future__ import annotations

import types

from kernel_agents.pipeline.effort import format_effort, summarize_effort


def _r(kept, wall_ms, cheap_wall_ms=None):
    return types.SimpleNamespace(
        kept=kept,
        wall_ms=wall_ms,
        cheap_wall_ms=cheap_wall_ms,
    )


def test_counts_candidates_kept_and_benched():
    results = [
        _r(True, 6.0),      # kept + benched
        _r(False, 9.0),     # benched but reverted
        _r(False, None),    # invalid — not benched
        _r(True, 4.0),      # kept + benched
    ]
    usage = {
        "input_tokens": 1000,
        "output_tokens": 500,
        "cache_read_input_tokens": 400,
        "total_cost_usd": 0.12,
        "calls": 4,
    }
    e = summarize_effort(results, usage, total_time_s=123.4)
    assert e["n_candidates"] == 4
    assert e["n_proposals"] == 4 and e["n_admitted"] == 4
    assert e["n_kept"] == 2
    assert e["n_reverted"] == 2
    assert e["n_bench"] == 3          # the None one is not benched
    assert e["n_full_bench"] == 3
    assert e["n_cheap_bench"] == 0
    assert e["tokens"] == 1500
    assert e["input_tokens"] == 1000 and e["output_tokens"] == 500
    assert e["llm_calls"] == 4
    assert e["cost_usd"] == 0.12
    assert e["cached_input_fraction"] == 0.4
    assert e["tokens_per_candidate"] == 375
    assert e["tokens_per_kept"] == 750
    assert e["n_accepted"] == 2
    assert e["tokens_per_accept"] == 750
    assert e["active_wall_s_per_accept"] == 61.7
    assert e["cost_per_kept_usd"] == 0.06
    assert e["cost_per_accept_usd"] == 0.06
    assert e["wall_s"] == 123.4


def test_no_agent_run_has_zeroed_llm_fields():
    e = summarize_effort([_r(True, 5.0)], None, total_time_s=10.0)
    assert e["tokens"] == 0 and e["llm_calls"] == 0 and e["cost_usd"] == 0.0
    assert e["n_candidates"] == 1 and e["n_bench"] == 1


def test_cheap_gate_benchmark_is_counted_without_polluting_full_bench():
    effort = summarize_effort(
        [_r(False, None, cheap_wall_ms=8.0)],
        None,
        total_time_s=1.0,
    )

    assert effort["n_bench"] == 1
    assert effort["n_cheap_bench"] == 1
    assert effort["n_full_bench"] == 0


def test_empty_run():
    e = summarize_effort([], {}, total_time_s=0.0)
    assert e["n_candidates"] == 0 and e["n_bench"] == 0 and e["tokens"] == 0


def test_candidate_funnel_separates_no_change_and_admission_reject():
    results = [
        types.SimpleNamespace(
            kept=False, wall_ms=None, candidate_created=False,
            admission_passed=False, admission_status="no_change",
        ),
        types.SimpleNamespace(
            kept=False, wall_ms=None, candidate_created=True,
            admission_passed=False, admission_status="duplicate",
        ),
        types.SimpleNamespace(
            kept=True, wall_ms=4.0, candidate_created=True,
            admission_passed=True, admission_status="admitted",
        ),
    ]

    effort = summarize_effort(
        results, {"input_tokens": 240, "output_tokens": 60}, total_time_s=1.0
    )

    assert effort["n_proposals"] == 3
    assert effort["n_candidates"] == 2
    assert effort["n_admitted"] == 1
    assert effort["n_kept"] == 1
    assert effort["keep_rate"] == 0.5
    assert effort["keep_per_admitted"] == 1.0
    assert effort["tokens_per_admitted"] == 300


def test_format_effort_is_human_readable():
    e = summarize_effort([_r(True, 5.0), _r(False, 6.0)],
                         {"input_tokens": 900, "output_tokens": 100,
                          "total_cost_usd": 0.05, "calls": 2}, total_time_s=90.0)
    s = format_effort(e)
    assert "2 candidates" in s and "1 accepted" in s and "2 benched" in s
    assert "1,000 tok" in s and "$0.05" in s
    assert "1,000 tok/ACCEPT" in s


def test_format_effort_does_not_report_unknown_provider_cost_as_free():
    effort = summarize_effort(
        [_r(True, 5.0)],
        {
            "input_tokens": 900,
            "output_tokens": 100,
            "total_cost_usd": 0.0,
            "calls": 1,
            "cost_available": False,
        },
        total_time_s=60.0,
    )

    assert effort["cost_available"] is False
    assert "cost unavailable" in format_effort(effort)
    assert "$0.00" not in format_effort(effort)


def test_effort_persists_through_experiment_roundtrip(tmp_path):
    # The effort dict must survive Experiment.to_dict() serialization.
    from kernel_agents.tracker.schema import Experiment
    exp = Experiment(experiment_id="e1")
    exp.effort = summarize_effort([_r(True, 5.0)], None, total_time_s=5.0)
    d = exp.to_dict()
    assert d["effort"]["n_candidates"] == 1 and d["effort"]["n_bench"] == 1
