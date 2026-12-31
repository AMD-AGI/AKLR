# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import json

from kernel_agents.pipeline.usage_report import (
    format_usage,
    load_usage_records,
    summarize_usage,
)


def test_usage_report_merges_direct_history_and_loop_experiment(tmp_path):
    direct = {
        "outcome": "retained",
        "llm_usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "reasoning_output_tokens": 10,
            "cache_read_input_tokens": 40,
            "calls": 1,
            "cost_available": False,
        },
    }
    (tmp_path / "direct-runs.jsonl").write_text(json.dumps(direct) + "\n")
    (tmp_path / "task.run.json").write_text(json.dumps(direct))
    loop = {
        "llm_usage": {
            "input_tokens": 300,
            "output_tokens": 80,
            "reasoning_output_tokens": 30,
            "cache_read_input_tokens": 100,
            "calls": 2,
            "cost_available": False,
        },
        "effort": {"n_candidates": 3, "n_kept": 1, "wall_s": 60.0},
    }
    (tmp_path / "abcd1234.json").write_text(json.dumps(loop))
    (tmp_path / "abcd1234.roofline.json").write_text("{}")

    summary = summarize_usage(load_usage_records(tmp_path))

    assert summary["runs"] == 2
    assert summary["candidates"] == 4
    assert summary["proposals"] == 4 and summary["admitted"] == 4
    assert summary["benched"] == 4
    assert summary["kept"] == 2
    assert summary["total_tokens"] == 500
    assert summary["reasoning_output_tokens"] == 40
    assert summary["cached_input_fraction"] == 0.35
    assert summary["tokens_per_kept"] == 250
    assert summary["tokens_per_accept"] == 250
    assert summary["active_wall_s_per_accept"] == 60.0
    assert "4 admitted → 4 benched → 2 ACCEPT (50.0%)" in format_usage(summary)
    assert "60.0s/ACCEPT" in format_usage(summary)


def test_empty_usage_report_is_renderable():
    assert "no ACCEPT yet" in format_usage(summarize_usage([]))
