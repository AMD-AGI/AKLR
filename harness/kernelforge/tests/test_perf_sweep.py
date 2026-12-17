# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Per-shape KEEP gate across shapes.perf_sweep."""

from __future__ import annotations

import pytest

from kernel_agents.pipeline.perf_sweep import (
    format_points,
    shape_key,
    sweep_directive,
    sweep_feedback,
    sweep_regressions,
    sweep_shapes,
)


def test_sweep_shapes_dedupes_and_skips_the_primary():
    shapes = {
        "primary": {"rows": 6, "ctx": 32768},
        "perf_sweep": [
            {"ctx": 32768, "rows": 6},
            {"rows": 1, "ctx": 32768},
            {"rows": 48, "ctx": 32768},
            {"rows": 1, "ctx": 32768},
        ],
    }
    assert [shape_key(s) for s in sweep_shapes(shapes)] == ["rows=1,ctx=32768", "rows=48,ctx=32768"]
    assert sweep_shapes({"primary": {"rows": 6}}) == []
    with pytest.raises(TypeError):
        sweep_shapes({"perf_sweep": ["rows=1"]})


def test_regressions_beyond_budget_and_missing_timings_block_keep():
    baseline = {"rows=1": 0.0200, "rows=48": 0.0300, "rows=128": 0.0400}
    candidate = {"rows=1": 0.0198, "rows=48": 0.0304, "rows=128": None}
    bad = sweep_regressions(baseline, candidate, max_regression_pct=1.0)
    assert [point.shape for point in bad] == ["rows=48", "rows=128"]
    assert format_points(bad) == "rows=48 +1.3%; rows=128: no timing"
    assert "rows=48 +1.3%" in sweep_feedback(bad)
    assert sweep_regressions(baseline, candidate | {"rows=128": 0.04}, max_regression_pct=2.0) == []


def test_directive_names_shapes_and_asks_for_m_bucketed_dispatch():
    text = sweep_directive({"rows=48": 0.0301}, 1.0)
    assert "rows=48 (30.1 us)" in text and "dispatch on the row count" in text
    assert sweep_directive({}, 1.0) == ""
