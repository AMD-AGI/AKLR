# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Per-shape speed gate for KEEP decisions across a serving range.

Timing only the production shape lets a candidate that is faster at M=6 but
slower at M=48 be kept. The GLM-5.2 DSA indexer kernels were specialised for
1-8 rows and ended up 1.3% slower than main at concurrency 8 (48 rows), while a
competing implementation with separate M=1 / M=4 / M=128 schedules was flat
across 1-128 rows. ``shapes.perf_sweep`` lists the shapes every KEEP must not
regress against the pristine baseline:

    shapes:
      primary: {rows: 6, ctx: 32768}
      perf_sweep:
        - {rows: 1, ctx: 32768}
        - {rows: 48, ctx: 32768}
        - {rows: 128, ctx: 32768}
    targets:
      sweep_max_regression_pct: 1.0   # default: noise_floor_pct

Pure helpers; the loop owns the benches.
"""

from __future__ import annotations

from dataclasses import dataclass

from kernel_agents.pipeline.driver_contract import canonical_shape


def shape_key(shape: dict) -> str:
    """CLI form of a shape (``k=v,...``), the same string the driver receives."""
    if not shape:
        return "default"
    return ",".join(f"{key}={value}" for key, value in shape.items())


def sweep_shapes(shapes: dict) -> list[dict]:
    """Distinct ``perf_sweep`` shapes, excluding the primary (timed separately)."""
    raw = shapes.get("perf_sweep") or []
    if isinstance(raw, dict):
        raw = list(raw.values())
    primary = canonical_shape(shapes.get("primary") or {})
    seen = {primary}
    out: list[dict] = []
    for shape in raw:
        if not isinstance(shape, dict):
            raise TypeError("shapes.perf_sweep entries must be mappings")
        key = canonical_shape(shape)
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(shape))
    return out


@dataclass(frozen=True)
class SweepPoint:
    shape: str
    baseline_ms: float
    candidate_ms: float | None

    @property
    def delta_pct(self) -> float | None:
        if self.candidate_ms is None or self.baseline_ms <= 0:
            return None
        return (self.candidate_ms / self.baseline_ms - 1.0) * 100.0


def sweep_regressions(
    baseline_ms: dict[str, float],
    candidate_ms: dict[str, float | None],
    *,
    max_regression_pct: float,
) -> list[SweepPoint]:
    """Shapes where the candidate is slower than baseline by more than the budget.

    A shape the candidate failed to bench counts as a regression: a KEEP cannot
    be proven safe at a shape that no longer runs.
    """
    bad: list[SweepPoint] = []
    for shape, base in baseline_ms.items():
        point = SweepPoint(shape, base, candidate_ms.get(shape))
        delta = point.delta_pct
        if delta is None or delta > max_regression_pct:
            bad.append(point)
    return bad


def format_points(points: list[SweepPoint]) -> str:
    parts = []
    for point in points:
        delta = point.delta_pct
        parts.append(
            f"{point.shape}: no timing" if delta is None else f"{point.shape} {delta:+.1f}%"
        )
    return "; ".join(parts)


def sweep_directive(baseline_ms: dict[str, float], max_regression_pct: float) -> str:
    """Prompt line naming the sweep contract and the per-shape baseline."""
    if not baseline_ms:
        return ""
    listed = ", ".join(f"{shape} ({ms * 1000.0:.1f} us)" for shape, ms in baseline_ms.items())
    return (
        f"Every KEEP is also timed at {listed} and must not be more than "
        f"{max_regression_pct:g}% slower than baseline at any of them. When one "
        "schedule cannot serve the whole range, dispatch on the row count to "
        "separate schedules (e.g. small-M GEMV vs large-M split-K) instead of "
        "tuning one schedule for the primary shape only."
    )


def sweep_feedback(points: list[SweepPoint]) -> str:
    """Next-turn feedback after a primary-shape win was rejected by the sweep."""
    return (
        "The last candidate beat the primary shape but was rejected by the shape "
        f"sweep ({format_points(points)}). Keep the primary-shape win behind an "
        "M-range dispatch so the regressed shapes keep their previous schedule."
    )


__all__ = [
    "SweepPoint",
    "format_points",
    "shape_key",
    "sweep_directive",
    "sweep_feedback",
    "sweep_regressions",
    "sweep_shapes",
]
