# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Deterministic JSON gate for a candidate versus an accepted kernel best."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _latency_us(entry: dict[str, Any], backend: str) -> float:
    comparison = entry.get("comparison")
    if isinstance(comparison, dict):
        value = comparison.get(f"{backend}_us")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            latency = float(value)
            if math.isfinite(latency) and latency > 0:
                return latency
    timings = entry.get("device_time_us")
    if isinstance(timings, dict):
        value = timings.get(backend)
        if isinstance(value, dict):
            value = value.get("median")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            latency = float(value)
            if math.isfinite(latency) and latency > 0:
                return latency
    raise ValueError(f"missing {backend} median latency")


def compare_results(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    backend: str,
    min_improvement_pct: float,
    max_regression_pct: float,
) -> list[tuple[str, float, float, float]]:
    baseline_keys = {key for key in baseline if not key.startswith("_")}
    candidate_keys = {key for key in candidate if not key.startswith("_")}
    if baseline_keys != candidate_keys:
        missing = sorted(baseline_keys - candidate_keys)
        extra = sorted(candidate_keys - baseline_keys)
        raise ValueError(f"shape mismatch: missing={missing}, extra={extra}")

    rows = []
    for key in sorted(baseline_keys):
        old = _latency_us(baseline[key], backend)
        new = _latency_us(candidate[key], backend)
        delta = 100.0 * (new / old - 1.0)
        rows.append((key, old, new, delta))

    regressions = [row for row in rows if row[3] > max_regression_pct]
    if regressions:
        detail = ", ".join(f"{key} {delta:+.2f}%" for key, _, _, delta in regressions)
        raise ValueError(f"accepted-best regression: {detail}")
    if not any(delta <= -min_improvement_pct for _, _, _, delta in rows):
        best = min(delta for _, _, _, delta in rows)
        raise ValueError(
            f"no material improvement: best={best:+.2f}%, required=-{min_improvement_pct:.2f}%"
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--backend", default="flydsl")
    parser.add_argument("--min-improvement-pct", type=float, default=2.0)
    parser.add_argument("--max-regression-pct", type=float, default=0.5)
    args = parser.parse_args()

    try:
        baseline = json.loads(args.baseline.read_text())
        candidate = json.loads(args.candidate.read_text())
        rows = compare_results(
            baseline,
            candidate,
            backend=args.backend,
            min_improvement_pct=args.min_improvement_pct,
            max_regression_pct=args.max_regression_pct,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"accepted-best gate: FAIL: {exc}")
        return 1

    for key, old, new, delta in rows:
        print(f"{key}: {old:.3f} -> {new:.3f} us ({delta:+.2f}%)")
    print("accepted-best gate: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
