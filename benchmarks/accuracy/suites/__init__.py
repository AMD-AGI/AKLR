# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The accuracy suites: GSM8K and NIAH, both run with lm-eval against the serving endpoint."""

from __future__ import annotations

from pathlib import Path

from utils.files import read_json


def latest_results(out: Path) -> dict:
    """The newest results_*.json lm-eval wrote under its --output_path."""
    files = sorted(out.rglob("results_*.json"), key=lambda path: path.stat().st_mtime)
    if not files:
        raise ValueError(f"lm-eval wrote no results under {out}")
    return read_json(files[-1])


def effective_samples(results: dict, task: str) -> int | None:
    counts = (results.get("n-samples") or {}).get(task) or {}
    value = counts.get("effective")
    return value if type(value) is int else None


def score(value, name: str) -> float:
    """A 0–1 lm-eval metric as points (0–100)."""
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{name} is {value!r}, not a score in [0, 1]")
    return round(value * 100, 4)
