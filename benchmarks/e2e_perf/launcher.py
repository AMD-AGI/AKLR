# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Verify the framework's image, run one group's sweep in a container, and clean the container up."""

from __future__ import annotations

from utils import launcher

from e2e_perf.runtime import pending_results
from e2e_perf.utils import SCHEMA


def points(results: dict) -> list[dict]:
    return [point for mode in results["modes"].values() for point in mode.get("points", [])]


SECTION = launcher.Section(
    package="e2e_perf",
    container="e2e-perf",
    label="e2e",
    mount="/e2e",
    env="E2E",
    results={"schema": SCHEMA, "modes": {}},
    pending_results=pending_results,
    items=points,
    all_failed_note="All measurement points failed; see results.json for point errors.",
)
CONTAINER_COMMAND = launcher.container_command(SECTION)


def run(args, runtime_options: list[str]) -> int:
    return launcher.run(SECTION, args, runtime_options)
