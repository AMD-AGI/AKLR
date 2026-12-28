# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Verify the framework's image, run one group's evaluation in a container, and clean the container up."""

from __future__ import annotations

from utils import launcher

from accuracy.runtime import items, pending_results
from accuracy.utils import SCHEMA

SECTION = launcher.Section(
    package="accuracy",
    container="accuracy",
    label="accuracy",
    mount="/acc",
    env="ACC",
    results={"schema": SCHEMA, "phases": {}},
    pending_results=pending_results,
    items=items,
    all_failed_note="All evaluations failed; see results.json for their errors.",
)
CONTAINER_COMMAND = launcher.container_command(SECTION)


def run(args, runtime_options: list[str]) -> int:
    return launcher.run(SECTION, args, runtime_options)
