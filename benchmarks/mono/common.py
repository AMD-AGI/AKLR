# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Shared configuration and result helpers."""

from __future__ import annotations

import math
from pathlib import Path

from mono.model_config import (
    PLUGIN_SWITCHES,
    validate_framework_id,
    validate_model_id,
    validate_target_id,
)

SCHEMA = 4
AITER_PLUGIN_SWITCH = "AKLR_PLUGIN_AITER"


def plugin_switch(framework: str) -> str:
    """Name AKLR's plugin switch for a serving framework."""
    name = PLUGIN_SWITCHES.get(framework)
    if name is None:
        raise ValueError(f"unsupported serving framework {framework!r}")
    return name


def aklr_switches(framework: str, mode: str) -> dict[str, str]:
    """AKLR's server environment for a mode: enabled turns on AKLR, the framework's plugin and AKLR's place
    among aiter's providers; disabled turns the three off."""
    if mode not in ("enabled", "disabled"):
        raise ValueError(f"unknown AKLR mode {mode!r}")
    on = "1" if mode == "enabled" else "0"
    return {
        plugin_switch(framework): on,
        AITER_PLUGIN_SWITCH: on,
        "AKLR_PLUGIN": on,
    }


def target_path(model_id: str, target_id: str, framework_id: str) -> Path:
    return (
        Path("models")
        / validate_model_id(model_id)
        / "targets"
        / validate_target_id(target_id)
        / "frameworks"
        / validate_framework_id(framework_id)
    )


INTERACTIVITY_METRIC = "p90_full_response_intvty"
METRIC_AXES = (INTERACTIVITY_METRIC, "tput_per_gpu")


def positive_metric(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value > 0
    except OverflowError:
        return False


def full_response_interactivity(aggregate: dict) -> float:
    """Match the InferenceX CSV's reciprocal of its saved P90 ITL in seconds."""
    try:
        p90_itl = aggregate["request_metrics"]["latency"]["full_response_itl"]["p90"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            "Missing full-response P90 ITL; cannot use E2E interactivity for this axis"
        ) from error
    if not positive_metric(p90_itl):
        raise ValueError("Invalid full-response P90 ITL: expected finite positive seconds")
    # Use the saved ITL, not full_response_intvty.p90, which was calculated before
    # upstream rounded the ITL to five decimal places for its CSV export.
    interactivity = 1 / p90_itl
    if not positive_metric(interactivity):
        raise ValueError("Invalid full-response P90 interactivity: reciprocal must be finite")
    return interactivity


def valid_metrics(point: dict, *, axes: tuple[str, str] = METRIC_AXES) -> bool:
    return all(positive_metric(point.get(name)) for name in axes)
