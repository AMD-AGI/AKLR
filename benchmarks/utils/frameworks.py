# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The order and display names of serving frameworks on the dashboard indexes: vLLM first, then SGLang."""

from __future__ import annotations

from collections.abc import Iterable

FRAMEWORK_ORDER = ("vllm", "sglang")
FRAMEWORK_NAMES = {"vllm": "vLLM", "sglang": "SGLang"}


def framework_order(frameworks: Iterable[str]) -> list[str]:
    rank = {framework: index for index, framework in enumerate(FRAMEWORK_ORDER)}
    return sorted(frameworks, key=lambda framework: (rank.get(framework, len(rank)), framework))


def framework_name(framework: str) -> str:
    return FRAMEWORK_NAMES.get(framework, framework)
