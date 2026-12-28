# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Write each planned group's execution.json for a sweep in the image; see utils.registry."""

from __future__ import annotations

from utils import registry

from accuracy.model_config import group_path


def main(argv: list[str] | None = None) -> int:
    return registry.main(argv, "accuracy", group_path)
