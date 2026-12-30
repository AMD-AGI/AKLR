# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Dispatch the accuracy CLI commands."""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "plan": ("accuracy.plan", "main"),
    "inspect-images": ("accuracy.registry", "main"),
    "sweep": ("accuracy.sweep", "main"),
    "pipeline": ("accuracy.pipeline", "main"),
    "report": ("accuracy.report", "main"),
    "publish": ("accuracy.publish", "main"),
    "rerender": ("accuracy.publish", "rerender_main"),
}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in COMMANDS:
        print(f"usage: python3 -m accuracy {{{','.join(COMMANDS)}}} [args]", file=sys.stderr)
        return 2
    module, entrypoint = COMMANDS[argv[0]]
    return getattr(importlib.import_module(module), entrypoint)(argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
