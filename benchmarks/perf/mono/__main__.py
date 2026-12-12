# SPDX-License-Identifier: MIT
"""Dispatch mono kernel CI commands."""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "plan": ("mono.plan", "main"),
    "inspect-images": ("e2e_perf.registry", "main"),
    "sweep": ("mono.sweep", "main"),
    "report": ("mono.report", "main"),
    "publish": ("mono.publish", "main"),
    "rerender": ("mono.publish", "rerender_main"),
}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in COMMANDS:
        print(f"usage: python3 -m mono {{{','.join(COMMANDS)}}} [args]", file=sys.stderr)
        return 2
    module, entrypoint = COMMANDS[argv[0]]
    return getattr(importlib.import_module(module), entrypoint)(argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
