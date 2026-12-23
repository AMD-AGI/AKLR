# SPDX-License-Identifier: MIT
"""Dispatch the RL CI's commands: `python3 -m rl_e2e <command> [args]`, from benchmarks/."""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "plan": ("rl_e2e.plan", "main"),
    "report": ("rl_e2e.report", "main"),
    "publish": ("rl_e2e.publish", "main"),
    "rerender": ("rl_e2e.publish", "rerender_main"),
    "eval-sets": ("rl_e2e.eval_sets", "main"),
}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in COMMANDS:
        print(f"usage: python3 -m rl_e2e {{{','.join(COMMANDS)}}} [args]", file=sys.stderr)
        return 2
    module, entrypoint = COMMANDS[argv[0]]
    return getattr(importlib.import_module(module), entrypoint)(argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
