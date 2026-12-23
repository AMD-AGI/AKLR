# SPDX-License-Identifier: MIT
"""Dispatch the RL CI's commands: `python3 -m rl_e2e <command> [args]`, from benchmarks/."""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "plan": "rl_e2e.plan",
    "report": "rl_e2e.report",
    "verdict": "rl_e2e.convergence_verdict",
    "eval-sets": "rl_e2e.eval_sets",
    "prune": "rl_e2e.prune_model",
}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in COMMANDS:
        print(f"usage: python3 -m rl_e2e {{{','.join(COMMANDS)}}} [args]", file=sys.stderr)
        return 2
    return importlib.import_module(COMMANDS[argv[0]]).main(argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
