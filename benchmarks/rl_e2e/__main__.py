# SPDX-License-Identifier: MIT
"""Dispatch the RL CI's commands: `python3 -m rl_e2e <command> [args]`, from benchmarks/.

Each command is a module's own command line (its --help says what it takes). On a GPU node the same modules are
started by their paths, with no package on sys.path (benchmarks/rl_e2e/README.md).
"""

from __future__ import annotations

import importlib
import sys

# command: (module, whether its main takes the arguments, or reads sys.argv as a script does)
COMMANDS = {
    "plan": ("rl_e2e.plan", True),
    "run": ("rl_e2e.run_track_b", True),
    "report": ("rl_e2e.report", True),
    "verdict": ("rl_e2e.convergence_verdict", True),
    "eval-sets": ("rl_e2e.eval_sets", True),
    "triage": ("rl_e2e.triage", True),
    "prune": ("rl_e2e.prune_model", True),
    "pr-gates": ("rl_e2e.gates.run_pr_rl_gates", True),
    "bench-contract": ("rl_e2e.gates.verify_bench_contract", False),
}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in COMMANDS:
        print(f"usage: python3 -m rl_e2e {{{','.join(COMMANDS)}}} [args]", file=sys.stderr)
        return 2
    module, takes_arguments = COMMANDS[argv[0]]
    entrypoint = importlib.import_module(module).main
    if takes_arguments:
        return entrypoint(argv[1:])
    sys.argv = [f"rl_e2e {argv[0]}", *argv[1:]]
    return entrypoint()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
