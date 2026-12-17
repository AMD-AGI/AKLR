"""Publish only transitions. A reporting outage must not interrupt GPU work."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from github.api import GitHubClient


def notify(phase, index=0):
    if not os.environ.get("ISSUE") or not os.environ.get("GH_TOKEN"):
        return
    inputs = {
        "task": "optimize-and-deliver-kernels",
        "issue": os.environ["ISSUE"],
        "source": os.environ["GITHUB_RUN_ID"],
        "attempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "phase": phase,
        "index": str(index),
    }
    try:
        GitHubClient().request(
            "POST",
            "/actions/workflows/shepherd-dashboard.yml/dispatches",
            {"ref": "main", "inputs": inputs},
        )
    except (RuntimeError, ValueError) as error:
        print(f"::warning::Dashboard notification failed for {phase}: {error}", file=sys.stderr)


if __name__ == "__main__":
    notify(sys.argv[1])
