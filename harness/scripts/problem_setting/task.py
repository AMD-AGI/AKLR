# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The GPU work of a ready plan, as Shepherd asks run-on-safe for it: one pod of the point's GPUs that serves the point's
recipe twice (a timing pass under the workload with the recipe's CUDA graphs, then a shape pass without graphs) and
sets the problems from what it captured.

The payload carries the plan only, which names a trusted point; the pod reads that point's recipe from the checkout it
runs, so nothing of the issue reaches a command line.
"""

from __future__ import annotations

import json

TASK = "set-problems"
POD_MINUTES = 360  # run-on-safe's longest pod
# Two servers' cold starts (weights and kernels: the first start on a node can take most of an hour), each pass's
# client run and profile windows, and the census on the pod's CPUs.
MINUTES = 300


def target(plan: dict) -> str:
    """The run's target, the second word of run-on-safe's title `campaign #<issue> <target>`."""
    return f"{plan['point']['key']}/{plan['workload']['id']}/c{plan['concurrency']}/{plan['mode']}"


def task(plan: dict, issue: int, request_run_id: str, workspace: str, minutes: int = MINUTES) -> dict:
    """run_on_safe's inputs for a ready plan."""
    if plan["status"] != "ready":
        raise ValueError(f"plan is {plan['status']}: {plan['why']}")
    if not 0 < minutes <= POD_MINUTES:
        raise ValueError(f"a pod runs at most {POD_MINUTES} minutes")
    payload = {
        "targets": [target(plan)],
        "gpu_minutes": plan["point"]["gpus"] * minutes,
        "plan": {k: plan[k] for k in ("point", "workload", "concurrency", "mode", "client")},
    }
    return {
        "issue": str(issue),
        "request_run_id": request_run_id,
        "task": TASK,
        "workspace": workspace,
        "payload": json.dumps(payload, sort_keys=True),
        "timeout_minutes": str(minutes),
    }
