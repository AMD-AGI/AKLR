# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable
from statistics import geometric_mean, median
from typing import Any

from aklr.core.kernel import Kernel, TaskResult, build
from aklr.core.operator import Operator, Workload
from aklr.evaluation.tasks.base import Task, input_groups

PROFILE_ROUNDS = 3  # of the kernel and of the baseline, in turn, on each group of inputs


class PerformanceTask(Task):
    """How long the kernel and the baseline take: on each group of inputs each timed PROFILE_ROUNDS times, in
    turn, the median kept; over the groups, the geometric mean, whose ratio is the geometric mean of the
    groups' speedups. Only measured; qualified judges it. A baseline that raises leaves its workload
    unmeasured, the reason written, and so not qualified; the kernel's other workloads are timed all the same.
    """

    name = "performance"

    def run(self, kernel: Kernel, operator: type[Operator], seeds: list[int]) -> list[TaskResult]:
        function = build(kernel)
        return [_time_workload(operator, function, workload, seeds) for workload in kernel.workloads]


def _time_workload(
    operator: type[Operator], function: Callable[..., Any], workload: Workload, seeds: list[int]
) -> TaskResult:
    baseline = operator.baseline()
    kernel_ms, baseline_ms = [], []
    for group in input_groups(operator, workload, seeds):
        kernel_times, baseline_times = [], []
        for _ in range(PROFILE_ROUNDS):
            kernel_times.append(baseline.profile(function, group).ms)
            try:
                baseline_times.append(baseline.profile(baseline.run, group).ms)
            except Exception as e:  # noqa: BLE001 - the engine's own code fails: no speed to beat
                reason = f"the baseline raised {type(e).__name__}: {e}"
                return TaskResult(task=PerformanceTask.name, passed=None, metrics={}, reason=reason)
        kernel_ms.append(median(kernel_times))
        baseline_ms.append(median(baseline_times))
    return TaskResult(
        task=PerformanceTask.name,
        passed=None,
        metrics={
            "kernel_ms": _rounded(geometric_mean(kernel_ms)),
            "baseline_ms": _rounded(geometric_mean(baseline_ms)),
        },
    )


def _rounded(ms: float) -> float:
    """ms to 4 significant digits: timings vary by more than that from run to run."""
    return float(f"{ms:.4g}")
