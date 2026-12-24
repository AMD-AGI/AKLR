# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from dataclasses import dataclass
from typing import Any

from aklr.core.kernel.kernel import Kernel
from aklr.core.operator import Operator, Workload

MIN_SPEEDUP = 1.05
# what a kernel must pass on a workload to be used there
REQUIRED_TASKS = ("static_check", "correctness", "cudagraph", "torch_compile")


@dataclass(frozen=True, kw_only=True)
class TaskResult:
    """One task's result on a workload: whether the kernel passed, None for a task that only measures;
    whether the baseline did, for a task that checks it too; what it measured, a value per metric, which
    the task makes of its groups of inputs as suits it; and what went wrong, the kernel's or the baseline's,
    or why the task checked nothing.
    """

    task: str
    passed: bool | None
    baseline_passed: bool | None = None
    metrics: dict[str, Any]
    reason: str | None = None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "TaskResult":
        return cls(
            task=data["task"],
            passed=data["passed"],
            baseline_passed=data.get("baseline_passed"),
            metrics=data["metrics"],
            reason=data.get("reason"),
        )

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"task": self.task, "passed": self.passed}
        if self.baseline_passed is not None:
            data["baseline_passed"] = self.baseline_passed
        data["metrics"] = self.metrics
        if self.reason is not None:
            data["reason"] = self.reason
        return data


@dataclass(frozen=True, kw_only=True)
class WorkloadResult:
    """A kernel on one workload: the result of each task run on it."""

    workload: Workload
    tasks: tuple[TaskResult, ...]

    @classmethod
    def from_json(cls, operator: type[Operator], data: dict[str, Any]) -> "WorkloadResult":
        return cls(
            workload=operator.workload_from_json(data["workload"]),
            tasks=tuple(TaskResult.from_json(task) for task in data["tasks"]),
        )

    def to_json(self) -> dict[str, Any]:
        return {"workload": self.workload.to_json(), "tasks": [task.to_json() for task in self.tasks]}

    def task(self, name: str) -> TaskResult | None:
        """The named task's result; None if it did not run."""
        return next((task_result for task_result in self.tasks if task_result.task == name), None)


@dataclass(frozen=True, kw_only=True)
class KernelResults:
    """A kernel's results on one machine, a file of results/<arch>/<machine>/<id>.results.json,
    which evaluation writes and the runtime reads on a machine of that arch and model:
    the arch and machine they were measured on, the seed and the groups of inputs drawn from it per
    workload, the hashes telling whether they still hold (the trace files' by path), and a result per
    workload.
    """

    kernel: str  # the kernel's id
    arch: str  # one of Arch, such as gfx950
    machine: str  # one of Machine, such as MI355X; empty where no task ran on a GPU
    seed: int
    repeats: int
    hashes: dict[str, Any]  # kernel: the code's; traces: {path: hash}. The runtime goes by the kernel's alone
    results: tuple[WorkloadResult, ...]

    @classmethod
    def from_json(cls, operator: type[Operator], data: dict[str, Any]) -> "KernelResults":
        return cls(
            kernel=data["kernel"],
            arch=data["arch"],
            machine=data["machine"],
            seed=data["seed"],
            repeats=data["repeats"],
            hashes=data["hashes"],
            results=tuple(WorkloadResult.from_json(operator, result) for result in data["results"]),
        )

    def are_of(self, kernel: Kernel) -> bool:
        """Whether they are of the kernel's code as it is now."""
        return self.hashes.get("kernel") == kernel.code_hash()

    def to_json(self) -> dict[str, Any]:
        return {
            "kernel": self.kernel,
            "arch": self.arch,
            "machine": self.machine,
            "seed": self.seed,
            "repeats": self.repeats,
            "hashes": self.hashes,
            "results": [result.to_json() for result in self.results],
        }


def speedup(result: WorkloadResult) -> float | None:
    """How many times as fast as the baseline the kernel is on this workload; None if not measured."""
    performance = result.task("performance")
    if performance is None or not performance.metrics:  # not run, or nothing measured
        return None
    return performance.metrics["baseline_ms"] / performance.metrics["kernel_ms"]


def qualified(result: WorkloadResult) -> bool:
    """Whether the kernel may be used on this workload, the one rule for the runtime and for CI: every task in
    REQUIRED_TASKS passed, and the kernel is at least MIN_SPEEDUP times as fast as the baseline or the
    baseline is wrong there. A task that did not run has not passed, and a workload not timed is not
    qualified. A wrong baseline is nothing to beat: the kernel, right by the reference, is used however
    fast it is, and of several the runtime picks the fastest.
    """
    for name in REQUIRED_TASKS:
        task_result = result.task(name)
        if task_result is None or not task_result.passed:
            return False
    times = speedup(result)
    if times is None:
        return False
    baseline_wrong = any(task.baseline_passed is False for task in result.tasks)
    return times >= MIN_SPEEDUP or baseline_wrong


def qualified_workloads(kernel: Kernel, results: KernelResults) -> list[tuple[Workload, float]]:
    """The kernel's workloads it is qualified on by the results, each with its speedup there; none where the
    results are of other code.
    """
    if not results.are_of(kernel):
        return []
    return [
        (result.workload, times)
        for result in results.results
        if (times := speedup(result)) is not None
        and qualified(result)
        and result.workload in kernel.workloads
    ]
