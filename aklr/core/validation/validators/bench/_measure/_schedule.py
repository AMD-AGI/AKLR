###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################


from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import replace

from aklr.core.validation.validators.bench._measure._op_bench import OpBench
from aklr.core.validation.validators.bench._measure._profile import MeasurementProfile
from aklr.core.validation.validators.bench._measure._task import BenchTask
from aklr.core.validation.validators.bench._plan._plan import SchemaPlan

__all__ = ["TaskDealer", "TaskSchedule"]


class TaskDealer:
    def __init__(
        self, schemas: Sequence[BenchTask], devices: int, max_workloads: int, min_workloads: int
    ) -> None:
        self.schemas = {task.schema_path: task for task in schemas}
        self.left = {task.schema_path: task.workloads for task in schemas}
        self.devices = devices
        self.max_workloads = max_workloads
        self.min_workloads = min_workloads
        self.running: Counter[str] = Counter()
        self.warm: defaultdict[str, set[str]] = defaultdict(set)
        self.observed: dict[str, tuple[float, int]] = {}
        self.started_contracts: set[str] = set()

    @property
    def workloads(self) -> int:
        return sum(len(left) for left in self.left.values())

    def seconds_per_workload(self, schema_path: str) -> float:
        if schema_path in self.observed:
            seconds, count = self.observed[schema_path]
            return seconds / count
        if self.observed:
            return statistics.fmean(seconds / count for seconds, count in self.observed.values())
        return 1.0

    def deal(self, device: str) -> BenchTask | None:
        estimate = {
            path: len(left) * self.seconds_per_workload(path) for path, left in self.left.items() if left
        }
        if not estimate:
            return None
        warm = [path for path in estimate if path in self.warm[device]]
        if warm:
            path = max(warm, key=estimate.__getitem__)
        else:
            unstarted = [
                p for p in estimate if self.schemas[p].schema.contract_id not in self.started_contracts
            ]
            path = max(unstarted or estimate, key=lambda p: estimate[p] / (self.running[p] + 1))
        self.started_contracts.add(self.schemas[path].schema.contract_id)
        share = sum(estimate.values()) / (2 * self.devices)
        left = self.left[path]
        size = min(
            max(self.min_workloads, math.ceil(share / self.seconds_per_workload(path))), self.max_workloads
        )
        if len(left) - size < self.min_workloads:
            size = len(left) if len(left) <= self.max_workloads else len(left) - self.min_workloads
        self.left[path] = left[size:]
        self.running[path] += 1
        return replace(self.schemas[path], workloads=left[:size])

    def finished(self, task: BenchTask, device: str, run_secs: float | None, failed: bool) -> None:
        path = task.schema_path
        self.running[path] -= 1
        if failed:
            self.warm[device].clear()
            return
        if path in self.warm[device] and run_secs is not None:
            seconds, count = self.observed.get(path, (0.0, 0))
            self.observed[path] = (seconds + run_secs, count + len(task.workloads))
        self.warm[device].add(path)

    def evicted(self, devices: Iterable[str]) -> None:
        for device in devices:
            self.warm[device].clear()


class TaskSchedule:
    def __init__(
        self,
        *,
        max_workloads: int = 16,
        min_workloads: int = 2,
        isolate: Iterable[str] = (),
        build_timeout_secs: float = 900.0,
        workload_timeout_secs: float = 300.0,
        startup_timeout_secs: float = 300.0,
    ) -> None:
        self.max_workloads = max_workloads
        self.min_workloads = min_workloads
        self.isolate = frozenset(isolate)
        self.build_timeout_secs = build_timeout_secs
        self.workload_timeout_secs = workload_timeout_secs
        self.startup_timeout_secs = startup_timeout_secs

    def tasks(
        self, plans: Sequence[SchemaPlan], profile: MeasurementProfile, devices: int
    ) -> tuple[list[BenchTask], TaskDealer]:
        tasks, dealt = [], []
        for plan in plans:
            if plan.schema is None or not plan.workloads:
                continue
            whole = BenchTask(
                schema_path=plan.path,
                schema=plan.schema,
                workloads=tuple(plan.workloads),
                profile=profile,
                bench_type=OpBench.for_op(plan.schema.op_type),
            )
            if whole.ranks == 1 and self.runner(whole) == "reuse":
                dealt.append(whole)
                continue
            n = len(plan.workloads)
            count = -(-n // self.max_workloads)
            tasks += [
                replace(whole, workloads=whole.workloads[index * n // count : (index + 1) * n // count])
                for index in range(count)
            ]
        tasks.sort(key=lambda t: (t.ranks, t.cost), reverse=True)
        return tasks, TaskDealer(dealt, devices, self.max_workloads, self.min_workloads)

    def runner(self, task: BenchTask) -> str:
        isolated = task.bench_type.isolate(task.schema) or task.schema.op_type in self.isolate
        return "disposable" if isolated else "reuse"

    def timeout(self, task: BenchTask) -> float:
        return self.build_timeout_secs + self.workload_timeout_secs * len(task.workloads)
