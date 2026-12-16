###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################


from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from aklr.core.contract.registry import ContractRegistry
from aklr.core.platform import env
from aklr.core.platform.device import DeviceTarget
from aklr.core.validation import traces
from aklr.core.validation._execution import Executor, ResourceRequest
from aklr.core.validation.validators.bench._aot import precompile_bench
from aklr.core.validation.validators.bench._gpu_activity import GpuActivity
from aklr.core.validation.validators.bench._judge._report import BenchReport
from aklr.core.validation.validators.bench._judge._verdict import SchemaVerdict
from aklr.core.validation.validators.bench._measure._profile import MeasurementProfile
from aklr.core.validation.validators.bench._measure._result import WorkloadResult
from aklr.core.validation.validators.bench._measure._schedule import TaskSchedule
from aklr.core.validation.validators.bench._measure._task import BenchTask
from aklr.core.validation.validators.bench._plan._plan import SchemaPlan
from aklr.core.validation.validators.report._finding import Finding, FindingCode
from aklr.core.validation.validators.validator import Validator

if TYPE_CHECKING:
    from pathlib import Path

    from aklr.core.validation._execution import ExecutionFuture
    from aklr.core.validation.report import PlatformRecord
    from aklr.core.validation.validators.validation_scope import ValidationScope

__all__ = ["BenchValidator"]


class BenchValidator(Validator, name="bench"):
    def __init__(
        self,
        devices: Sequence[str],
        *,
        isolate: Iterable[str] = (),
        num_trials: int = 3,
        timed: bool = True,
    ) -> None:
        self.devices = tuple(devices)
        self.timed = timed
        self.schedule = TaskSchedule(isolate=isolate)
        self.profile = MeasurementProfile(num_trials=num_trials)

    def plan(self, scope: ValidationScope, target: DeviceTarget) -> list[SchemaPlan]:
        return SchemaPlan.for_scope(scope, target, env.AKLR_MIN_SPEEDUP, self.timed, self.profile.num_trials)

    def precompile(
        self,
        scope: ValidationScope,
        target: DeviceTarget,
        *,
        cache_dirs: Mapping[str, Path] | None = None,
        workers: int | None = None,
        timeout_secs: float = 1800.0,
        budget_secs: float = 2700.0,
    ) -> dict[str, Any]:
        return precompile_bench(
            scope,
            self,
            target,
            cache_dirs=cache_dirs,
            workers=workers,
            timeout_secs=timeout_secs,
            budget_secs=budget_secs,
        )

    @staticmethod
    def _join_process_group() -> None:
        import torch
        import torch.distributed as dist

        size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(
            "cpu:gloo,cuda:nccl",
            init_method=f"file://{os.path.abspath('rendezvous')}",
            rank=int(os.environ["RANK"]),
            world_size=size,
            device_id=torch.device("cuda", torch.cuda.current_device()) if size > 1 else None,
        )

    def run(self, scope: ValidationScope, platform: PlatformRecord) -> BenchReport:
        activity = GpuActivity.for_devices(self.devices)
        with activity:
            report = self.measure(scope, platform)
        return replace(report, gpu_utilization=activity.utilization())

    def measure(self, scope: ValidationScope, platform: PlatformRecord) -> BenchReport:
        target = DeviceTarget.from_names(platform.arch, platform.hardware)
        if not target.is_complete:
            detail = f"unknown device {platform.arch}/{platform.hardware}"
            return BenchReport.from_findings(
                [Finding.unlocated(FindingCode.PLATFORM_FAULT, detail)], profile=self.profile
            )
        plans = self.plan(scope, target)
        for plan in plans:
            if plan.skipped is not None:
                self.progress.write(f"skipped {plan.path}: kernel.requires: {plan.skipped}")
            traced = [w for w in plan.workloads if w.trace_calls]
            if traced and plan.schema is not None:
                self.progress.write(
                    f"{plan.path}: {len(traced)}/{len(plan.workloads)} workloads on trace calls"
                )
                op = traces.adapter(plan.schema, ContractRegistry.default().get(plan.schema.contract_id))
                for w in traced:
                    self.progress.write(f"  {w.key}: " + " | ".join(op.describe(c) for c in w.trace_calls))
        tasks, dealer = self.schedule.tasks(plans, self.profile, len(self.devices))
        results: dict[str, list[WorkloadResult]] = {p.path: [] for p in plans}
        total = sum(len(task.workloads) for task in tasks) + dealer.workloads
        if total:
            with Executor.for_devices(
                self.devices,
                runner="reuse",
                strategy="device_affinity",
                initializer=self._join_process_group,
                startup_timeout_secs=self.schedule.startup_timeout_secs,
            ) as executor:
                running = {self._submit(executor, task, None): (task, None) for task in tasks}
                recent: list[str] = []
                done = 0
                while True:
                    for device in self._free_devices(running, recent):
                        task = dealer.deal(device)
                        if task is None:
                            break
                        running[self._submit(executor, task, device)] = (task, device)
                    if not running:
                        break
                    finished, _ = wait(running, return_when=FIRST_COMPLETED)
                    for future in [f for f in running if f in finished]:
                        task, device = running.pop(future)
                        devices = future.devices or ((device,) if device is not None else ())
                        if device is None:
                            dealer.evicted(devices)
                        else:
                            failed = future.cancelled() or future.exception() is not None
                            dealer.finished(task, devices[0], future.run_secs, failed)
                        recent = [*devices, *(d for d in recent if d not in devices)]
                        task_results = task.results(future)
                        results[task.schema_path] += task_results
                        done += len(task.workloads)
                        counted = f"[{done:>{len(str(total))}}/{total} {100 * done // total:>3}%]"
                        self.progress.write(f"{counted} {task.summary(task_results)}")
        verdicts = [SchemaVerdict.judge(p, results[p.path], self.profile) for p in plans]
        return BenchReport.from_verdicts(verdicts, self.profile)

    def _free_devices(
        self, running: dict[ExecutionFuture, tuple[BenchTask, str | None]], recent: list[str]
    ) -> list[str]:
        held = {d for future, (_, device) in running.items() if device is None for d in future.devices}
        waiting = [
            task for future, (task, device) in running.items() if device is None and not future.devices
        ]
        dealt = [
            future.devices[0] if future.devices else device
            for future, (_, device) in running.items()
            if device is not None
        ]
        reserved = 0
        for task in waiting:
            if reserved + task.ranks > len(self.devices) - len(held):
                break
            reserved += task.ranks
        free = [d for d in dict.fromkeys([*recent, *self.devices]) if d not in held and d not in dealt]
        return free[: max(0, len(self.devices) - len(held) - reserved - len(dealt))]

    def _submit(self, executor: Executor, task: BenchTask, device: str | None) -> ExecutionFuture:
        return executor.submit(
            task.run,
            timeout_secs=self.schedule.timeout(task),
            resource_request=ResourceRequest(count=task.ranks),
            runner=self.schedule.runner(task),
            metadata=None if device is None else {"device": device},
        )
