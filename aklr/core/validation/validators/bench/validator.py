###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################


from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from concurrent.futures import as_completed
from typing import TYPE_CHECKING

from aklr.core.contract.registry import ContractRegistry
from aklr.core.platform import env
from aklr.core.platform.device import DeviceTarget
from aklr.core.validation import traces
from aklr.core.validation._execution import Executor, ResourceRequest
from aklr.core.validation.validators.bench._judge._report import BenchReport
from aklr.core.validation.validators.bench._judge._verdict import SchemaVerdict
from aklr.core.validation.validators.bench._measure._profile import MeasurementProfile
from aklr.core.validation.validators.bench._measure._result import WorkloadResult
from aklr.core.validation.validators.bench._measure._schedule import TaskSchedule
from aklr.core.validation.validators.bench._plan._plan import SchemaPlan
from aklr.core.validation.validators.report._finding import Finding, FindingCode
from aklr.core.validation.validators.validator import Validator

if TYPE_CHECKING:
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
        check_repeat: bool = False,
    ) -> None:
        self.devices = tuple(devices)
        self.timed = timed
        self.schedule = TaskSchedule(isolate=isolate)
        self.profile = MeasurementProfile(num_trials=num_trials, is_repeat_checked=check_repeat)

    def plan(self, scope: ValidationScope, target: DeviceTarget) -> list[SchemaPlan]:
        return SchemaPlan.for_scope(scope, target, env.AKLR_MIN_SPEEDUP, self.timed, self.profile.num_trials)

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
        tasks = self.schedule.tasks(plans, self.profile)
        results: dict[str, list[WorkloadResult]] = {p.path: [] for p in plans}
        if tasks:
            with Executor.for_devices(
                self.devices,
                runner="reuse",
                initializer=self._join_process_group,
                startup_timeout_secs=self.schedule.startup_timeout_secs,
            ) as executor:
                futures = {
                    executor.submit(
                        task.run,
                        timeout_secs=self.schedule.timeout(task),
                        resource_request=ResourceRequest(count=task.ranks),
                        runner=self.schedule.runner(task),
                    ): task
                    for task in tasks
                }
                width = len(str(len(futures)))
                for done, future in enumerate(as_completed(futures), start=1):
                    task = futures[future]
                    task_results = task.results(future)
                    results[task.schema_path] += task_results
                    counted = f"[{done:>{width}}/{len(futures)} {100 * done // len(futures):>3}%]"
                    self.progress.write(f"{counted} {task.summary(task_results)}")
        verdicts = [SchemaVerdict.judge(p, results[p.path], self.profile) for p in plans]
        return BenchReport.from_verdicts(verdicts, self.profile, env.AKLR_MIN_SPEEDUP if self.timed else None)
