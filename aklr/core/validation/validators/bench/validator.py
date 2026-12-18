###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################


from __future__ import annotations

import os
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import as_completed
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from aklr.core import aot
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
        workers: int = 1,
        timeout_secs: float = 1800.0,
        budget_secs: float = 2700.0,
    ) -> dict[str, Any]:
        aot.AOTBackend.check_target(target)
        arch = os.environ.get("GPU_ARCHS")
        if arch != target.arch:
            raise ValueError(f"GPU_ARCHS is {arch}, not {target.arch}")
        start = time.monotonic()
        plans = self.plan(scope, target) if scope.bench_paths else []
        requests, outcomes = self.schedule.compile_requests(plans, self.profile)
        outcomes.extend(
            aot.compile(
                requests, target=target, workers=workers, timeout_secs=timeout_secs, budget_secs=budget_secs
            )
        )
        counts = Counter(item.status for item in outcomes)
        by_backend: dict[str, Counter] = {}
        by_role: dict[str, Counter] = {}
        for item in outcomes:
            by_backend.setdefault(item.backend, Counter())[item.status] += 1
            by_role.setdefault(item.role or "helper", Counter())[item.status] += 1

        return {
            "schema_paths": sorted(map(scope.relative_path, scope.bench_paths)),
            "base": scope.base_sha,
            "timed": self.timed,
            "num_trials": self.profile.num_trials,
            "target": {"arch": target.arch, "hardware": target.hardware},
            "workers": workers,
            "elapsed_secs": round(time.monotonic() - start, 1),
            "statuses": {
                status: counts[status]
                for status in aot.CompileStatus
                if status != aot.CompileStatus.REQUESTED
            },
            "by_backend": by_backend,
            "by_role": by_role,
            "outcomes": [asdict(item) for item in sorted(outcomes, key=lambda item: (item.key, item.role))],
        }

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
        return BenchReport.from_verdicts(verdicts, self.profile)
