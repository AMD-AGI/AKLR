###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################


from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from functools import partial

from aklr.core import aot
from aklr.core.validation.validators.bench._measure._op_bench import OpBench
from aklr.core.validation.validators.bench._measure._profile import MeasurementProfile
from aklr.core.validation.validators.bench._measure._task import BenchTask
from aklr.core.validation.validators.bench._plan._opponent import BaselineOpponent, IncumbentOpponent
from aklr.core.validation.validators.bench._plan._plan import SchemaPlan

__all__ = ["TaskSchedule"]


class TaskSchedule:
    def __init__(
        self,
        *,
        max_workloads: int = 16,
        isolate: Iterable[str] = (),
        build_timeout_secs: float = 900.0,
        workload_timeout_secs: float = 300.0,
        startup_timeout_secs: float = 300.0,
    ) -> None:
        self.max_workloads = max_workloads
        self.isolate = frozenset(isolate)
        self.build_timeout_secs = build_timeout_secs
        self.workload_timeout_secs = workload_timeout_secs
        self.startup_timeout_secs = startup_timeout_secs

    @staticmethod
    def _task(plan: SchemaPlan, profile: MeasurementProfile) -> BenchTask:
        return BenchTask(plan.path, plan.schema, plan.workloads, profile, OpBench.for_op(plan.schema.op_type))

    def tasks(self, plans: Sequence[SchemaPlan], profile: MeasurementProfile) -> list[BenchTask]:
        tasks = []
        for plan in plans:
            if plan.schema is None or not plan.workloads:
                continue
            task = self._task(plan, profile)
            n = len(task.workloads)
            count = -(-n // self.max_workloads)
            for i in range(count):
                tasks.append(replace(task, workloads=task.workloads[i * n // count : (i + 1) * n // count]))
        return sorted(tasks, key=lambda t: (t.ranks, t.cost), reverse=True)

    @classmethod
    def compile_requests(
        cls, plans: Sequence[SchemaPlan], profile: MeasurementProfile
    ) -> tuple[list[aot.CompileRequest | aot.CompileTask], list[aot.CompileOutcome]]:
        requests: list[aot.CompileRequest | aot.CompileTask] = []
        outcomes = []
        single_rank = False
        for plan in plans:
            schema, path = plan.schema, plan.path
            if schema is None or plan.findings or plan.skipped or not plan.workloads:
                reason = plan.skipped or "; ".join(f.detail for f in plan.findings) or "no workload to bench"
                outcomes.append(aot.CompileOutcome(path, "unknown", "skipped", "candidate", reason, (path,)))
                continue
            task = cls._task(plan, profile)
            groups = {("candidate", ""): (schema, list(task.workloads))}
            for workload in task.workloads:
                opponent = workload.opponent
                if isinstance(opponent, BaselineOpponent):
                    groups.setdefault((opponent.label, ""), (None, []))[1].append(workload)
                elif isinstance(opponent, IncumbentOpponent):
                    groups.setdefault((opponent.label, opponent.path), (opponent.schema, []))[1].append(
                        workload
                    )
            single_rank = single_rank or task.ranks == 1
            for (role, opponent_path), (called, workloads) in groups.items():
                label = f"{role} {opponent_path}" if opponent_path else role
                key = path if role == "candidate" else f"{path} [{label}]"
                replay = replace(task, workloads=tuple(workloads))
                requests.append(
                    aot.CompileRequest(
                        key,
                        role,
                        partial(replay.calls, role=role),
                        schema=called,
                        ranks=task.ranks,
                        cost=sum(len(w.trace_calls) or 1 for w in workloads),
                        covers=(path,),
                    )
                )
        if single_rank:
            requests.append(aot.flush_l2_cache_task())
        return requests, outcomes

    def runner(self, task: BenchTask) -> str:
        isolated = task.bench_type.isolate(task.schema) or task.schema.op_type in self.isolate
        return "disposable" if isolated else "reuse"

    def timeout(self, task: BenchTask) -> float:
        return self.build_timeout_secs + self.workload_timeout_secs * len(task.workloads)
