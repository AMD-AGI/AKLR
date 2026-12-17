###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################


from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import partial
from types import FunctionType

from aklr.core import aot
from aklr.core.contract.op import OpContract
from aklr.core.validation.validators.bench._measure._op_bench import OpBench
from aklr.core.validation.validators.bench._measure._profile import MeasurementProfile
from aklr.core.validation.validators.bench._measure._task import BenchTask
from aklr.core.validation.validators.bench._plan._opponent import BaselineOpponent, IncumbentOpponent
from aklr.core.validation.validators.bench._plan._plan import SchemaPlan

__all__ = ["TaskSchedule"]


def _compile_flush_l2_cache(backend: aot.AOTBackend) -> aot.CompileOutcome:
    import torch
    import triton
    from triton.runtime.jit import MockTensor

    from aklr.core.utils import testing

    size = 2**30 // 4
    return backend.compile_launch(
        testing._flush_l2_cache_kernel,
        MockTensor(torch.int32, [size]),
        MockTensor(torch.int32, [triton.cdiv(size, 4096)]),
        size,
        4096,
    )


@dataclass(frozen=True)
class CompileRequest:
    key: str
    role: str
    calls: Callable[[], Iterable[tuple[str, Callable[[], object]]]]
    schema: OpContract | None = None
    ranks: int = 1
    cost: float = 1.0
    covers: tuple[str, ...] = ()

    def _library_calls(self) -> Iterator[tuple[str, Callable[[], object]]]:
        from aiter.jit.utils.torch_guard import NONE_WRAPPED_OP

        def dependency(code, offset, function, first):
            if isinstance(function, partial):
                function = function.func
            if type(function).__module__ == "tilelang.jit":
                from tilelang.jit import JITImpl

                if isinstance(function, JITImpl):
                    raise RuntimeError("TileLang JIT requires a separate target outside FlyDSL discovery")
            if isinstance(function, FunctionType):
                op = getattr(function, "__wrapped__", None)
                if (
                    isinstance(op, FunctionType)
                    and op.__name__ in NONE_WRAPPED_OP
                    and (op.__module__ or "").startswith("aiter.")
                ):
                    raise RuntimeError(f"AITER has no fake dispatch for {op.__module__}.{op.__name__}")

        if not hasattr(sys, "monitoring"):
            raise RuntimeError("native call discovery requires Python 3.12")
        events = sys.monitoring
        tool = next(i for i in range(6) if events.get_tool(i) is None)
        events.use_tool_id(tool, "AOT dependency discovery")
        try:
            events.register_callback(tool, events.events.CALL, dependency)
            events.set_events(tool, events.events.CALL)
            yield from self.calls()
        finally:
            events.set_events(tool, 0)
            events.register_callback(tool, events.events.CALL, None)
            events.free_tool_id(tool)

    def task(self) -> aot.CompileTask | aot.CompileOutcome:
        covers = self.covers or (self.key,)
        kernel = None if self.schema is None else self.schema.kernel
        language = "unknown" if kernel is None else kernel.language
        if self.ranks > 1:
            reason = (
                f"{self.ranks} ranks: the dry run replays one process, so these calls compile at their first call"
                " on the GPU"
            )
            return aot.CompileOutcome(self.key, language, "fallback", self.role, reason, covers)
        if self.schema is None or language == "flydsl":
            return aot.AOTBackend.resolve("flydsl").task(
                self.key,
                self._library_calls if self.schema is None else self.calls,
                role=self.role,
                cost=self.cost,
                covers=covers,
            )
        if kernel is None:
            return aot.CompileOutcome(
                self.key, language, "skipped", self.role, "the schema has no kernel", covers
            )
        if language == "hsaco":
            return aot.CompileOutcome(self.key, language, "cached", self.role, "embedded HSACO", covers)
        if language == "hip" and (package := aot.AOTBackend.resolve("hip").package(self.schema)):
            run = partial(aot.AOTBackend.resolve("hip").compile, schema=self.schema, role=self.role)
            return aot.CompileTask(package, "hip", run, self.role, self.cost, covers=covers)
        reason = (
            f"{language} compiles at its first call on the GPU, unless static extraction compiled it already"
        )
        return aot.CompileOutcome(self.key, language, "fallback", self.role, reason, covers)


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
    ) -> tuple[list[CompileRequest | aot.CompileTask], list[aot.CompileOutcome]]:
        requests: list[CompileRequest | aot.CompileTask] = []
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
                    CompileRequest(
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
            requests.append(aot.CompileTask("flush_l2_cache", "triton", _compile_flush_l2_cache, "helper"))
        return requests, outcomes

    def runner(self, task: BenchTask) -> str:
        isolated = task.bench_type.isolate(task.schema) or task.schema.op_type in self.isolate
        return "disposable" if isolated else "reuse"

    def timeout(self, task: BenchTask) -> float:
        return self.build_timeout_secs + self.workload_timeout_secs * len(task.workloads)
