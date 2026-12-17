# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import functools
import os
import shlex
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from aklr.core.aot import Compiler, CompileResult, CompileTask
from aklr.core.aot.async_compile import available_resources, default_workers
from aklr.core.aot.compiler import STATUSES
from aklr.core.validation.validators.bench._measure._op_bench import OpBench
from aklr.core.validation.validators.bench._plan._opponent import BaselineOpponent, IncumbentOpponent

if TYPE_CHECKING:
    from aklr.core.contract.op import OpContract
    from aklr.core.platform.device import DeviceTarget
    from aklr.core.validation.validators.bench._measure._input_sampler import InputSampler
    from aklr.core.validation.validators.bench._measure._profile import MeasurementProfile
    from aklr.core.validation.validators.bench._plan._plan import SchemaPlan
    from aklr.core.validation.validators.bench.validator import BenchValidator
    from aklr.core.validation.validators.validation_scope import ValidationScope

__all__ = ["bench_tasks", "device_strides", "precompile_bench", "replay_plan", "replay_trials"]

HEAVY = float("inf")
RUNTIME_HELPERS = "runtime helpers"
TRITON_STATIC_NOTE = "Triton kernels compile in static validation shards or at their first GPU call"
HSACO_PRECOMPILED_NOTE = "kernel embeds a precompiled HSACO binary"


def precompile_bench(
    scope: ValidationScope,
    bench: BenchValidator,
    target: DeviceTarget,
    *,
    workers: int | None = None,
    timeout_secs: float = 1800.0,
    budget_secs: float = 2700.0,
) -> dict[str, Any]:
    started = time.monotonic()
    compiler = Compiler(target)
    if os.environ.get("GPU_ARCHS") != target.arch:
        raise ValueError(
            f"GPU_ARCHS is {os.environ.get('GPU_ARCHS')}, not {target.arch}: the GPU bench's caches are keyed by it"
        )
    cpus, memory = available_resources()
    actual_workers = workers or default_workers(cpus, memory)
    plans = bench.plan(scope, target) if scope.schema_paths else []
    tasks, outcomes = bench_tasks(compiler, plans, bench.profile)
    batch_results = compiler.compile_batch(
        tasks, workers=workers, timeout_secs=timeout_secs, budget_secs=budget_secs
    )
    all_results = (*outcomes, *batch_results)
    return {
        "schema_paths": sorted(map(scope.relative_path, scope.bench_paths)),
        "base": scope.base_sha,
        "timed": bench.timed,
        "num_trials": bench.profile.num_trials,
        "target": {"arch": target.arch, "hardware": target.hardware, "cu_num": compiler.cu_num},
        "workers": actual_workers,
        "cpus": cpus,
        "memory_gib": round(memory / 2**30, 1),
        "elapsed_secs": round(time.monotonic() - started, 1),
        "statuses": _count_statuses(all_results),
        "by_backend": _group_counts(all_results, lambda r: r.backend),
        "by_role": _group_counts(all_results, lambda r: r.role or "other"),
        "outcomes": [result.as_dict() for result in sorted(all_results, key=lambda r: (r.key, r.role))],
    }


def _count_statuses(results: Iterable[CompileResult]) -> dict[str, int]:
    counts = Counter(item.status for item in results)
    return {status: counts[status] for status in STATUSES}


def _group_counts(results: Iterable[CompileResult], key_fn: Any) -> dict[str, dict[str, int]]:
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for result in results:
        groups[key_fn(result)][result.status] += 1
    return {name: dict(counts) for name, counts in sorted(groups.items())}


def bench_ranks(schema: OpContract) -> int:
    return OpBench.for_op(schema.op_type).ranks(schema)


def replay_trials(sampler: InputSampler) -> range:
    return range(len(sampler.calls)) if sampler.calls else range(1)


def bench_tasks(
    compiler: Compiler, plans: list[SchemaPlan], profile: MeasurementProfile
) -> tuple[list[CompileTask], list[CompileResult]]:
    replays: list[CompileTask] = []
    outcomes: list[CompileResult] = []
    commands: dict[tuple[str, ...], list[str]] = {}
    against_baseline: list[OpContract] = []
    hip_packages: dict[str, tuple[OpContract, str, list[str]]] = {}
    has_single_rank = False
    for plan in plans:
        reason = skip_reason(plan)
        if reason is not None:
            outcomes.append(
                CompileResult(
                    plan.path, "runtime", "skipped", role="candidate", reason=reason, covers=(plan.path,)
                )
            )
            continue
        baseline_workloads = [w for w in plan.workloads if isinstance(w.opponent, BaselineOpponent)]
        incumbent_workloads = [w for w in plan.workloads if isinstance(w.opponent, IncumbentOpponent)]
        if baseline_workloads:
            against_baseline.append(plan.schema)
        ranks = bench_ranks(plan.schema)
        lang = plan.schema.kernel.language if plan.schema.kernel is not None else "runtime"
        if ranks > 1:
            found = [
                command
                for workload in baseline_workloads
                for command in compiler.aot_commands(plan.schema, workload.key.axes, ranks)
            ]
            for command in dict.fromkeys(found):
                commands.setdefault(command, []).append(plan.path)
            outcomes.append(
                CompileResult(
                    plan.path,
                    lang,
                    "fallback",
                    role="candidate",
                    reason=several_ranks_reason(ranks, found),
                    covers=(plan.path,),
                )
            )
            continue
        has_single_rank = True
        calls = [("candidate", plan.path, plan.schema, plan.workloads)]
        if baseline_workloads:
            calls.append(("baseline", f"{plan.path} [baseline]", plan.schema, baseline_workloads))
        incumbents = defaultdict(list)
        for workload in incumbent_workloads:
            incumbents[workload.opponent.path].append(workload)
        for path, group in incumbents.items():
            calls.append(("incumbent", f"{plan.path} [incumbent {path}]", group[0].opponent.schema, group))
        for role, key, schema, workloads in calls:
            backend = schema.kernel.language
            if role == "baseline":
                reason = schema.baseline.aot_replay_unavailable
                if reason:
                    outcomes.append(CompileResult(key, "runtime", "fallback", role, reason, (plan.path,)))
                    continue
            elif backend == "hip":
                package = compiler.hip_package(schema)
                if package is not None:
                    hip_packages.setdefault(package, (schema, role, []))[2].append(plan.path)
                continue
            elif backend in ("triton", "hsaco"):
                status, note = (
                    ("fallback", TRITON_STATIC_NOTE)
                    if backend == "triton"
                    else ("cached", HSACO_PRECOMPILED_NOTE)
                )
                outcomes.append(CompileResult(key, backend, status, role, note, (plan.path,)))
                continue
            trials = sum(len(w.trace_calls) or 1 for w in workloads)
            call = functools.partial(replay_plan, replace(plan, workloads=tuple(workloads)), profile, role)
            replays.append(CompileTask(key, "flydsl", call, role=role, cost=trials, covers=(plan.path,)))
    tasks = [
        CompileTask(
            module,
            "aiter",
            functools.partial(Compiler.compile_aiter_module, name=module),
            role="baseline",
            cost=HEAVY,
            heavy=True,
        )
        for module in compiler.aiter_modules(against_baseline, ranks_of=bench_ranks)
    ]
    tasks += [
        CompileTask(
            shlex.join(command[1:]),
            "flydsl",
            functools.partial(Compiler.compile_command, argv=command),
            role="baseline",
            cost=HEAVY,
            heavy=True,
            covers=tuple(paths),
        )
        for command, paths in commands.items()
    ]
    tasks += [
        CompileTask(
            package,
            "hip",
            functools.partial(Compiler.compile_hip, schema=schema, role=role),
            role=role,
            cost=HEAVY,
            covers=tuple(sorted(set(paths))),
        )
        for package, (schema, role, paths) in sorted(hip_packages.items())
    ]
    if has_single_rank:
        tasks.append(
            CompileTask(
                RUNTIME_HELPERS, "runtime", Compiler.compile_runtime_helpers, role="runtime", cost=HEAVY
            )
        )
    return tasks + replays, outcomes


def skip_reason(plan: SchemaPlan) -> str | None:
    if plan.schema is None or plan.findings:
        return f"bench's plan: {'; '.join(f.detail for f in plan.findings) or 'no schema'}"
    if plan.skipped is not None:
        return f"kernel.requires: {plan.skipped}"
    if not plan.workloads:
        return "no workload to bench"
    return None


def several_ranks_reason(ranks: int, commands: list[tuple[str, ...]]) -> str:
    reason = f"bench runs it on {ranks} ranks: the Candidate compiles at its first call on the GPU"
    if commands:
        named = "; ".join(shlex.join(command[1:]) for command in dict.fromkeys(commands))
        return f"{reason}; its Baseline's kernels compile ahead by {named}"
    return (
        f"{reason}; its Baseline has no ahead-of-time command at these workloads, or bench times against none"
    )


def replay_plan(
    plan: SchemaPlan, profile: MeasurementProfile, role: str, compiler: Compiler
) -> CompileResult:
    import torch

    from aklr.core.runtime.dispatch import KernelDispatcher
    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel

    device = torch.device("cuda", 0)
    schema = plan.schema
    bench_type = OpBench.for_op(schema.op_type)
    fallbacks = []
    requested = set()
    with torch.no_grad():
        try:
            with compiler.compile_context():
                if role == "baseline":
                    bench_type.setup(schema)
                candidate = (
                    BuiltKernel.build(schema, device)
                    if role == "candidate"
                    else BuiltKernel(schema, KernelDispatcher(schema), device)
                )
        except Exception as error:
            return CompileResult(plan.path, "flydsl", "fallback", role, message(error))
        bench = bench_type(plan.path, candidate, profile, device)
        for workload in plan.workloads:
            sampler = bench.sampler(workload)
            for trial in replay_trials(sampler):
                try:
                    sizes = sampler.sizes_of(trial)
                    drawn = sampler.draw_meta(trial)
                    strides = device_strides(drawn)
                    with compiler.compile_context() as kernels:
                        inputs = {
                            name: torch.empty_strided(
                                value.shape, strides[name], dtype=value.dtype, device=device
                            )
                            if name in strides
                            else value
                            for name, value in drawn.items()
                        }
                        if role == "candidate":
                            bound = candidate.bind(inputs, workload.key.axes, sizes)
                        else:
                            bound = workload.opponent.bind(bench, inputs, workload.key, sizes)
                        if bound is not None:
                            bound()
                    requested.update(kernels)
                except Exception as error:
                    fallbacks.append(f"the {role} at {workload.key}: {message(error)}")
    if not requested and not fallbacks:
        fallbacks.append("no FlyDSL specialization requested")
    return CompileResult(
        plan.path,
        "flydsl",
        "requested" if requested else "fallback",
        role,
        reason="; ".join(fallbacks[:3]),
        calls=len(requested),
        fallbacks=tuple(fallbacks),
    )


def message(error: BaseException) -> str:
    return (getattr(error, "detail", None) or f"{type(error).__name__}: {' '.join(str(error).split())}")[:300]


def device_strides(drawn: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    import torch

    return {name: torch.empty_like(v).stride() for name, v in drawn.items() if torch.is_tensor(v)}
