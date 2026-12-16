# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import functools
import os
import shlex
import time
from collections.abc import Iterable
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
    items = tuple(results)
    return {status: sum(item.status == status for item in items) for status in STATUSES}


def _group_counts(results: Iterable[CompileResult], key_fn: Any) -> dict[str, dict[str, int]]:
    groups: dict[str, list[CompileResult]] = {}
    for result in results:
        groups.setdefault(key_fn(result), []).append(result)
    return {
        name: {
            status: sum(item.status == status for item in items)
            for status in STATUSES
            if any(i.status == status for i in items)
        }
        for name, items in sorted(groups.items())
    }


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
        replay_candidate = False
        if lang == "hip":
            package = compiler.hip_package(plan.schema)
            if package is not None:
                hip_packages.setdefault(package, (plan.schema, "candidate", []))[2].append(plan.path)
        elif lang == "triton":
            outcomes.append(
                CompileResult(
                    plan.path,
                    "triton",
                    "fallback",
                    role="candidate",
                    reason=TRITON_STATIC_NOTE,
                    covers=(plan.path,),
                )
            )
        elif lang == "hsaco":
            outcomes.append(
                CompileResult(
                    plan.path,
                    "hsaco",
                    "cached",
                    role="candidate",
                    reason=HSACO_PRECOMPILED_NOTE,
                    covers=(plan.path,),
                )
            )
        else:
            replay_candidate = True
        replay_incumbent = False
        triton_incumbent = False
        for workload in incumbent_workloads:
            inc_schema = workload.opponent.schema
            inc_lang = inc_schema.kernel.language if inc_schema.kernel is not None else ""
            if inc_lang == "hip":
                package = compiler.hip_package(inc_schema)
                if package is not None:
                    hip_packages.setdefault(package, (inc_schema, "incumbent", []))[2].append(plan.path)
            elif inc_lang == "triton":
                triton_incumbent = True
            elif inc_lang != "hsaco":
                replay_incumbent = True
        if triton_incumbent:
            outcomes.append(
                CompileResult(
                    f"{plan.path} [incumbent]",
                    "triton",
                    "fallback",
                    role="incumbent",
                    reason=TRITON_STATIC_NOTE,
                    covers=(plan.path,),
                )
            )
        replay_baseline = bool(baseline_workloads)
        trials = sum(len(w.trace_calls) or 1 for w in plan.workloads)
        if replay_candidate:
            call = functools.partial(
                replay_plan,
                plan,
                profile,
                replay_candidate=True,
                replay_baseline=False,
                replay_incumbent=False,
            )
            replays.append(
                CompileTask(plan.path, "flydsl", call, role="candidate", cost=trials, covers=(plan.path,))
            )
        if replay_baseline:
            call = functools.partial(
                replay_plan,
                plan,
                profile,
                replay_candidate=False,
                replay_baseline=True,
                replay_incumbent=False,
            )
            replays.append(
                CompileTask(
                    f"{plan.path} [baseline]",
                    "flydsl",
                    call,
                    role="baseline",
                    cost=trials,
                    covers=(plan.path,),
                )
            )
        if replay_incumbent:
            call = functools.partial(
                replay_plan,
                plan,
                profile,
                replay_candidate=False,
                replay_baseline=False,
                replay_incumbent=True,
            )
            replays.append(
                CompileTask(
                    f"{plan.path} [incumbent]",
                    "flydsl",
                    call,
                    role="incumbent",
                    cost=trials,
                    covers=(plan.path,),
                )
            )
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
    plan: SchemaPlan,
    profile: MeasurementProfile,
    compiler: Compiler,
    *,
    replay_candidate: bool = True,
    replay_baseline: bool = True,
    replay_incumbent: bool = True,
) -> list[CompileResult]:
    import torch

    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel

    device = torch.device("cuda", 0)
    with compiler.compile_context():
        torch.empty(0, device=device)
    schema = plan.schema
    bench_type = OpBench.for_op(schema.op_type)
    torch.set_grad_enabled(False)
    setup_fallbacks: list[str] = []
    try:
        with compiler.compile_context():
            bench_type.setup(schema)
    except Exception as error:
        setup_fallbacks.append(f"setup: {message(error)}")
    results: list[CompileResult] = []
    candidate = BuiltKernel(schema, None, device)
    if replay_candidate:
        try:
            with compiler.compile_context():
                candidate = BuiltKernel.build(schema, device)
        except Exception as error:
            why = f"the Candidate did not build on the CPU: {message(error)}"
            results.append(
                CompileResult(
                    plan.path,
                    "flydsl",
                    "fallback",
                    role="candidate",
                    reason=why,
                    covers=(plan.path,),
                    fallbacks=tuple([*setup_fallbacks, why]),
                )
            )
            replay_candidate = False
    bench = bench_type(plan.path, candidate, profile, device)
    if replay_candidate:
        results.append(
            _replay_role(
                compiler,
                plan.path,
                plan.path,
                "candidate",
                bench,
                plan.workloads,
                lambda workload, inputs, sizes: candidate.bind(inputs, workload.key.axes, sizes)(),
                device,
                setup_fallbacks,
            )
        )
    if replay_baseline:
        baseline_workloads = [w for w in plan.workloads if isinstance(w.opponent, BaselineOpponent)]
        if baseline_workloads:
            results.append(
                _replay_role(
                    compiler,
                    f"{plan.path} [baseline]",
                    plan.path,
                    "baseline",
                    bench,
                    baseline_workloads,
                    lambda workload, inputs, sizes: _run_opponent(bench, workload, inputs, sizes),
                    device,
                    setup_fallbacks,
                )
            )
    if replay_incumbent:
        incumbent_workloads = [
            w
            for w in plan.workloads
            if isinstance(w.opponent, IncumbentOpponent)
            and (
                w.opponent.schema.kernel is None
                or w.opponent.schema.kernel.language not in ("hip", "triton", "hsaco")
            )
        ]
        if incumbent_workloads:
            results.append(
                _replay_role(
                    compiler,
                    f"{plan.path} [incumbent]",
                    plan.path,
                    "incumbent",
                    bench,
                    incumbent_workloads,
                    lambda workload, inputs, sizes: _run_opponent(bench, workload, inputs, sizes),
                    device,
                    setup_fallbacks,
                )
            )
    return results


def _replay_role(
    compiler: Compiler,
    key: str,
    schema_path: str,
    role: str,
    bench: Any,
    workloads: Iterable[Any],
    invoke: Any,
    device: Any,
    initial_fallbacks: list[str],
) -> CompileResult:
    import torch

    started_ns = time.time_ns()
    started_mono = time.monotonic()
    fallbacks = list(initial_fallbacks)
    requested: set[Any] = set()
    calls = 0
    for workload in workloads:
        sampler = bench.sampler(workload)
        for trial in replay_trials(sampler):
            sizes = sampler.sizes_of(trial)
            kernels: set[Any] = set()
            try:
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
                    invoke(workload, inputs, sizes)
            except Exception as error:
                fallbacks.append(f"the {role} at {workload.key}: {message(error)}")
                requested |= kernels
            else:
                requested |= kernels
                calls += 1
    written, reused = compiler.verify_flydsl_artifacts(requested, started_ns)
    unique_fallbacks = tuple(dict.fromkeys(fallbacks))
    joined = "; ".join(unique_fallbacks)
    if written:
        status, reason = "compiled", (f"left to the GPU: {joined}" if joined else "")
    elif reused:
        status, reason = "cached", (f"left to the GPU: {joined}" if joined else "")
    else:
        status = "fallback"
        reason = joined or "no compiled FlyDSL artifact on disk: the GPU compiles at its first call"
    return CompileResult(
        key,
        "flydsl",
        status,
        role=role,
        reason=reason,
        covers=(schema_path,),
        written=written,
        reused=reused,
        calls=calls,
        fallbacks=unique_fallbacks,
        elapsed_secs=round(time.monotonic() - started_mono, 1),
    )


def _run_opponent(bench: Any, workload: Any, inputs: dict[str, Any], sizes: dict[str, int]) -> None:
    bound = workload.opponent.bind(bench, inputs, workload.key, sizes)
    if bound is not None:
        bound()


def message(error: BaseException) -> str:
    return (getattr(error, "detail", None) or f"{type(error).__name__}: {' '.join(str(error).split())}")[:300]


def device_strides(drawn: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    import torch

    return {name: torch.empty_like(v).stride() for name, v in drawn.items() if torch.is_tensor(v)}
