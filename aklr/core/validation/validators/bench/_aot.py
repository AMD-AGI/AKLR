# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import dataclasses
import functools
import os
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aklr.core.aot import CompileOutcome, Compiler, CompileTask
from aklr.core.validation.validators.bench._measure._op_bench import OpBench
from aklr.core.validation.validators.bench._plan._opponent import BaselineOpponent

if TYPE_CHECKING:
    from aklr.core.contract.op import OpContract
    from aklr.core.platform.device import DeviceTarget
    from aklr.core.validation.validators.bench._measure._input_sampler import InputSampler
    from aklr.core.validation.validators.bench._measure._profile import MeasurementProfile
    from aklr.core.validation.validators.bench._plan._plan import SchemaPlan
    from aklr.core.validation.validators.bench.validator import BenchValidator
    from aklr.core.validation.validators.validation_scope import ValidationScope

__all__ = ["bench_tasks", "device_strides", "metadata_draw", "precompile_bench", "replay_plan"]

HEAVY = float("inf")
RUNTIME_HELPERS = "runtime helpers"


def precompile_bench(
    scope: ValidationScope,
    bench: BenchValidator,
    target: DeviceTarget,
    *,
    cache_dirs: Mapping[str, Path] | None = None,
    workers: int | None = None,
    timeout_secs: float = 1800.0,
    budget_secs: float = 2700.0,
) -> dict[str, Any]:
    compiler = Compiler(target)
    if os.environ.get("GPU_ARCHS") != target.arch:
        raise ValueError(
            f"GPU_ARCHS is {os.environ.get('GPU_ARCHS')}, not {target.arch}: the GPU bench's caches are keyed by it"
        )
    plans = bench.plan(scope, target) if scope.schema_paths else []
    tasks, outcomes = bench_tasks(compiler, plans, bench.profile)
    report = compiler.compile_batch(
        tasks, cache_dirs=cache_dirs, workers=workers, timeout_secs=timeout_secs, budget_secs=budget_secs
    )
    report = dataclasses.replace(report, outcomes=(*outcomes, *report.outcomes))
    return {
        "schema_paths": sorted(map(scope.relative_path, scope.bench_paths)),
        "base": scope.base_sha,
        "timed": bench.timed,
        "num_trials": bench.profile.num_trials,
        "target": {"arch": target.arch, "hardware": target.hardware, "cu_num": compiler.cu_num},
        **report.as_dict(),
    }


def bench_ranks(schema: OpContract) -> int:
    return OpBench.for_op(schema.op_type).ranks(schema)


def bench_tasks(
    compiler: Compiler, plans: list[SchemaPlan], profile: MeasurementProfile
) -> tuple[list[CompileTask], list[CompileOutcome]]:
    replays: list[CompileTask] = []
    outcomes: list[CompileOutcome] = []
    commands: dict[tuple[str, ...], list[str]] = {}
    against_baseline = []
    replayed = {}
    for plan in plans:
        reason = skip_reason(plan)
        if reason is not None:
            outcomes.append(CompileOutcome(plan.path, "replay", "skipped", reason, (plan.path,)))
            continue
        baseline_workloads = [w for w in plan.workloads if isinstance(w.opponent, BaselineOpponent)]
        if baseline_workloads:
            against_baseline.append(plan.schema)
        ranks = bench_ranks(plan.schema)
        if ranks > 1:
            found = [
                command
                for workload in baseline_workloads
                for command in compiler.aot_commands(plan.schema, workload.key.axes, ranks)
            ]
            for command in dict.fromkeys(found):
                commands.setdefault(command, []).append(plan.path)
            reason = several_ranks_reason(ranks, found)
            outcomes.append(CompileOutcome(plan.path, "replay", "fallback", reason, (plan.path,)))
            continue
        trials = sum(len(w.trace_calls) or profile.num_trials for w in plan.workloads)
        call = functools.partial(replay_plan, plan, profile)
        replays.append(CompileTask(plan.path, "replay", call, trials, (plan.path,)))
        replayed[plan.path] = plan.schema
    tasks = [
        CompileTask(module, "aiter_module", module, HEAVY)
        for module in compiler.aiter_modules(against_baseline, ranks_of=bench_ranks)
    ]
    tasks += [
        CompileTask(shlex.join(command[1:]), "command", command, HEAVY, tuple(paths))
        for command, paths in commands.items()
    ]
    packages: dict[str, list[str]] = {}
    for path, schema in sorted(replayed.items()):
        package = compiler.hip_package(schema)
        if package is not None:
            packages.setdefault(package, []).append(path)
    tasks += [
        CompileTask(package, "hip", replayed[paths[0]], HEAVY, tuple(paths))
        for package, paths in packages.items()
    ]
    if replays:
        tasks.append(CompileTask(RUNTIME_HELPERS, "runtime_helpers", cost=HEAVY))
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


def replay_plan(plan: SchemaPlan, profile: MeasurementProfile, compiler: Compiler) -> dict[str, Any]:
    import torch

    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel

    device = torch.device("cuda", 0)
    with compiler.compile_context():
        torch.empty(0, device=device)
    schema = plan.schema
    bench_type = OpBench.for_op(schema.op_type)
    torch.set_grad_enabled(False)
    fallbacks = []
    try:
        with compiler.compile_context():
            bench_type.setup(schema)
    except Exception as error:
        fallbacks.append(f"setup: {message(error)}")
    try:
        with compiler.compile_context():
            candidate = BuiltKernel.build(schema, device)
    except Exception as error:
        return {
            "calls": 0,
            "fallbacks": [*fallbacks, f"the Candidate did not build on the CPU: {message(error)}"],
        }
    bench = bench_type(plan.path, candidate, profile, device)
    sides = {"Candidate": functools.partial(candidate_call, candidate)}
    if plan.is_timed:
        sides["opponent"] = functools.partial(opponent_call, bench)
    calls = 0
    for side, side_call in sides.items():
        for workload in plan.workloads:
            sampler = bench.sampler(workload)
            replayed: list[dict[str, int]] = []
            for trial in range(sampler.num_trials(profile.num_trials)):
                sizes = sampler.sizes_of(trial)
                if sizes in replayed:
                    continue
                replayed.append(sizes)
                try:
                    drawn = metadata_draw(sampler, trial)
                    strides = device_strides(drawn)
                    with compiler.compile_context():
                        inputs = {
                            name: torch.empty_strided(
                                value.shape, strides[name], dtype=value.dtype, device=device
                            )
                            if name in strides
                            else value
                            for name, value in drawn.items()
                        }
                        side_call(workload, inputs, sizes)
                except Exception as error:
                    fallbacks.append(f"the {side} at {workload.key}: {message(error)}")
                else:
                    calls += 1
    return {"calls": calls, "fallbacks": fallbacks}


def message(error: BaseException) -> str:
    return (getattr(error, "detail", None) or f"{type(error).__name__}: {' '.join(str(error).split())}")[:300]


def candidate_call(candidate: Any, workload: Any, inputs: dict[str, Any], sizes: dict[str, int]) -> None:
    candidate.bind(inputs, workload.key.axes, sizes)()


def opponent_call(bench: Any, workload: Any, inputs: dict[str, Any], sizes: dict[str, int]) -> None:
    bound = workload.opponent.bind(bench, inputs, workload.key, sizes)
    if bound is not None:
        bound()


def metadata_draw(sampler: InputSampler, trial: int) -> dict[str, Any]:
    import torch

    from aklr.core.contract import semantics
    from aklr.core.validation import traces
    from aklr.core.validation.validators.contract_workload import ContractWorkload
    from aklr.core.validation.validators.workload_key import WorkloadKey

    sizes = sampler.sizes_of(trial)
    workload = ContractWorkload.of(sampler.schema, sampler.axes, sizes)
    contract, point = workload.contract, workload.point
    scalars = workload.workload_json.get("scalars", {})
    inputs = {}
    for name in workload.schema.inputs:
        if name in scalars:
            inputs[name] = scalars[name]
        elif name in workload.distributions:
            dtype = semantics.torch_dtypes(point.dtypes[name])[0]
            inputs[name] = torch.empty(
                contract.dtype_storage_shape_of(name, point), dtype=dtype, device="meta"
            )
    if sampler.calls:
        from torch._subclasses.fake_tensor import FakeTensorMode

        generator = torch.Generator().manual_seed(
            WorkloadKey.seed(sampler.schema.name, sizes, f"trial {trial}")
        )
        with FakeTensorMode():
            traced = traces.adapter(workload.schema, contract).tensors(sampler.calls[trial], generator)
        inputs |= {
            name: torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device="meta")
            for name, t in traced.items()
        }
    return inputs


def device_strides(drawn: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    import torch

    return {name: torch.empty_like(v).stride() for name, v in drawn.items() if torch.is_tensor(v)}
