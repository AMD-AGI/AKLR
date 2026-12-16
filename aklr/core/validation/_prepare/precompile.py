# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import argparse
import contextlib
import functools
import importlib
import importlib.util
import json
import os
import pickle
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aklr.core.validation._prepare.triton_aot import compile_triton_candidates

if TYPE_CHECKING:
    from aklr.core.platform.device import DeviceTarget
    from aklr.core.validation import BenchValidator, ValidationScope
    from aklr.core.validation.validators.bench import InputSampler

MODULE = "aklr.core.validation._prepare.precompile"
CPUS_PER_WORKER = 8
MEMORY_PER_WORKER = 16 * 2**30
STATUSES = ("compiled", "partial", "unsupported", "skipped", "failed", "timed_out", "not_started")
AOT_FAILURES = ("failed", "timed_out", "not_started")
AOT_CONTRACT_ID = "mega_moe@1.0"
AOT_RANKS = 8
AOT_FIXED = ("--mtpr", "8192", "--quant", "a8w4")
AITER_MODULE_BUILDS = 2
MEMORY_PER_COMPILE_JOB = 1_500_000_000


@dataclass(frozen=True)
class Gpu:
    arch: str
    hardware: str
    device_name: str
    cu_num: int


GPUS = {("gfx950", "MI355X"): Gpu("gfx950", "MI355X", "AMD Instinct MI355X", 256)}


@dataclass(frozen=True)
class Unit:
    name: str
    argv: list[str]
    result: Path | None
    log: Path
    cost: float
    schemas: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=f"python -m {MODULE}", description="Compile on a CPU what bench compiles on its first calls."
    )
    parser.add_argument(
        "paths", nargs="*", type=Path, metavar="PATH", help="schema files, as validate's PATH (default: all)"
    )
    parser.add_argument("--under", metavar="DIR", help="the schemas under DIR, as validate --under")
    parser.add_argument("--exclude", metavar="DIR", help="not the schemas under DIR, as validate --exclude")
    parser.add_argument("--base", help="a git ref, as validate --base")
    parser.add_argument("--no-timing", action="store_true", help="as validate --no-timing: no opponent")
    parser.add_argument(
        "--num-trials", type=int, default=3, help="as validate --num-trials (default: %(default)s)"
    )
    parser.add_argument("--target", default="gfx950", help="the GPU's arch (default: %(default)s)")
    parser.add_argument("--hardware", default="MI355X", help="the GPU's model (default: %(default)s)")
    parser.add_argument("--out", type=Path, metavar="STATS.json", help="(required)")
    parser.add_argument(
        "--workers", type=int, help="schemas replayed at once (default: from the CPUs and memory)"
    )
    parser.add_argument(
        "--timeout-secs", type=float, default=1800.0, help="for one schema (default: %(default)s)"
    )
    parser.add_argument(
        "--budget-secs", type=float, default=2700.0, help="no schema starts after this (default: %(default)s)"
    )
    parser.add_argument("--replay", nargs=2, type=Path, metavar=("PLAN", "RESULT"), help=argparse.SUPPRESS)
    parser.add_argument("--replay-runner", type=Path, metavar="RESULT", help=argparse.SUPPRESS)
    parser.add_argument("--build-aiter-module", metavar="NAME", help=argparse.SUPPRESS)
    parser.add_argument("--build-hip", nargs=2, metavar=("SCHEMA", "ARCH"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.replay:
        return replay_schema(*args.replay)
    if args.replay_runner:
        return replay_runner(args.replay_runner)
    if args.build_aiter_module:
        return build_aiter_module(args.build_aiter_module)
    if args.build_hip:
        return build_hip(Path(args.build_hip[0]), args.build_hip[1])
    if args.out is None:
        parser.error("--out is required")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be at least 1")

    from aklr.core.platform.device import DeviceTarget
    from aklr.core.validation import BenchValidator, ValidationScope

    try:
        scope = ValidationScope.of_working_tree(args.base, args.paths or None)
        if args.under is not None:
            scope = scope.under(args.under)
        if args.exclude is not None:
            scope = scope.under(args.exclude, inside=False)
        bench = BenchValidator((), timed=not args.no_timing, num_trials=args.num_trials)
        target = DeviceTarget.from_names(args.target, args.hardware)
        stats = precompile(
            scope,
            bench,
            target,
            args.out,
            workers=args.workers,
            timeout_secs=args.timeout_secs,
            budget_secs=args.budget_secs,
        )
    except ValueError as error:
        parser.error(str(error))
    counts = ", ".join(f"{n} {s}" for s, n in stats["schemas"].items() if n and s != "planned")
    calls = stats["calls"]
    modules = stats["aiter_modules"]
    built = sum(module["status"] == "compiled" for module in modules)
    triton = stats["triton"]
    compiled = sum(result["status"] == "compiled" for result in triton)
    hip = stats["hip"]
    hip_compiled = sum(result["status"] == "compiled" for result in hip)
    print(
        f"precompile: {stats['schemas']['planned']} schemas ({counts or 'none'}), "
        f"{calls['ok']}/{calls['total']} calls returned, {built}/{len(modules)} AITER modules built, "
        f"{compiled}/{len(triton)} Triton candidates compiled, {hip_compiled}/{len(hip)} HIP candidates compiled; "
        f"wall time {stats['elapsed_secs']} s, {stats['workers']} replay workers"
    )
    for result in stats["results"]:
        if result["status"] != "compiled":
            print(f"  {result['status']}: {result['schema']}: {result.get('reason', '')[:300]}")
    for module in modules:
        if module["status"] != "compiled":
            print(f"  {module['status']}: {module['module']}: {module.get('reason', '')[:300]}")
    for result in triton:
        if result["status"] != "compiled":
            print(f"  Triton {result['status']}: {result['schema']}: {result.get('reason', '')[:300]}")
    for result in hip:
        if result["status"] != "compiled":
            print(
                f"  HIP {result['status']}: {', '.join(result['schemas'])}: {result.get('reason', '')[:300]}"
            )
    if any(r["status"] in ("failed", "timed_out", "not_started") for r in stats["results"]):
        print(f"precompile: some schemas were not compiled; {args.out} says why")
    return 0


def precompile(
    scope: ValidationScope,
    bench: BenchValidator,
    target: DeviceTarget,
    out: Path,
    *,
    workers: int | None = None,
    timeout_secs: float = 1800.0,
    budget_secs: float = 2700.0,
) -> dict[str, Any]:
    started = time.monotonic()
    gpu = GPUS.get((target.arch, target.hardware))
    if gpu is None:
        supported = ", ".join(f"{arch}/{hardware}" for arch, hardware in GPUS)
        raise ValueError(f"no CPU dry run of {target}: only of {supported}")
    if os.environ.get("GPU_ARCHS") != gpu.arch:
        raise ValueError(
            f"GPU_ARCHS is {os.environ.get('GPU_ARCHS')}, not {gpu.arch}: the GPU bench's caches are keyed by it"
        )
    plans = bench.plan(scope, target) if scope.schema_paths else []
    profile = bench.profile
    cpus, memory = available_resources(Path("/sys/fs/cgroup"), Path("/proc/meminfo"))
    workers = workers or worker_count(cpus, memory)
    threads = max(1, cpus // workers)
    modules = aiter_modules(plans)
    with tempfile.TemporaryDirectory(prefix="precompile-") as scratch, ThreadPoolExecutor(3) as background:
        module_units = aiter_module_units(
            modules, Path(scratch), *left_for_aiter_modules(cpus, memory, workers)
        )
        deadline = started + budget_secs
        building = background.submit(
            run_units, module_units, AITER_MODULE_BUILDS, dict(os.environ), timeout_secs, deadline
        )
        units, results = schema_units(plans, profile, gpu, Path(scratch), threads)
        schemas = {plan.path: plan.schema for plan in plans}
        replayed = {unit.name: schemas[unit.name] for unit in units if unit.result is not None}
        compiling = background.submit(
            compile_triton_candidates, scope.root, replayed, target, workers=workers, deadline=deadline
        )
        hip = hip_units(replayed, gpu, Path(scratch))
        hip_building = background.submit(run_units, hip, 1, dict(os.environ), timeout_secs, deadline)
        runner = None
        if units:
            env, unsupported = replay_environment(threads, gpu)
            if unsupported is None:
                with_runner = [*units, runner_unit(Path(scratch))]
                done = run_units(with_runner, workers, env, timeout_secs, deadline)
                *done, runner = done
                results += schema_results(units, done)
            else:
                names = dict.fromkeys(schema for u in units for schema in u.schemas)
                results += [
                    {"schema": name, "status": "unsupported", "reason": unsupported} for name in names
                ]
        built = [
            {"module": r["schema"]} | {k: v for k, v in r.items() if k != "schema"} for r in building.result()
        ]
        triton = compiling.result()
        hip_built = [
            {"package": r["schema"], "schemas": list(unit.schemas)}
            | {k: v for k, v in r.items() if k != "schema"}
            for unit, r in zip(hip, hip_building.result(), strict=True)
        ]
    stats = {
        "schema_paths": sorted(map(scope.relative_path, scope.bench_paths)),
        "base": scope.base_sha,
        "timed": bench.timed,
        "num_trials": profile.num_trials,
        "target": {"arch": gpu.arch, "hardware": gpu.hardware, "cu_num": gpu.cu_num},
        "workers": workers,
        "cpus": cpus,
        "memory_gib": round(memory / 2**30, 1),
        "elapsed_secs": round(time.monotonic() - started, 1),
        "schemas": {"planned": len(results)} | {s: sum(r["status"] == s for r in results) for s in STATUSES},
        "calls": {k: sum(r.get("calls", {}).get(k, 0) for r in results) for k in ("total", "ok", "failed")},
        "runner": runner,
        "aiter_modules": built,
        "triton": sorted(triton, key=lambda r: r["schema"]),
        "hip": sorted(hip_built, key=lambda r: r["package"]),
        "results": sorted(results, key=lambda r: r["schema"]),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f".{out.name}.partial")
    partial.write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    partial.replace(out)
    return stats


def schema_units(
    plans: list[Any], profile: Any, gpu: Gpu, scratch: Path, threads: int
) -> tuple[list[Unit], list[dict[str, Any]]]:
    from aklr.core.validation.validators.bench import OpBench

    units, results = [], []
    aot: dict[tuple[str, ...], list[str]] = {}
    for index, plan in enumerate(plans):
        if plan.schema is None or plan.findings:
            reason = "; ".join(f.detail for f in plan.findings) or "no schema"
            results.append({"schema": plan.path, "status": "skipped", "reason": f"bench's plan: {reason}"})
        elif plan.skipped is not None:
            results.append(
                {"schema": plan.path, "status": "skipped", "reason": f"kernel.requires: {plan.skipped}"}
            )
        elif not plan.workloads:
            results.append({"schema": plan.path, "status": "skipped", "reason": "no workload to bench"})
        else:
            ranks = OpBench.for_op(plan.schema.op_type).ranks(plan.schema)
            if ranks > 1:
                commands, reason = baseline_aot(plan, ranks)
                if reason is not None:
                    results.append({"schema": plan.path, "status": "unsupported", "reason": reason})
                for command in commands:
                    aot.setdefault(command, []).append(plan.path)
                continue
            plan_file = scratch / f"{index}.plan"
            plan_file.write_bytes(pickle.dumps(((gpu.arch, gpu.hardware), pickle.dumps((plan, profile)))))
            trials = sum(len(w.trace_calls) or profile.num_trials for w in plan.workloads)
            result = scratch / f"{index}.json"
            argv = [sys.executable, "-m", MODULE, "--replay", str(plan_file), str(result)]
            units.append(
                Unit(plan.path, argv, result, scratch / f"{index}.log", cost=trials, schemas=(plan.path,))
            )
    for index, (command, schemas) in enumerate(aot.items()):
        units.append(
            Unit(
                shlex.join(command[1:]),
                list(command),
                None,
                scratch / f"aot{index}.log",
                cost=float("inf"),
                schemas=tuple(schemas),
                env={"AITER_MAX_JOBS": str(threads)},
            )
        )
    return units, results


def aiter_modules(plans: list[Any]) -> list[str]:
    from aklr.core.validation.validators.bench._plan._opponent import BaselineOpponent

    rank: dict[str, int] = {}
    for plan in plans:
        if plan.schema is None or plan.findings or plan.skipped is not None:
            continue
        if not any(isinstance(workload.opponent, BaselineOpponent) for workload in plan.workloads):
            continue
        for index, module in enumerate(getattr(plan.schema.baseline, "aiter_modules", ())):
            rank[module] = min(index, rank.get(module, index))
    return sorted(rank, key=rank.__getitem__)


def left_for_aiter_modules(cpus: int, memory: int, workers: int) -> tuple[int, int]:
    return max(1, cpus - workers), max(0, memory - workers * MEMORY_PER_WORKER)


def aiter_module_units(modules: list[str], scratch: Path, cpus: int, memory: int) -> list[Unit]:
    builds = max(1, min(len(modules), AITER_MODULE_BUILDS))
    jobs = max(1, min(cpus, memory // MEMORY_PER_COMPILE_JOB) // builds)
    return [
        Unit(
            name,
            [sys.executable, "-m", MODULE, "--build-aiter-module", name],
            None,
            scratch / f"{name}.log",
            cost=len(modules) - index,
            env={"AITER_MAX_JOBS": str(jobs)},
        )
        for index, name in enumerate(modules)
    ]


def build_aiter_module(name: str) -> int:
    from aiter.jit import core

    if Path(core.get_user_jit_dir(), f"{name}.so").is_file():
        return 0
    args = core.get_args_of_build(name)
    if not args["srcs"]:
        sys.exit(f"aiter's optCompilerConfig.json has no module {name}")
    core.build_module(
        md_name=name,
        srcs=args["srcs"],
        flags_extra_cc=args["flags_extra_cc"],
        flags_extra_hip=args["flags_extra_hip"],
        flags_extra_hip_per_source=args.get("flags_extra_hip_per_source", {}),
        blob_gen_cmd=args["blob_gen_cmd"],
        extra_include=args["extra_include"],
        extra_ldflags=args["extra_ldflags"],
        verbose=args["verbose"],
        is_python_module=args["is_python_module"],
        is_standalone=args["is_standalone"],
        torch_exclude=args["torch_exclude"],
        third_party=args.get("third_party", []),
        hipify=args.get("hipify", False),
    )
    return 0


def hip_units(schemas: dict[str, Any], gpu: Gpu, scratch: Path) -> list[Unit]:
    from aklr.core.validation._prepare.hip import CpuHipBuilder

    builder = CpuHipBuilder()
    packages: dict[str, list[str]] = {}
    for path, schema in sorted(schemas.items()):
        if builder.can_build(schema):
            packages.setdefault(builder.package(schema), []).append(path)
    units = []
    for package, paths in packages.items():
        schema_file = scratch / f"{package}.schema"
        schema_file.write_bytes(pickle.dumps(schemas[paths[0]]))
        argv = [sys.executable, "-m", MODULE, "--build-hip", str(schema_file), gpu.arch]
        units.append(Unit(package, argv, None, scratch / f"{package}.log", cost=1, schemas=tuple(paths)))
    return units


def build_hip(schema_file: Path, arch: str) -> int:
    from aklr.core.validation._prepare.hip import CpuHipBuilder

    CpuHipBuilder().build_library(pickle.loads(schema_file.read_bytes()), arch)
    return 0


def baseline_aot(plan: Any, ranks: int) -> tuple[list[tuple[str, ...]], str | None]:
    from aklr.core.validation.validators.bench._plan._opponent import BaselineOpponent

    schema = plan.schema
    if schema.contract_id != AOT_CONTRACT_ID or ranks != AOT_RANKS:
        return [], (
            f"bench runs it on {ranks} ranks; on a CPU only the Baseline of {AOT_CONTRACT_ID} on "
            f"{AOT_RANKS} ranks is compiled, by aiter's MegaMoE AOT"
        )
    commands: dict[tuple[str, ...], None] = {}
    for workload in plan.workloads:
        if not isinstance(workload.opponent, BaselineOpponent):
            continue
        axes = schema.point(workload.key.axes).axes
        scalars = next(w for w in schema.workloads if w.axes == workload.key.axes).scalars
        command = (sys.executable, "-m", "aiter.aot.flydsl.mega_moe", "--world-size", str(ranks))
        command += ("--experts-per-rank", str(axes["n_experts"]), "--topk", str(axes["topk"]))
        command += ("--model-dim", str(axes["model_dim"]), "--inter-dim", str(axes["inter_dim"]))
        command += ("--swiglu-limit", str(float(scalars["swiglu_limit"])), *AOT_FIXED)
        commands[command] = None
    if not commands:
        return [], (
            f"bench runs it on {ranks} ranks and against no Baseline (untimed, or incumbents only); "
            "on a CPU only the Baseline is compiled"
        )
    return list(commands), None


def schema_results(units: list[Unit], done: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ran: dict[str, list[tuple[Unit, dict[str, Any]]]] = {}
    for unit, result in zip(units, done, strict=True):
        for schema in unit.schemas:
            ran.setdefault(schema, []).append((unit, result))
    results = []
    for schema, outcomes in ran.items():
        if outcomes[0][0].result is not None:
            results.append(outcomes[0][1])
            continue
        aot = [{"command": unit.name} | {k: v for k, v in r.items() if k != "schema"} for unit, r in outcomes]
        failed = [r for r in aot if r["status"] != "compiled"]
        if failed:
            status = next(s for s in AOT_FAILURES if any(r["status"] == s for r in failed))
            reason = "; ".join(
                f"aiter's MegaMoE AOT ({r['command']}) {r['status']}: {r.get('reason', '')}" for r in failed
            )
        else:
            status = "partial"
            commands = "; ".join(r["command"] for r in aot)
            reason = (
                f"aiter's MegaMoE AOT ({commands}) compiled the Baseline's kernels; the Candidate is not "
                "compiled on a CPU: it compiles at its first call on the GPU"
            )
        calls = {"total": 0, "ok": 0, "failed": 0}
        results.append({"schema": schema, "status": status, "reason": reason, "calls": calls, "aot": aot})
    return results


def runner_unit(scratch: Path) -> Unit:
    result = scratch / "runner.json"
    argv = [sys.executable, "-m", MODULE, "--replay-runner", str(result)]
    return Unit("bench runner", argv, result, scratch / "runner.log", cost=float("inf"))


def replay_environment(threads: int, gpu: Gpu) -> tuple[dict[str, str], str | None]:
    try:
        from aiter.aot.flydsl.common import replay_env

        importlib.import_module("aiter.aot.flydsl.dry_run")
    except ImportError as error:
        return {}, f"this image's aiter has no FlyDSL AOT dry run ({error})"
    env = replay_env(gpu.arch) | {"OMP_NUM_THREADS": str(threads), "CU_NUM": str(gpu.cu_num)}
    return env, None


def available_resources(cgroup: Path, meminfo: Path) -> tuple[int, int]:
    cpus = len(os.sched_getaffinity(0))
    quota = read_numbers(cgroup / "cpu.max") or read_numbers(
        cgroup / "cpu/cpu.cfs_quota_us", cgroup / "cpu/cpu.cfs_period_us"
    )
    if len(quota) == 2 and quota[0] > 0 and quota[1] > 0:
        cpus = min(cpus, max(1, quota[0] // quota[1]))
    fields = dict(line.split(":", 1) for line in meminfo.read_text().splitlines() if ":" in line)
    memory = int(fields["MemAvailable"].split()[0]) * 1024
    limit = read_numbers(cgroup / "memory.max") or read_numbers(cgroup / "memory/memory.limit_in_bytes")
    if len(limit) == 1 and limit[0] > 0:
        memory = min(memory, limit[0])
    return cpus, memory


def read_numbers(*files: Path) -> list[int]:
    try:
        return [int(word) for file in files for word in file.read_text().split()]
    except (OSError, ValueError):
        return []


def worker_count(cpus: int, memory: int) -> int:
    return max(1, min(cpus // CPUS_PER_WORKER, memory // MEMORY_PER_WORKER))


def run_units(
    units: list[Unit], workers: int, env: dict[str, str], timeout_secs: float, deadline: float
) -> list[dict[str, Any]]:
    order = sorted(range(len(units)), key=lambda i: units[i].cost, reverse=True)
    with ThreadPoolExecutor(workers) as pool:
        done = pool.map(lambda i: run_unit(units[i], env, timeout_secs, deadline), order)
        by_index = dict(zip(order, done, strict=True))
    return [by_index[i] for i in range(len(units))]


def run_unit(unit: Unit, env: dict[str, str], timeout_secs: float, deadline: float) -> dict[str, Any]:
    started = time.monotonic()
    if started >= deadline:
        return {"schema": unit.name, "status": "not_started", "reason": "the time budget ran out first"}
    try:
        with unit.log.open("wb") as log:
            process = subprocess.Popen(
                unit.argv, env=env | unit.env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                code = process.wait(timeout=min(timeout_secs, deadline - started))
            except subprocess.TimeoutExpired:
                code = None
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    except OSError as error:
        return {
            "schema": unit.name,
            "status": "failed",
            "reason": f"the worker did not start: {message(error)}",
        }
    elapsed = round(time.monotonic() - started, 1)
    result, unreadable = {}, None
    if unit.result is not None and unit.result.is_file():
        try:
            result = json.loads(unit.result.read_text(encoding="utf-8"))
        except ValueError as error:
            unreadable = f"unreadable result {unit.result.name}: {message(error)}"
    if code is None:
        result |= {"status": "timed_out", "reason": f"stopped after {elapsed} s"}
    elif unreadable is not None:
        result = {"status": "failed", "reason": unreadable}
    elif unit.result is None and code == 0:
        result = {"status": "compiled"}
    elif code != 0 or "status" not in result:
        tail = unit.log.read_text(errors="replace")[-2000:]
        result |= {"status": "failed", "reason": f"the worker ended with exit {code}: {tail}"}
    return {"schema": unit.name, **result, "elapsed_secs": elapsed}


def message(error: BaseException) -> str:
    return f"{type(error).__name__}: {' '.join(str(error).split())[:300]}"


class Replay:
    def __init__(self, schema: str, result: Path) -> None:
        self.result = result
        self.record: dict[str, Any] = {
            "schema": schema,
            "steps": {},
            "calls": {"total": 0, "ok": 0, "failed": 0},
            "draw_secs": 0.0,
            "failures": [],
        }

    def step(self, name: str, action: Callable[[], Any]) -> Any:
        started = time.monotonic()
        try:
            value = action()
        except Exception as error:
            self.record["steps"][name] = {
                "result": message(error),
                "secs": round(time.monotonic() - started, 1),
            }
            return error
        self.record["steps"][name] = {"result": "ok", "secs": round(time.monotonic() - started, 1)}
        return value

    def call(self, workload: str, trial: int, side: str, action: Callable[..., Any], *args: Any) -> None:
        try:
            action(*args)
        except Exception as error:
            self.failed(workload, trial, side, error)
        else:
            self.record["calls"]["total"] += 1
            self.record["calls"]["ok"] += 1

    def failed(self, workload: str, trial: int, side: str, error: Exception) -> None:
        detail = (getattr(error, "detail", None) or message(error))[:300]
        self.record["calls"]["total"] += 1
        self.record["calls"]["failed"] += 1
        failure = {"workload": workload, "trial": trial, "side": side, "error": detail}
        if all(f["error"] != detail for f in self.record["failures"]):
            failure["traceback"] = "".join(traceback.format_exception(error))[-1500:]
        self.record["failures"].append(failure)

    def write(self, status: str | None = None, reason: str | None = None) -> None:
        if status is not None:
            self.record |= {"status": status} | ({"reason": reason} if reason else {})
        partial = self.result.with_suffix(".partial")
        record = self.record | {"draw_secs": round(self.record["draw_secs"], 1)}
        partial.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
        partial.replace(self.result)


def replay_schema(plan_file: Path, result_file: Path) -> int:
    import torch
    from aiter.aot.flydsl.common import check_replay_process
    from aiter.aot.flydsl.dry_run import dry_run

    gpu_key, planned = pickle.loads(plan_file.read_bytes())
    gpu = GPUS[gpu_key]
    check_replay_process(gpu.arch)
    from aklr.core.validation.validators.bench import OpBench
    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel

    plan, profile = pickle.loads(planned)
    schema = plan.schema
    replay = Replay(plan.path, result_file)
    bench_type = OpBench.for_op(schema.op_type)
    device = torch.device("cuda", 0)
    torch.set_grad_enabled(False)
    on_gpu = functools.partial(dry_run, gpu.arch, gpu.cu_num, gpu.device_name, python_ops=True)
    with on_gpu():
        torch.empty(0, device=device)
        replay.step("setup", lambda: bench_type.setup(schema))
        candidate = replay.step("build", lambda: BuiltKernel.build(schema, device))
    if isinstance(candidate, Exception):
        replay.write("failed", f"the Candidate did not build: {message(candidate)}")
        return 0
    bench = bench_type(plan.path, candidate, profile, device)
    sides = {"candidate": functools.partial(candidate_call, candidate)}
    if plan.is_timed:
        sides["opponent"] = functools.partial(opponent_call, bench)
    for side, side_call in sides.items():
        for workload in plan.workloads:
            key = str(workload.key)
            sampler = bench.sampler(workload)
            replayed: list[dict[str, int]] = []
            for trial in range(sampler.num_trials(profile.num_trials)):
                sizes = sampler.sizes_of(trial)
                if sizes in replayed:
                    continue
                replayed.append(sizes)
                drawn_at = time.monotonic()
                try:
                    drawn = metadata_draw(sampler, trial)
                except Exception as error:
                    replay.failed(key, trial, "draw", error)
                    continue
                finally:
                    replay.record["draw_secs"] += time.monotonic() - drawn_at
                strides = device_strides(drawn)
                with on_gpu():
                    inputs = {
                        name: torch.empty_strided(
                            value.shape, strides[name], dtype=value.dtype, device=device
                        )
                        if name in strides
                        else value
                        for name, value in drawn.items()
                    }
                    replay.call(key, trial, side, side_call, workload, inputs, sizes)
            replay.write()
    failed_steps = any(step["result"] != "ok" for step in replay.record["steps"].values())
    replay.write("partial" if failed_steps or replay.record["calls"]["failed"] else "compiled")
    return 0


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


def tvm_ffi_rocm_addon() -> str:
    import torch

    major, minor = torch.__version__.split(".")[:2]
    name = f"libtorch_c_dlpack_addon_torch{major}{minor}-rocm.so"
    cache = Path(os.environ.get("TVM_FFI_CACHE_DIR", "~/.cache/tvm-ffi")).expanduser()
    if not (cache / name).exists():
        script = "tvm_ffi.utils._build_optional_torch_c_dlpack"
        build = ["--output-dir", str(cache), "--libname", name, "--build-with-rocm"]
        environment = os.environ | {"TVM_FFI_DISABLE_TORCH_C_DLPACK": "1"}
        subprocess.run([sys.executable, "-m", script, *build], env=environment, check=True)
    return name


def replay_runner(result_file: Path) -> int:
    import torch  # noqa: F401 -- first, as in bench

    replay = Replay("bench runner", result_file)
    replay.step("kernel_tracer", lambda: importlib.import_module("aklr.core.utils.testing"))
    replay.step("hip_utils", lambda: importlib.import_module("triton.backends.amd.driver").HIPUtils())
    if importlib.util.find_spec("tvm_ffi") is not None:
        replay.step("tvm_ffi_rocm_addon", tvm_ffi_rocm_addon)
    failed = any(step["result"] != "ok" for step in replay.record["steps"].values())
    replay.write("partial" if failed else "compiled")
    return 0


if __name__ == "__main__":
    sys.exit(main())
