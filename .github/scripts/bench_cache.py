# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from aklr.core.aot import artifacts
from aklr.core.aot.artifacts import ArtifactError
from aklr.core.platform import env
from aklr.core.platform.device import DeviceTarget

DESCRIPTION = """What a bench compiles, compiled ahead on a CPU, packed, and restored where the bench runs.

    python .github/scripts/bench_cache.py prepare --cache-dir DIR --artifact-dir DIR [options]
    python .github/scripts/bench_cache.py static --cache-dir DIR --artifact-dir DIR [options]
    python .github/scripts/bench_cache.py restore --cache-dir DIR --artifact-dir DIR [--static-triton-dir DIR] [options]

prepare runs ``python -m aklr.core.validation._prepare.precompile`` on each target (``--stack aiter``:
aklr/plugins/aiter, timed; ``--stack sglang|vllm``: aklr/plugins/<stack>, timed, and aklr/plugins/aiter
untimed), then saves the files a later bench reuses with aklr.core.aot.artifacts into bench-cache.tar and
manifest.json, bound to this job: commit, image, base, stack, targets and trials. restore loads them back, all
of them or none, after checking the manifest against its own job. Both need the compilers' cache variables to
name the directories of --cache-dir (CACHES, and OPTIONAL_CACHES when set), set before the process starts, and
are run from the checkout; neither imports a compiler or AITER, whose import builds modules into the directory
restore fills.

static, in a static-validation shard whose validation passed, saves the complete Triton groups (and the files
they name) its validation compiled into --cache-dir/triton, bound to the same job and to the shard: SHARD
(INDEX/COUNT), GITHUB_RUN_ID and GITHUB_RUN_ATTEMPT. restore --static-triton-dir loads, with the precompile,
the shards of that directory, each in a directory named static-triton-<stack>-<attempt>-<index>of<count> by
this run and attempt; a missing or empty directory holds none (a partial rerun): bench compiles their kernels.

AITER_JIT_DIR, when set, must be --cache-dir/aiter-jit; unset, AITER keeps the jit directory of its installed
package, which may ship prebuilt modules: only the files the precompile added or changed there are packed.
AITER_ROOT_DIR, when set, must be --cache-dir/aiter-root, in prepare and restore alike; unset, AITER's cpp_itfs
libraries build under ~/.aiter and are not packed. Not packed: xdg/ (pip's cache), flydsl-autotune/ (FlyDSL
autotune results timed on the CPU).

Exit status: 0 done, 1 refused (the reason on stderr), 2 usage.
"""

PRECOMPILE = "aklr.core.validation._prepare.precompile"
CACHES = {
    "TRITON_CACHE_DIR": "triton",
    "FLYDSL_RUNTIME_CACHE_DIR": "flydsl-runtime",
    "FLYDSL_AUTOTUNE_CACHE_DIR": "flydsl-autotune",
    "AKLR_KERNEL_CACHE_DIR": "aklr-kernels",
    "TILELANG_CACHE_DIR": "tilelang",
    "TVM_FFI_CACHE_DIR": "tvm-ffi",
    "XDG_CACHE_HOME": "xdg",
}
OPTIONAL_CACHES = {"AITER_ROOT_DIR": "aiter-root"}
AITER_JIT = "aiter-jit"
# What the image binds besides the compilers: the engines the bench runs in.
PACKAGES = (*artifacts.PACKAGES, "sglang", "vllm")
STACKS = ("aiter", "sglang", "vllm")


@dataclass(frozen=True)
class PrecompileTarget:
    selection: tuple[str, ...]
    timed: bool = True


@dataclass(frozen=True)
class Job:
    targets: tuple[PrecompileTarget, ...]
    device: DeviceTarget
    base: str | None
    num_trials: int | None
    label: str
    image: str


def stack_targets(stack: str) -> tuple[PrecompileTarget, ...]:
    if stack == "aiter":
        return (PrecompileTarget(("--under", "aklr/plugins/aiter")),)
    return (
        PrecompileTarget(("--under", f"aklr/plugins/{stack}")),
        PrecompileTarget(("--under", "aklr/plugins/aiter"), timed=False),
    )


def check_cache_env(cache_dir: Path) -> None:
    for variable, directory in CACHES.items():
        expected = cache_dir / directory
        if variable == "AKLR_KERNEL_CACHE_DIR":
            given = env.AKLR_KERNEL_CACHE_DIR
        else:
            given = os.environ.get(variable)
        if given is None or Path(os.path.abspath(given)) != expected:
            raise ArtifactError(f"{variable} is {given!r}, not {expected}")
    for variable, directory in ({"AITER_JIT_DIR": AITER_JIT} | OPTIONAL_CACHES).items():
        given = os.environ.get(variable)
        if given is not None and Path(os.path.abspath(given)) != cache_dir / directory:
            raise ArtifactError(f"{variable} is {given!r}, not {cache_dir / directory}")


def aiter_jit_dir(cache_dir: Path) -> Path:
    if "AITER_JIT_DIR" in os.environ:
        return cache_dir / AITER_JIT
    spec = importlib.util.find_spec("aiter")
    if spec is None or not spec.submodule_search_locations:
        raise ArtifactError("aiter is not installed and AITER_JIT_DIR is not set")
    jit = Path(spec.submodule_search_locations[0], "jit").resolve()
    if not os.access(jit, os.W_OK):
        raise ArtifactError(f"AITER's jit directory {jit} is not writable: AITER would build elsewhere")
    return jit


def cache_dirs(cache_dir: Path) -> dict[str, Path]:
    """The directories of the caches artifacts saves and loads, as this job's environment names them."""
    check_cache_env(cache_dir)
    dirs = {category: cache_dir / category for category in artifacts.CACHES}
    dirs[AITER_JIT] = aiter_jit_dir(cache_dir)
    if "AITER_ROOT_DIR" not in os.environ:
        del dirs["aiter-root"]
    return dirs


def commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ArtifactError(f"no commit to bind: {error}") from error


def binding(job: Job) -> dict:
    return {
        "label": job.label,
        "image": job.image,
        "commit": commit(),
        "base": job.base or "",
        "num_trials": job.num_trials,
        "targets": [{"selection": list(target.selection), "timed": target.timed} for target in job.targets],
        "optional_caches": sorted(
            variable for variable in ("AITER_JIT_DIR", *OPTIONAL_CACHES) if variable in os.environ
        ),
    }


def run_identity() -> dict:
    """The workflow run a static shard belongs to."""
    run = {}
    for key, variable in (("run_id", "GITHUB_RUN_ID"), ("run_attempt", "GITHUB_RUN_ATTEMPT")):
        run[key] = os.environ.get(variable, "")
        if not re.fullmatch(r"[1-9][0-9]*", run[key]):
            raise ArtifactError(f"{variable} is {run[key]!r}, not a workflow run's")
    return run


def parse_shard(text: str, where: str) -> tuple[int, int]:
    match = re.fullmatch(r"(0|[1-9][0-9]*)/([1-9][0-9]*)", text)
    if not match or int(match[1]) >= int(match[2]):
        raise ArtifactError(f"{where} is {text!r}, not INDEX/COUNT with INDEX from 0 below COUNT")
    return int(match[1]), int(match[2])


def static_binding(job_binding: dict, run: dict, index: int, count: int) -> dict:
    return job_binding | {"kind": "static-triton"} | run | {"shard": f"{index}/{count}"}


def static_shards(directory: Path | None, job: Job, job_binding: dict) -> dict[Path, dict]:
    """The static shards' artifact directories under ``directory``, each with the binding it must have."""
    if directory is None or not os.path.lexists(directory):
        return {}
    if directory.is_symlink() or not directory.is_dir():
        raise ArtifactError(f"{directory} is not a directory of static shards")
    entries = sorted(directory.iterdir())
    if not entries:
        return {}
    run = run_identity()
    prefix = f"static-triton-{job.label}-{run['run_attempt']}-"
    shards, counts = {}, set()
    for entry in entries:
        name = entry.name.removeprefix(prefix)
        if name == entry.name or entry.is_symlink() or not entry.is_dir():
            raise ArtifactError(f"{entry} is not a directory named {prefix}<index>of<count>")
        index, count = parse_shard(name.replace("of", "/", 1), str(entry))
        counts.add(count)
        shards[entry] = static_binding(job_binding, run, index, count)
    if len(counts) > 1:
        raise ArtifactError(f"the static shards of {directory} count {sorted(counts)} shards")
    return shards


def run_precompile(job: Job, work: Path) -> list[dict]:
    results = []
    for index, target in enumerate(job.targets):
        out = work / f"precompile-{index}.json"
        command = [
            sys.executable,
            "-m",
            PRECOMPILE,
            *target.selection,
            *(["--base", job.base] if job.base else []),
            *([] if target.timed else ["--no-timing"]),
            *(["--num-trials", str(job.num_trials)] if job.num_trials is not None else []),
            "--target",
            job.device.arch,
            "--hardware",
            job.device.hardware,
            "--out",
            str(out),
        ]
        print("+", " ".join(command), flush=True)
        code = subprocess.run(command, check=False).returncode
        if code != 0:
            raise ArtifactError(f"the precompile of {' '.join(target.selection)} failed (exit {code})")
        try:
            stats = json.loads(out.read_text())
        except (OSError, ValueError) as error:
            raise ArtifactError(
                f"the precompile of {' '.join(target.selection)} wrote no readable stats: {error}"
            ) from error
        results.append({"selection": list(target.selection), "timed": target.timed, "stats": stats})
    return results


def prepare(cache_dir: Path, artifact_dir: Path, job: Job) -> str:
    cache_dir, artifact_dir = cache_dir.absolute(), artifact_dir.absolute()
    dirs = cache_dirs(cache_dir)
    if artifact_dir.exists() and any(artifact_dir.iterdir()):
        raise ArtifactError(f"{artifact_dir} is not empty")
    job_binding = binding(job)
    shipped = dirs[AITER_JIT] != cache_dir / AITER_JIT
    since = {AITER_JIT: artifacts.snapshot(dirs[AITER_JIT])} if shipped else {}
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as work:
        stats = run_precompile(job, Path(work))
    compile_secs = time.monotonic() - started
    saved = artifacts.save(
        artifact_dir,
        dirs,
        job.device,
        binding=job_binding,
        packages=PACKAGES,
        since=since,
        extra={
            "cache_dir": str(cache_dir),
            "checkout": os.getcwd(),
            "aiter_jit_dir": str(dirs[AITER_JIT]),
            "compile_secs": round(compile_secs, 1),
            "precompile": stats,
        },
    )

    schemas, ok, total, modules, hip = {}, 0, 0, [], []
    for entry in stats:
        for status, count in (entry["stats"].get("schemas") or {}).items():
            schemas[status] = schemas.get(status, 0) + count
        calls = entry["stats"].get("calls") or {}
        ok, total = ok + calls.get("ok", 0), total + calls.get("total", 0)
        modules += entry["stats"].get("aiter_modules") or []
        hip += entry["stats"].get("hip") or []
    unbuilt = [module["module"] for module in modules if module["status"] != "compiled"]
    unbuilt_text = f" (not built: {', '.join(unbuilt)})" if unbuilt else ""
    statuses = ", ".join(
        f"{status} {count}" for status, count in sorted(schemas.items()) if count and status != "planned"
    )
    left_out = saved.triton_entries_left_out
    hip_compiled = sum(result["status"] == "compiled" for result in hip)
    return (
        f"CPU precompile{f' ({job.label})' if job.label else ''}: {schemas.get('planned', 0)} schemas planned "
        f"({statuses or 'none'}), {ok}/{total} calls returned, "
        f"{len(modules) - len(unbuilt)}/{len(modules)} AITER modules built"
        f"{unbuilt_text}, {hip_compiled}/{len(hip)} HIP candidates compiled; "
        f"precompile wall time {compile_secs:.0f} s; "
        f"{saved.files} files, {saved.bytes / 2**20:.1f} MiB packed"
        f"{f', {left_out} incomplete Triton entries left out' if left_out else ''}"
    )


def static(cache_dir: Path, artifact_dir: Path, job: Job) -> str:
    cache_dir, artifact_dir = cache_dir.absolute(), artifact_dir.absolute()
    check_cache_env(cache_dir)
    index, count = parse_shard(os.environ.get("SHARD", ""), "SHARD")
    saved = artifacts.save(
        artifact_dir,
        {"triton": cache_dir / "triton"},
        job.device,
        binding=static_binding(binding(job), run_identity(), index, count),
        packages=PACKAGES,
        triton_groups_only=True,
    )
    left_out = saved.triton_entries_left_out
    return (
        f"Static Triton groups{f' of {job.label}' if job.label else ''} shard {index}/{count}: "
        f"{saved.files} files, {saved.bytes / 2**20:.1f} MiB packed"
        f"{f', {left_out} incomplete groups left out' if left_out else ''}"
    )


def restore(cache_dir: Path, artifact_dir: Path, job: Job, static_triton_dir: Path | None = None) -> str:
    cache_dir, artifact_dir = cache_dir.absolute(), artifact_dir.absolute()
    dirs = cache_dirs(cache_dir)
    started = time.monotonic()
    job_binding = binding(job)
    shards = static_shards(static_triton_dir and static_triton_dir.absolute(), job, job_binding)
    loaded = artifacts.load(
        artifact_dir,
        dirs,
        job.device,
        binding=job_binding,
        packages=PACKAGES,
        occupied={AITER_JIT} if "AITER_JIT_DIR" not in os.environ else (),
        triton_groups=shards,
    )
    label = loaded.manifest["binding"].get("label")
    prepared_in = loaded.manifest.get("checkout")
    elsewhere = f"; prepared in the checkout {prepared_in}" if prepared_in != os.getcwd() else ""
    return (
        f"Restored the CPU precompile{f' of {label}' if label else ''}: {loaded.placed} files "
        f"({loaded.present} already present), {loaded.bytes / 2**20:.1f} MiB, {loaded.triton_groups} Triton groups "
        f"relocated, with {len(shards)} static shards, in {time.monotonic() - started:.0f} s{elsewhere}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python .github/scripts/bench_cache.py",
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=("prepare", "static", "restore"))
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument(
        "--static-triton-dir", type=Path, help="restore's: the static shards to load with the precompile"
    )
    parser.add_argument("--summary", type=Path, help="a file to append the one-line result to")
    parser.add_argument(
        "--stack",
        choices=STACKS,
        default=os.environ.get("STACK") or None,
        help="the image whose bench is compiled for (default: $STACK)",
    )
    parser.add_argument(
        "--image", default=os.environ.get("IMAGE", ""), help="bound by name (default: $IMAGE)"
    )
    parser.add_argument(
        "--base", default=os.environ.get("BASE") or None, help="as validate --base (default: $BASE)"
    )
    parser.add_argument(
        "--arch", default=os.environ.get("GPU_ARCHS") or "gfx950", help="default: $GPU_ARCHS, else gfx950"
    )
    parser.add_argument("--hardware", default="MI355X")
    parser.add_argument("--num-trials", type=int, help="as validate --num-trials (default: validate's)")
    args = parser.parse_args(argv)
    if args.stack is None:
        parser.error("--stack is required when STACK is not set")
    if args.static_triton_dir is not None and args.command != "restore":
        parser.error("--static-triton-dir is restore's")
    job = Job(
        targets=stack_targets(args.stack),
        device=DeviceTarget.from_names(args.arch, args.hardware),
        base=args.base,
        num_trials=args.num_trials,
        label=args.stack,
        image=args.image,
    )
    try:
        if not job.device.is_complete:
            raise ArtifactError(
                f"--arch {args.arch!r} and --hardware {args.hardware!r} name no single GPU target"
            )
        if args.command == "restore":
            line = restore(args.cache_dir, args.artifact_dir, job, args.static_triton_dir)
        else:
            command = prepare if args.command == "prepare" else static
            line = command(args.cache_dir, args.artifact_dir, job)
    except ArtifactError as error:
        print(f"bench_cache {args.command}: {error}", file=sys.stderr, flush=True)
        return 1
    print(line)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as summary:
            summary.write(f"\n{line}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
