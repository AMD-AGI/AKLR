# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Run one validation job inside its stack image.

CPU jobs validate statically, prepare the bench cache, then run tests with coverage.
GPU jobs restore the cache before importing AITER and running bench.
The snapshot, prepare and restore subcommands run in fresh interpreters after installation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aklr.core.platform.device import DeviceTarget

STACKS = ("aiter", "sglang", "vllm")
SHIPPED = "aiter-jit-shipped.json"
CACHE_DIRS = {
    "TRITON_CACHE_DIR": "triton",
    "FLYDSL_RUNTIME_CACHE_DIR": "flydsl-runtime",
    "FLYDSL_AUTOTUNE_CACHE_DIR": "flydsl-autotune",
    "AKLR_KERNEL_CACHE_DIR": "aklr-kernels",
    "TILELANG_CACHE_DIR": "tilelang",
    "TVM_FFI_CACHE_DIR": "tvm-ffi",
    "XDG_CACHE_HOME": "xdg",
    "AITER_ROOT_DIR": "aiter-root",
    "AITER_JIT_DIR": "aiter-jit",
}


def targets(stack: str) -> list[tuple[str, bool]]:
    """Each stack times its own plugins. Engine images also check AITER without timing."""
    result = [(f"aklr/plugins/{stack}", True)]
    if stack != "aiter":
        result.append(("aklr/plugins/aiter", False))
    return result


def output_dir(value: str, checkout: Path) -> Path:
    path = Path(value).absolute()
    for component in (*reversed(path.parents), path):
        if component.is_symlink():
            raise ValueError(f"{component} is a symbolic link")
    path = path.resolve()
    if path.is_relative_to(checkout):
        raise ValueError(f"{path} is inside the checkout")
    return path


def check_baseline(environment: dict[str, str]) -> None:
    # This import builds into the JIT directory. It must follow snapshot or restore.
    if environment["STACK"] == "aiter":
        subprocess.run(
            ["python3", "-"],
            env=environment,
            text=True,
            check=True,
            input="""
import json, os
from importlib.metadata import distribution
from pathlib import Path
import aiter

dist = distribution("amd-aiter")
assert Path(aiter.__file__).samefile(dist.locate_file("aiter/__init__.py")), aiter.__file__
commit = json.loads(dist.read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert commit == os.environ["AKLR_BASELINE_AITER"], commit
""",
        )


def summarize(directory: Path, artifact: str) -> int:
    summary = directory.parent / "summary.md"
    try:
        report = json.loads((directory / "report.json").read_text())
        conclusion = (directory / "report.md").read_text().splitlines()[0].lstrip("# ")
        lines = [
            f"**{conclusion}** · artifact `{artifact}` · head `{report['head_sha'][:12]}`",
            "",
            "| validator | status | findings | elapsed seconds |",
            "| --- | --- | --- | --- |",
        ]
        for item in report["validators"]:
            elapsed = item.get("elapsed_secs")
            elapsed = "-" if elapsed is None else f"{elapsed:.1f}"
            findings = len(item.get("findings") or [])
            lines.append(f"| {item['name']} | {item['status']} | {findings} | {elapsed} |")
        code = 0
    except (OSError, ValueError, LookupError, TypeError) as error:
        print(f"::error::{artifact}: no complete report in {directory}: {error}")
        lines = [f"`{artifact}`: no complete report"]
        code = 1
    with summary.open("a") as stream:
        print("", *lines, "", sep="\n", file=stream)
    return code


class ValidationJob:
    def __init__(self, state: Path):
        self.stack = os.environ["STACK"]
        self.cpu = os.environ["JOB_DEVICE"] == "cpu"
        if os.environ.get("VALIDATE") not in ("true", "false"):
            raise ValueError("The audit must set VALIDATE to true or false")
        self.enabled = os.environ["VALIDATE"] == "true"
        if self.stack not in STACKS or os.environ["JOB_DEVICE"] not in ("cpu", "gpu"):
            raise ValueError("Expected STACK=aiter|sglang|vllm and JOB_DEVICE=cpu|gpu")
        if (self.stack == "aiter") != bool(os.environ.get("AKLR_BASELINE_AITER")):
            raise ValueError("Only the AITER stack requires AKLR_BASELINE_AITER")
        if self.cpu and not os.environ.get("TESTS"):
            raise ValueError("CPU jobs require TESTS")
        if self.enabled and self.cpu and int(os.environ["VALIDATION_WORKERS"]) < 1:
            raise ValueError("VALIDATION_WORKERS must be positive")

        checkout = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
        self.state = state
        self.reports = output_dir(
            os.environ.get("REPORTS") or os.environ["RUNNER_TEMP"] + "/gpu-reports", checkout
        )
        self.cache = output_dir(os.environ.get("BENCH_CACHE_DIR") or "/tmp/aklr-bench-cache", checkout)
        if self.enabled:
            self.artifact = output_dir(os.environ["PRECOMPILE_DIR"], checkout)
        if self.cache.exists() and (not self.cache.is_dir() or any(self.cache.iterdir())):
            raise ValueError(f"{self.cache} must be an empty cache")
        self.cache.mkdir(parents=True, exist_ok=True)
        (self.reports / "test-reports").mkdir(parents=True, exist_ok=True)
        self.env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(state))
        for name, folder in CACHE_DIRS.items():
            if name != "AITER_JIT_DIR" or self.stack == "aiter":
                self.env[name] = str(self.cache / folder)

    def configure(self) -> None:
        if self.cpu:
            if Path("/dev/kfd").exists():
                raise ValueError("The CPU job can see the GPU driver")
            subprocess.run(
                ["python3", "-c", "import torch; assert torch.cuda.device_count() == 0"],
                check=True,
                env=self.env,
            )
            self.env["GPU_ARCHS"] = "gfx950"
            # AITER builds gfx950 for both 128 and 256 CUs. CI targets the MI355X.
            self.compute_units = "256"
            self.env.setdefault("OMP_NUM_THREADS", "1")
            self.env.setdefault("MAX_JOBS", "8")
            self.env.setdefault("AITER_MAX_JOBS", "8")
        else:
            probe = """import torch
assert torch.version.hip and torch.cuda.is_available(), "no ROCm GPU"
devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
target, = {(d.gcnArchName.split(":")[0], d.multi_processor_count) for d in devices}
print(*target)
"""
            self.env["GPU_ARCHS"], self.compute_units = subprocess.check_output(
                ["python3", "-c", probe], text=True, env=self.env
            ).split()
        subprocess.run(["python3", "-m", "pip", "install", "-e", "."], env=self.env, check=True)
        self.validation_env = self.env.copy()
        if not any(k.startswith(("FLYDSL_DEBUG_", "FLYDSL_DUMP_", "FLYDSL_KTRACE_")) for k in self.env):
            self.validation_env["FLYDSL_DEBUG_MAX_LOC_DEPTH"] = "1"

    def cache_step(self, command: str) -> int:
        args = ["python3", ".github/scripts/validation_job.py", command, "--cache-dir", self.cache]
        if command != "snapshot":
            args.extend(["--artifact-dir", self.artifact, "--summary", self.reports / "summary.md"])
        if command == "prepare":
            args.extend(["--workers", self.env["VALIDATION_WORKERS"]])
        env = self.env if command == "snapshot" else self.validation_env | {"CU_NUM": self.compute_units}
        return subprocess.run(args, env=env).returncode

    def validate(self) -> int:
        options = ["--base", self.env["BASE"]] if self.env.get("BASE") else []
        env = self.validation_env.copy()
        if self.cpu:
            # Keep rocJITsu's fault log and exit status without a GPU core file per failed replay.
            env.setdefault("HSA_DISABLE_COREDUMP_ON_EXCEPTION", "1")
            options.extend(["--validators", "sanitize,verify", "--workers", self.env["VALIDATION_WORKERS"]])
        else:
            options.extend(["--validators", "bench"])
        first = 0
        for under, timed in targets(self.stack):
            name = "report" if timed else "check"
            directory = self.reports / name
            command = ["python3", "-m", "aklr", "validate", *options, "--under", under, "--out", directory]
            if not self.cpu and not timed:
                command.append("--no-timing")
            code = subprocess.run(command, env=env).returncode
            if code:
                print(f"::error::Validation of {under} failed (exit {code})")
            summary = summarize(directory, self.env.get(f"{name.upper()}_ARTIFACT", ""))
            first = first or code or summary
        return first

    def prepare(self) -> int:
        snapshot_code = self.cache_step("snapshot")
        check_baseline(self.env)
        deps = self.state / "validation-deps"
        # The build uses nproc, which honors the validation workers' OMP_NUM_THREADS=1.
        validation = subprocess.run(
            ["bash", ".github/scripts/install_validation_deps.sh", deps],
            env=os.environ | {"TMPDIR": str(self.state)},
        ).returncode
        if validation:
            print(f"::error::The validation tools were not installed (exit {validation})")
        else:
            self.validation_env["PATH"] = f"{deps}/bin:{self.env['PATH']}"
            validation = self.validate()
        compiled = snapshot_code or self.cache_step("prepare")
        if compiled:
            print(f"::error::The CPU precompile failed (exit {compiled})")
        return validation or compiled

    def bench(self) -> int:
        restored = self.cache_step("restore")
        if restored:
            print(f"::error::The CPU precompile did not restore (exit {restored})")
            return restored
        check_baseline(self.env)
        return self.validate()

    def tests(self) -> int:
        subprocess.run(
            [
                "python3",
                "-m",
                "pip",
                "install",
                "--ignore-installed",
                "--no-deps",
                "-r",
                "requirements/test.txt",
            ],
            env=self.env,
            check=True,
        )
        site = subprocess.check_output(
            ["python3", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            text=True,
            env=self.env,
        ).strip()
        Path(site, "coverage_subprocess.pth").write_text("import coverage; coverage.process_startup()\n")
        coverage = str(self.state / ".coverage")
        reports = self.reports / "test-reports"
        command = [
            "timeout",
            "-k",
            "60s",
            "45m",
            "python3",
            "-m",
            "coverage",
            "run",
            "-m",
            "pytest",
            "-v",
            *self.env["TESTS"].split(),
            "--timeout=600",
            "--timeout-method=thread",
            f"--junitxml={reports}/aklr.xml",
        ]
        env = self.env | {
            "COVERAGE_FILE": coverage,
            "COVERAGE_PROCESS_START": str(Path.cwd() / "pyproject.toml"),
        }
        with (
            (reports / "aklr.log").open("w") as log,
            subprocess.Popen(
                command,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            ) as process,
        ):
            for line in process.stdout:
                print(line, end="")
                log.write(line)
        if process.returncode:
            print(f"::error::Unit tests failed (exit {process.returncode})")
        combined = subprocess.run(
            ["python3", "-m", "coverage", "combine", "--append", self.state],
            env=self.env | {"COVERAGE_FILE": coverage},
        )
        if combined.returncode:
            print(f"::error::coverage combine failed (exit {combined.returncode})")
            return process.returncode or combined.returncode
        shutil.copyfile(coverage, self.reports / f"coverage_data_{self.stack}")
        return process.returncode

    def run(self) -> int:
        if not self.cpu and not self.enabled:
            return 0
        self.configure()
        if not self.cpu:
            return self.bench()
        if not self.enabled:
            check_baseline(self.env)
        prepared = self.prepare() if self.enabled else 0
        tests = self.tests()
        return prepared or tests


def cache_dirs(cache_dir: Path) -> dict[str, Path]:
    from aklr.core.aot import artifacts
    from aklr.core.platform import env

    root = artifacts.checked_path(cache_dir)
    dirs = {}
    for variable, category in CACHE_DIRS.items():
        given = env.AKLR_KERNEL_CACHE_DIR if variable == "AKLR_KERNEL_CACHE_DIR" else os.environ.get(variable)
        if given is None and variable == "AITER_ROOT_DIR":
            continue
        if given is None and variable == "AITER_JIT_DIR":
            dirs[category] = aiter_package_jit()
            continue
        if given is None or artifacts.checked_path(Path(given)) != root / category:
            raise artifacts.ArtifactError(f"{variable} is {given}, not {root / category}")
        if category in artifacts.CACHES:
            dirs[category] = root / category
    return dirs


def aiter_package_jit() -> Path:
    """AITER's jit directory with AITER_JIT_DIR unset, found without importing AITER."""
    from aklr.core.aot import artifacts

    spec = importlib.util.find_spec("aiter")
    if spec is None or not spec.submodule_search_locations:
        raise artifacts.ArtifactError("aiter is not installed and AITER_JIT_DIR is not set")
    jit = artifacts.checked_path(Path(spec.submodule_search_locations[0], "jit"))
    if not os.access(jit, os.W_OK):
        raise artifacts.ArtifactError(
            f"AITER's jit directory {jit} is not writable: AITER would build in ~/.aiter"
        )
    return jit


def binding(args: argparse.Namespace) -> dict:
    from aklr.core.aot import artifacts

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise artifacts.ArtifactError(f"no commit to bind: {error}") from error
    return {
        "label": args.stack,
        "image": args.image,
        "commit": commit.stdout.strip(),
        "base": args.base or "",
        "num_trials": args.num_trials,
        "targets": [{"under": under, "timed": timed} for under, timed in targets(args.stack)],
        "optional_caches": sorted(name for name in ("AITER_JIT_DIR", "AITER_ROOT_DIR") if name in os.environ),
    }


def precompile(args: argparse.Namespace, device: DeviceTarget) -> list[dict]:
    """Runs in the child process: the plugins this imports set variables in its environment."""
    from aklr.core.aot import artifacts
    from aklr.core.validation import BenchValidator, ValidationScope

    trials = {} if args.num_trials is None else {"num_trials": args.num_trials}
    results = []
    for under, timed in targets(args.stack):
        scope = ValidationScope.of_working_tree(args.base, None).under(under)
        try:
            stats = BenchValidator((), timed=timed, **trials).precompile(scope, device, workers=args.workers)
        except ValueError as error:
            raise artifacts.ArtifactError(f"the precompile of {under} failed: {error}") from error
        results.append({"under": under, "timed": timed, "stats": stats})
    return results


def snapshot(args: argparse.Namespace) -> str:
    from aklr.core.aot import artifacts

    jit = cache_dirs(args.cache_dir)["aiter-jit"]
    files = {"/".join(parts): digest for parts, digest in artifacts.snapshot(jit).items()}
    shipped = artifacts.checked_path(args.cache_dir / SHIPPED)
    shipped.parent.mkdir(parents=True, exist_ok=True)
    try:
        with shipped.open("x", encoding="utf-8") as stream:
            json.dump(files, stream)
    except FileExistsError as error:
        raise artifacts.ArtifactError(
            f"{shipped} exists already: a later snapshot misses what came before"
        ) from error
    return f"AITER's jit directory {jit} holds {len(files)} files before the job imports AITER"


def save_cache(args: argparse.Namespace, device: DeviceTarget) -> str:
    from aklr.core.aot import artifacts

    dirs = cache_dirs(args.cache_dir)
    artifact_dir = artifacts.checked_path(args.artifact_dir)
    if artifact_dir.exists() and (not artifact_dir.is_dir() or any(artifact_dir.iterdir())):
        raise artifacts.ArtifactError(f"{artifact_dir} is not an empty directory")
    since = {}
    if "AITER_JIT_DIR" not in os.environ:
        shipped = artifacts.checked_path(args.cache_dir / SHIPPED)
        try:
            files = json.loads(shipped.read_text(encoding="utf-8"))
            if not isinstance(files, dict) or not all(isinstance(value, str) for value in files.values()):
                raise ValueError("invalid file digests")
        except (OSError, ValueError) as error:
            raise artifacts.ArtifactError(
                f"no snapshot of AITER's jit directory ({error}): run snapshot first"
            ) from error
        since["aiter-jit"] = {tuple(name.split("/")): digest for name, digest in files.items()}
    job = binding(args)
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=1) as pool:
        stats = pool.submit(precompile, args, device).result()
    compile_secs = time.monotonic() - started
    statuses: Counter[str] = Counter()
    incomplete = {"failed", "timed_out", "not_started"}
    for entry in stats:
        statuses.update(entry["stats"]["statuses"])
        for outcome in entry["stats"]["outcomes"]:
            if outcome["status"] in incomplete:
                print(f"  {outcome['status']}: {outcome['key']}: {outcome['reason'][:300]}")
    if any(statuses[state] for state in incomplete):
        raise artifacts.ArtifactError("CPU precompile incomplete; see the task failures above")
    saved = artifacts.save(
        artifact_dir,
        dirs,
        device,
        binding=job,
        packages=(*artifacts.PACKAGES, "sglang", "vllm"),
        since=since,
        extra={
            "precompile": stats,
            "compile_secs": round(compile_secs, 1),
            "cache_dir": str(args.cache_dir.absolute()),
            "checkout": os.getcwd(),
            "aiter_jit_dir": str(dirs["aiter-jit"]),
        },
    )
    counted = ", ".join(f"{status} {count}" for status, count in statuses.items() if count)
    return (
        f"CPU precompile ({args.stack}): {statuses.total()} tasks ({counted or 'none'}) in {compile_secs:.0f} s; "
        f"{saved.files} files, {saved.bytes / 2**20:.1f} MiB packed, "
        f"{saved.triton_entries_left_out} incomplete Triton entries left out"
    )


def restore_cache(args: argparse.Namespace, device: DeviceTarget) -> str:
    from aklr.core.aot import artifacts

    dirs = cache_dirs(args.cache_dir)
    loaded = artifacts.load(
        args.artifact_dir,
        dirs,
        device,
        binding=binding(args),
        packages=(*artifacts.PACKAGES, "sglang", "vllm"),
        occupied=() if "AITER_JIT_DIR" in os.environ else ("aiter-jit",),
    )
    return (
        f"Restored the CPU precompile of {args.stack}: {loaded.placed} files ({loaded.present} already present), "
        f"{loaded.bytes / 2**20:.1f} MiB, {loaded.triton_groups} Triton groups relocated"
    )


def cache_command() -> int:
    from aklr.core.aot import artifacts
    from aklr.core.platform.device import DeviceTarget

    parser = argparse.ArgumentParser(
        prog="python3 .github/scripts/validation_job.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--cache-dir", type=Path, required=True)
    common.add_argument("--summary", type=Path, help="a file to append the result line to")
    commands.add_parser("snapshot", parents=[common])
    job = argparse.ArgumentParser(add_help=False, parents=[common])
    job.add_argument("--artifact-dir", type=Path, required=True)
    job.add_argument("--stack", choices=STACKS, default=os.environ.get("STACK"), help="default: $STACK")
    job.add_argument("--image", default=os.environ.get("IMAGE", ""), help="default: $IMAGE")
    job.add_argument(
        "--base", default=os.environ.get("BASE") or None, help="as validate --base (default: $BASE)"
    )
    job.add_argument(
        "--arch", default=os.environ.get("GPU_ARCHS", "gfx950"), help="default: $GPU_ARCHS or gfx950"
    )
    job.add_argument("--hardware", default="MI355X")
    job.add_argument("--num-trials", type=int, help="as validate --num-trials (default: validate's)")
    commands.add_parser("prepare", parents=[job]).add_argument("--workers", type=int, default=1)
    commands.add_parser("restore", parents=[job])
    args = parser.parse_args()
    if args.command != "snapshot" and args.stack not in STACKS:
        parser.error(f"--stack or STACK must be one of {', '.join(STACKS)}, not {args.stack!r}")

    try:
        if args.summary:
            args.summary = artifacts.checked_path(args.summary)
        if args.command == "snapshot":
            line = snapshot(args)
        else:
            device = DeviceTarget.from_names(args.arch, args.hardware)
            if not device.is_complete:
                raise artifacts.ArtifactError(
                    f"--arch {args.arch!r} and --hardware {args.hardware!r} name no single GPU"
                )
            line = save_cache(args, device) if args.command == "prepare" else restore_cache(args, device)
    except artifacts.ArtifactError as error:
        print(f"validation_job {args.command}: {error}", file=sys.stderr)
        return 1
    print(line)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as summary:
            summary.write(f"\n{line}\n")
    return 0


def main() -> int:
    if len(sys.argv) > 1:
        return cache_command()
    try:
        with tempfile.TemporaryDirectory() as state:
            return ValidationJob(Path(state)).run()
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        print(f"::error::{error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
