# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ahead-of-time compilation for one GPU target on a CPU without it, sharing each backend's native compiler,
specialization and cache with GPU JIT.

- Triton: official :func:`triton.compile` with an explicit ``GPUTarget`` and ``ASTSource`` (derived through
  Triton's own binder, :meth:`Compiler.triton_source`), with cache hits reported by Triton's compilation
  listener.
- FlyDSL: official ``aiter.aot.flydsl.dry_run.dry_run`` and ``requested_kernels`` unmodified; scenarios
  outside official ``COMPILE_ONLY=1`` support fall back to GPU JIT explicitly.
- HIP: public ``aklr.core.jit.hip_extension.load_library`` into ``get_build_cache_path() / "hip"``.
- AITER: official ``aiter.jit.core.build_module`` and Baseline-declared ``aot_modules`` / ``aot_commands``.

Compiling only writes cache artifacts; it never loads GPU binaries or warms dispatch tables."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from aklr.core.aot.async_compile import AsyncCompile, ProcessResult, available_resources, default_workers
from aklr.core.platform.device import DeviceTarget

if TYPE_CHECKING:
    from triton.compiler import ASTSource, CompiledKernel

    from aklr.core.contract.op import OpContract

__all__ = ["BACKENDS", "STATUSES", "CompileResult", "CompileTask", "Compiler"]

BACKENDS = ("triton", "flydsl", "hip", "aiter", "hsaco", "python", "runtime")
STATUSES = ("compiled", "cached", "fallback", "failed", "timed_out", "not_started", "skipped")
MEMORY_PER_COMPILE_JOB = 1_500_000_000
AITER_CORE = "aiter core"
WORKER = "from aklr.core.aot.compiler import _worker_main; _worker_main()"
REASONS_KEPT = 20
HIP_PREFIX = "aklr_hip_"


@dataclass(frozen=True)
class CompileTask:
    """One keyed unit of ahead-of-time work run in an isolated worker process.

    ``run`` is a picklable callable taking the :class:`Compiler` and returning a :class:`CompileResult` or a
    sequence of them. Heavier ``cost`` starts first; ``heavy=True`` holds half the pool's slots and build
    parallelism (for multi-job C++/AOT builds)."""

    key: str
    backend: str
    run: Callable[[Compiler], CompileResult | Sequence[CompileResult]]
    role: str = ""
    cost: float = 1.0
    heavy: bool = False
    covers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"unknown backend {self.backend!r}: expected one of {', '.join(BACKENDS)}")


@dataclass(frozen=True)
class CompileResult:
    """Verified outcome of one compilation unit: real artifacts written or reused, or why GPU JIT runs it."""

    key: str
    backend: str
    status: str
    role: str = ""
    reason: str = ""
    covers: tuple[str, ...] = ()
    written: int = 0
    reused: int = 0
    calls: int = 0
    fallbacks: tuple[str, ...] = ()
    elapsed_secs: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Compiler:
    """Ahead-of-time compiler for one :class:`DeviceTarget` of :attr:`TARGETS`."""

    TARGETS: ClassVar[dict[DeviceTarget, tuple[str, int, int]]] = {
        DeviceTarget.from_names("gfx950", "MI355X"): ("AMD Instinct MI355X", 256, 163840)
    }

    def __init__(self, target: DeviceTarget) -> None:
        if target not in self.TARGETS:
            supported = ", ".join(map(str, self.TARGETS))
            raise ValueError(f"no ahead-of-time compile for {target}: only for {supported}")
        self.target = target
        self.device_name, self.cu_num, self.shared_memory = self.TARGETS[target]
        self.warp_size = 32 if target.arch.startswith("gfx1") else 64

    def triton_source(self, fn: Any, *args: Any, **kwargs: Any) -> tuple[ASTSource, dict[str, Any]]:
        """Derives an ``ASTSource`` and backend compile options for a Triton ``JITFunction`` using Triton's
        own binder and backend option/attribute parsers, sharing GPU JIT specialization without a GPU."""
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource, make_backend
        from triton.runtime.jit import create_function_from_signature, find_paths_if, get_iterable_path

        target = GPUTarget("hip", self.target.arch, self.warp_size)
        backend = make_backend(target)
        binder = create_function_from_signature(fn.signature, fn.params, backend)
        bound_args, specialization, _ = binder(*args, **kwargs)
        options = backend.parse_options(kwargs)
        sigkeys = [param.name for param in fn.params]
        for name in kwargs:
            if name not in options.__dict__ and name not in sigkeys:
                raise KeyError(f"Keyword argument {name} was specified but unrecognised")
        sigvals = [entry[0] for entry in specialization]
        signature = dict(zip(sigkeys, sigvals, strict=True))
        values = list(bound_args.values())
        constexprs = {
            path: get_iterable_path(values, path)
            for path in find_paths_if(sigvals, lambda _, value: value == "constexpr")
        }
        attrvals = ["" if entry[0] == "constexpr" else entry[1] for entry in specialization]
        attrs = {
            path: backend.parse_attr(get_iterable_path(attrvals, path))
            for path in find_paths_if(attrvals, lambda _, value: isinstance(value, str))
        }
        return ASTSource(fn, signature, constexprs, attrs), dict(options.__dict__)

    def compile_triton(
        self, source: ASTSource, *, options: Mapping[str, object] | None = None
    ) -> tuple[CompiledKernel, bool]:
        """Compiles ``source`` via official :func:`triton.compile` for this target into Triton's cache,
        returning ``(compiled_kernel, cache_hit)`` from Triton's compilation listener without loading it."""
        import triton
        from triton.backends.compiler import GPUTarget

        arch = (options or {}).get("arch") or triton.knobs.runtime.override_arch or self.target.arch
        if arch != self.target.arch:
            raise ValueError(f"no ahead-of-time compile for {arch}: only for {self.target.arch}")
        target = GPUTarget("hip", self.target.arch, self.warp_size)
        previous = triton.knobs.compilation.listener
        hits: list[bool] = []

        def observe(**event: Any) -> None:
            hits.append(bool(event.get("cache_hit", False)))
            if previous is not None:
                previous(**event)

        triton.knobs.compilation.listener = observe
        try:
            kernel = triton.compile(source, target=target, options=options)
        finally:
            triton.knobs.compilation.listener = previous
        return kernel, (hits[-1] if hits else False)

    @contextmanager
    def compile_context(self) -> Iterator[set[Any]]:
        """Official ``aiter.aot.flydsl.dry_run.dry_run`` paired with ``requested_kernels``: compiles every
        FlyDSL launch reached under ``COMPILE_ONLY=1`` and yields the set of cache identities FlyDSL derived
        (``str`` artifact keys on FlyDSL >= 0.5 or ``(manager_key, cache_key)`` pairs on older releases).
        Requires the process to start with aiter's ``replay_env`` for this target."""
        from aiter.aot.flydsl.common import check_replay_process
        from aiter.aot.flydsl.dry_run import dry_run
        from aiter.aot.flydsl.replay import requested_kernels

        check_replay_process(self.target.arch)
        with (
            requested_kernels() as kernels,
            dry_run(self.target.arch, self.cu_num, self.device_name, python_ops=True),
        ):
            yield kernels

    def verify_flydsl_artifacts(
        self,
        kernels: Iterable[Any],
        started_ns: int,
        *,
        flydsl_cache_dir: Path | None = None,
    ) -> tuple[int, int]:
        """Counts real ``.pkl`` artifacts on disk in ``FLYDSL_RUNTIME_CACHE_DIR`` matching ``kernels``:
        ``(written, reused)`` by whether each file's mtime is at least ``started_ns``."""
        items = list(kernels)
        if not items:
            return 0, 0
        root_text = (
            str(flydsl_cache_dir)
            if flydsl_cache_dir is not None
            else os.environ.get("FLYDSL_RUNTIME_CACHE_DIR", "")
        )
        if not root_text:
            return 0, 0
        root = Path(root_text)
        if not root.is_dir():
            return 0, 0
        written: set[Path] = set()
        reused: set[Path] = set()
        unmatched = 0
        for item in items:
            if isinstance(item, tuple) and len(item) == 2:
                manager_key, cache_key = item
                safe = hashlib.sha256(str(cache_key).encode()).hexdigest()[:16]
                matches = [
                    path
                    for pattern in (f"*_{manager_key}/{safe}.pkl", f"{manager_key}/{safe}.pkl")
                    for path in root.glob(pattern)
                    if path.is_file() and not path.is_symlink()
                ]
                if not matches:
                    matches = [
                        path
                        for pattern in (f"*_{manager_key}/*.pkl", f"{manager_key}/*.pkl")
                        for path in root.glob(pattern)
                        if path.is_file() and not path.is_symlink()
                    ]
            else:
                key = str(item)
                matches = [
                    path for path in root.glob(f"*/{key}.pkl") if path.is_file() and not path.is_symlink()
                ]
                if not matches:
                    unmatched += 1
                    continue
            for path in matches:
                (written if path.stat().st_mtime_ns >= started_ns else reused).add(path)
        w_count = len(written)
        r_count = len(reused - written)
        if unmatched:
            matched = written | reused
            extras = [
                path
                for path in root.glob("*/*.pkl")
                if path not in matched and path.is_file() and not path.is_symlink()
            ]
            fresh = sum(1 for path in extras if path.stat().st_mtime_ns >= started_ns)
            existing = len(extras) - fresh
            extra_w = min(unmatched, fresh)
            extra_r = min(unmatched - extra_w, existing)
            w_count += extra_w
            r_count += extra_r
        return w_count, r_count

    def hip_package(self, schema: OpContract) -> str | None:
        """The torch extension package name a HIP schema builds into, or None for other languages."""
        from aklr.core.runtime.builder import HipBuilder

        if schema.kernel is None or not HipBuilder().can_build(schema):
            return None
        return f"{HIP_PREFIX}{schema.kernel.content_hash[:16]}"

    def compile_hip(self, schema: OpContract, *, role: str = "candidate") -> CompileResult:
        """Builds a HIP kernel's library via public ``hip_extension.load_library`` into the kernel cache
        returned by public ``get_build_cache_path()`` (which reads ``env``)."""
        from aklr.core.jit import hip_extension
        from aklr.core.runtime.builder.builder import get_build_cache_path

        package = self.hip_package(schema)
        if package is None or schema.kernel is None:
            raise ValueError(f"{schema.name} is not a hip kernel")
        if not DeviceTarget.matches_target(self.target, schema.kernel.targets):
            targets = ", ".join(map(str, schema.kernel.targets))
            raise ValueError(f"{schema.name} is for {targets}, not {self.target}")
        build_path = get_build_cache_path() / "hip" / package
        before = (
            {path: path.stat().st_mtime_ns for path in build_path.glob("*/built") if path.is_file()}
            if build_path.is_dir()
            else {}
        )
        sources = {source.path: source.content for source in schema.kernel.sources}
        library = hip_extension.load_library(package, sources, build_path, self.target.arch)
        marker = library.with_name("built")
        if not marker.is_file() and not library.is_file():
            raise RuntimeError(f"hip_extension built {package} but no {library}")
        cached = marker in before and marker.stat().st_mtime_ns == before[marker]
        return CompileResult(
            package,
            "hip",
            "cached" if cached else "compiled",
            role=role,
            written=0 if cached else 1,
            reused=1 if cached else 0,
        )

    def aiter_modules(
        self, schemas: Iterable[OpContract], *, ranks_of: Callable[[OpContract], int] | None = None
    ) -> list[str]:
        """Deduplicated AITER JIT modules declared by ``schemas``' Baselines, ordered by earliest priority."""
        rank: dict[str, int] = {}
        for schema in schemas:
            ranks = (
                schema.ranks_at(schema.point(schema.workloads[0].axes))
                if ranks_of is None
                else ranks_of(schema)
            )
            for index, module in enumerate(schema.baseline.aot_modules(schema, ranks)):
                rank[module] = min(index, rank.get(module, index))
        return sorted(rank, key=rank.__getitem__)

    def aot_commands(self, schema: OpContract, axes: Mapping[str, int], ranks: int) -> list[tuple[str, ...]]:
        """Official ahead-of-time commands declared by ``schema``'s Baseline at ``axes`` and ``ranks``."""
        return [tuple(command) for command in schema.baseline.aot_commands(schema, axes, ranks)]

    def compile_aiter_module(self, name: str, *, role: str = "baseline") -> CompileResult:
        """Builds an AITER C++ JIT module via official ``aiter.jit.core.build_module`` unless already built."""
        if os.environ.get("GPU_ARCHS") != self.target.arch:
            raise ValueError(f"GPU_ARCHS is {os.environ.get('GPU_ARCHS')}, not {self.target.arch}")
        from aiter.jit import core

        library = Path(core.get_user_jit_dir(), f"{name}{core.JIT_LIB_EXT}")
        if library.is_file():
            return CompileResult(name, "aiter", "cached", role=role, reused=1)
        args = core.get_args_of_build(name)
        if not args["srcs"]:
            raise ValueError(f"aiter's optCompilerConfig.json has no module {name}")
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
        if not library.is_file():
            raise RuntimeError(f"aiter built {name} but no {library}")
        return CompileResult(name, "aiter", "compiled", role=role, written=1)

    def compile_command(
        self, argv: Sequence[str], *, flydsl_cache_dir: Path | None = None, role: str = "baseline"
    ) -> CompileResult:
        """Runs a Baseline ahead-of-time command in an isolated FlyDSL cache dir, links new artifacts into
        ``FLYDSL_RUNTIME_CACHE_DIR``, and counts newly written vs already-cached files."""
        root_text = (
            str(flydsl_cache_dir)
            if flydsl_cache_dir is not None
            else os.environ.get("FLYDSL_RUNTIME_CACHE_DIR", "")
        )
        if not root_text:
            raise ValueError("a command files FlyDSL kernels: set FLYDSL_RUNTIME_CACHE_DIR")
        root = Path(root_text)
        root.mkdir(parents=True, exist_ok=True)
        written = reused = 0
        with tempfile.TemporaryDirectory(prefix=".aot-command-", dir=root.parent) as own:
            subprocess.run(list(argv), env=os.environ | {"FLYDSL_RUNTIME_CACHE_DIR": own}, check=True)
            for path in sorted(Path(own).rglob("*")):
                if (
                    path.is_symlink()
                    or not path.is_file()
                    or path.name.startswith(".")
                    or path.suffix == ".lock"
                ):
                    continue
                final = root / path.relative_to(own)
                final.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(path, final)
                    written += 1
                except FileExistsError:
                    reused += 1
        key = " ".join(argv[1:]) if len(argv) > 1 else str(argv[0])
        status = "compiled" if written else ("cached" if reused else "fallback")
        reason = "" if status != "fallback" else "command produced no FlyDSL cache artifacts"
        return CompileResult(key, "flydsl", status, role=role, reason=reason, written=written, reused=reused)

    def compile_runtime_helpers(self) -> CompileResult:
        """Compiles shared runtime helpers: AKLR's kernel tracer, Triton's HIP utilities, tvm_ffi's ROCm
        torch addon, and ``testing._flush_l2_cache_kernel`` via official :meth:`compile_triton`."""
        written = reused = 0
        fallbacks: list[str] = []

        def build_tracer() -> tuple[int, int]:
            testing = importlib.import_module("aklr.core.utils.testing")
            path = Path(testing.kernel_tracer().__file__)
            return (1, 0) if path.is_file() else (0, 0)

        def build_hip_utils() -> tuple[int, int]:
            from triton import knobs
            from triton.backends.amd.driver import HIPUtils

            cache = Path(knobs.cache.dir)
            before = set(cache.glob("*/hip_utils*.so"))
            try:
                HIPUtils()
            except RuntimeError:
                if not list(cache.glob("*/hip_utils*.so")):
                    raise
            after = set(cache.glob("*/hip_utils*.so"))
            return (len(after - before), len(after & before))

        def build_flush_l2() -> tuple[int, int]:
            import torch
            import triton
            from triton.runtime.jit import MockTensor

            testing = importlib.import_module("aklr.core.utils.testing")
            n = 1_073_741_824 // 4
            blocks = triton.cdiv(n, 4096)
            source, options = self.triton_source(
                testing._flush_l2_cache_kernel,
                MockTensor(torch.int32, [n]),
                MockTensor(torch.int32, [blocks]),
                n,
                4096,
            )
            kernel, hit = self.compile_triton(source, options=options)
            if not all(Path(path).is_file() for path in kernel.metadata_group.values()):
                raise RuntimeError("flush_l2_cache compiled without metadata group files on disk")
            return (0, 1) if hit else (1, 0)

        steps: dict[str, Callable[[], tuple[int, int]]] = {
            "kernel tracer": build_tracer,
            "Triton's HIP utilities": build_hip_utils,
            "flush_l2_cache": build_flush_l2,
        }
        if importlib.util.find_spec("tvm_ffi") is not None:
            steps["tvm_ffi's ROCm addon"] = tvm_ffi_rocm_addon
        for name, step in steps.items():
            try:
                w, r = step()
                written += w
                reused += r
            except Exception as error:
                fallbacks.append(f"{name}: {message(error)}")
        status = "compiled" if written else ("cached" if reused else "fallback")
        reason = "; ".join(fallbacks)
        return CompileResult(
            "runtime helpers",
            "runtime",
            status,
            role="runtime",
            reason=reason,
            written=written,
            reused=reused,
            fallbacks=tuple(fallbacks),
        )

    def compile_batch(
        self,
        tasks: Iterable[CompileTask],
        *,
        workers: int | None = None,
        timeout_secs: float = 1800.0,
        budget_secs: float | None = None,
        scratch: Path | None = None,
    ) -> tuple[CompileResult, ...]:
        """Runs deduplicated ``tasks`` (heaviest first) in isolated worker processes via one
        :class:`AsyncCompile` pool, waiting with :meth:`AsyncCompile.wait`. Heavy tasks hold half the pool's
        slots and scaled build parallelism; AITER's first import runs sequentially first when installed."""
        cpus, memory = available_resources()
        workers = workers or default_workers(cpus, memory)
        heavy_slots = max(1, workers // 2)
        unique: dict[str, CompileTask] = {}
        for task in tasks:
            unique.setdefault(task.key, task)
        ordered = sorted(unique.values(), key=lambda task: (task.heavy, task.cost), reverse=True)
        results: list[CompileResult] = []
        with ExitStack() as stack:
            if scratch is None:
                scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="aot-")))
            scratch.mkdir(parents=True, exist_ok=True)
            compiling = stack.enter_context(AsyncCompile(workers, budget_secs=budget_secs))
            replay_env = None
            if ordered and importlib.util.find_spec("aiter") is not None:
                core_task = CompileTask(AITER_CORE, "aiter", _aiter_core, role="runtime")
                core_results, extra = self._run(compiling, core_task, scratch, dict(os.environ), timeout_secs)
                results.extend(core_results)
                replay_env = extra.get("replay_env")
            for task in ordered:
                task_slots = heavy_slots if task.heavy else 1
                task_cpus = max(1, cpus * task_slots // workers)
                task_memory = memory * task_slots // workers
                task_jobs = max(1, min(task_cpus, task_memory // MEMORY_PER_COMPILE_JOB))
                env = self._environment(task, replay_env, task_cpus, task_jobs)
                compiling.submit(
                    task.key,
                    self._run,
                    compiling,
                    task,
                    scratch,
                    env,
                    timeout_secs,
                    slots=task_slots,
                )
            for task_results, _ in compiling.wait():
                results.extend(task_results)
        return tuple(results)

    def _environment(
        self, task: CompileTask, replay_env: Mapping[str, Any] | None, threads: int, jobs: int
    ) -> dict[str, str]:
        env = dict(os.environ)
        if task.backend in ("flydsl", "triton", "runtime") and replay_env is not None:
            env = {name: value for name, value in env.items() if name not in replay_env["unset"]}
            env |= replay_env["set"]
        if not task.heavy and task.backend in ("flydsl", "triton", "runtime"):
            env |= {"OMP_NUM_THREADS": str(threads), "CU_NUM": str(self.cu_num)}
        if task.heavy or task.backend == "aiter":
            env["AITER_MAX_JOBS"] = str(jobs)
        if task.backend == "hip":
            env["MAX_JOBS"] = str(jobs)
        return env

    def _run(
        self,
        compiling: AsyncCompile,
        task: CompileTask,
        scratch: Path,
        env: Mapping[str, str],
        timeout_secs: float,
    ) -> tuple[list[CompileResult], dict[str, Any]]:
        name = hashlib.sha256(task.key.encode()).hexdigest()[:16]
        request, result_file = scratch / f"{name}.request", scratch / f"{name}.json"
        try:
            request.write_bytes(pickle.dumps((self.target, task.run)))
        except Exception as error:
            reason = f"the task could not be handed to a worker: {message(error)}"
            return [
                CompileResult(
                    task.key, task.backend, "failed", role=task.role, reason=reason, covers=task.covers
                )
            ], {}
        argv = [sys.executable, "-c", WORKER, str(request), str(result_file)]
        process = compiling.run_subprocess(
            task.key, argv, env=env, log_path=scratch / f"{name}.log", timeout_secs=timeout_secs
        )
        try:
            record = json.loads(result_file.read_text())
        except (OSError, ValueError):
            record = {}
        return _results_of(task, process, record), record.get("extra", {})


def _results_of(task: CompileTask, process: ProcessResult, record: Mapping[str, Any]) -> list[CompileResult]:
    tail = " ".join(process.log_tail.split())[-1500:]
    base = {
        "key": task.key,
        "backend": task.backend,
        "role": task.role,
        "covers": task.covers,
        "elapsed_secs": process.elapsed_secs,
    }
    if process.not_started:
        return [CompileResult(status="not_started", reason=process.error or "", **base)]
    if process.timed_out:
        return [
            CompileResult(
                status="timed_out", reason=f"stopped after {process.elapsed_secs} s: {tail}", **base
            )
        ]
    if process.error is not None:
        return [CompileResult(status="failed", reason=f"the worker did not start: {process.error}", **base)]
    if process.returncode != 0 or "results" not in record:
        if process.returncode == -signal.SIGABRT and "no ROCm-capable device is detected" in tail:
            return [CompileResult(status="fallback", reason=f"native ROCm call on CPU: {tail}", **base)]
        return [
            CompileResult(
                status="failed", reason=f"the worker ended with exit {process.returncode}: {tail}", **base
            )
        ]
    if record.get("error"):
        return [CompileResult(status="failed", reason=record["error"], **base)]
    out: list[CompileResult] = []
    for item in record["results"]:
        res = CompileResult(
            key=item.get("key") or task.key,
            backend=item.get("backend") or task.backend,
            status=item["status"],
            role=item.get("role") or task.role,
            reason=item.get("reason", ""),
            covers=tuple(item.get("covers") or task.covers),
            written=int(item.get("written", 0)),
            reused=int(item.get("reused", 0)),
            calls=int(item.get("calls", 0)),
            fallbacks=tuple(item.get("fallbacks", ()))[:REASONS_KEPT],
            elapsed_secs=float(item.get("elapsed_secs") or process.elapsed_secs),
        )
        out.append(res)
    if len(out) == 1 and out[0].key != task.key:
        out[0] = replace(out[0], key=task.key)
    return out


def tvm_ffi_rocm_addon() -> tuple[int, int]:
    """Builds, unless cached, tvm_ffi's ROCm torch addon; returns ``(written, reused)``."""
    import torch

    major, minor = torch.__version__.split(".")[:2]
    name = f"libtorch_c_dlpack_addon_torch{major}{minor}-rocm.so"
    cache = Path(os.environ.get("TVM_FFI_CACHE_DIR", "~/.cache/tvm-ffi")).expanduser()
    target = cache / name
    if target.is_file():
        return 0, 1
    script = "tvm_ffi.utils._build_optional_torch_c_dlpack"
    build = ["--output-dir", str(cache), "--libname", name, "--build-with-rocm"]
    subprocess.run(
        [sys.executable, "-m", script, *build],
        env=os.environ | {"TVM_FFI_DISABLE_TORCH_C_DLPACK": "1"},
        check=True,
    )
    if not target.is_file():
        raise RuntimeError(f"tvm_ffi did not produce {target}")
    return 1, 0


def _aiter_core(compiler: Compiler) -> tuple[CompileResult, dict[str, Any]]:
    """First import of AITER (sequentially building ``module_aiter_core``) and its ``replay_env`` delta."""
    started_ns = time.time_ns()
    importlib.import_module("aiter")
    from aiter.jit import core

    libraries = sorted(Path(core.get_user_jit_dir()).glob("module_aiter_core*.so"))
    written = sum(1 for lib in libraries if lib.stat().st_mtime_ns >= started_ns)
    reused = len(libraries) - written
    status = "compiled" if written else ("cached" if reused else "fallback")
    extra: dict[str, Any] = {}
    fallbacks: list[str] = []
    try:
        from aiter.aot.flydsl.common import replay_env

        importlib.import_module("aiter.aot.flydsl.dry_run")
        env = replay_env(compiler.target.arch)
        extra["replay_env"] = {
            "set": {name: value for name, value in env.items() if os.environ.get(name) != value},
            "unset": sorted(set(os.environ) - set(env)),
        }
    except ImportError as error:
        fallbacks.append(f"this aiter has no FlyDSL AOT dry run: {message(error)}")
    result = CompileResult(
        AITER_CORE,
        "aiter",
        status,
        role="runtime",
        reason="; ".join(fallbacks),
        written=written,
        reused=reused,
        fallbacks=tuple(fallbacks),
    )
    return result, extra


def message(error: BaseException) -> str:
    return f"{type(error).__name__}: {' '.join(str(error).split())[:300]}"


def _worker_main() -> None:
    request, result_file = map(Path, sys.argv[1:3])
    target, run = pickle.loads(request.read_bytes())
    compiler = Compiler(target)
    record: dict[str, Any] = {"results": [], "extra": {}, "error": None}
    try:
        out = run(compiler)
        if (
            isinstance(out, tuple)
            and len(out) == 2
            and isinstance(out[0], CompileResult)
            and isinstance(out[1], dict)
        ):
            results, record["extra"] = [out[0]], out[1]
        elif isinstance(out, CompileResult):
            results = [out]
        else:
            results = list(out)
        record["results"] = [item.as_dict() for item in results]
    except Exception as error:
        record["error"] = f"{message(error)}\n{''.join(traceback.format_exception(error))[-1500:]}"
    partial = result_file.with_name(f".{result_file.name}.partial")
    partial.write_text(json.dumps(record, default=str))
    partial.replace(result_file)
