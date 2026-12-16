# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compiles ahead, for one GPU target and on a machine without it, what kernels and their Baselines compile
at their first calls on that GPU, into the compilers' own caches, where those calls find it.

Each backend compiles by its own compiler and cache, as on the GPU: Triton by :func:`triton.compile` (an
explicit ``ASTSource``, :meth:`Compiler.compile_triton`) or by a real call's own launch under
:meth:`Compiler.triton_compile_context`; FlyDSL by aiter's FlyDSL AOT dry run, :meth:`Compiler.compile_context`;
a HIP kernel by the extension build its GPU builder loads (:meth:`Compiler.compile_hip`); aiter's C++ modules by
aiter's own build (:meth:`Compiler.compile_aiter_module`); and a Baseline by the ahead-of-time commands it
declares (``OpBaseline.aot_modules`` and ``aot_commands``). Compiling files a kernel; it neither loads it nor
warms a dispatch: the GPU's first call loads it from the cache and warms its key.

:meth:`Compiler.compile_batch` runs :class:`CompileTask`\\ s, each in a process of its own, in one
:class:`~aklr.core.aot.async_compile.AsyncCompile` pool, heaviest first, after aiter's first import; each
:class:`CompileOutcome` counts the cache files the task's process filed (``compiled``) or reused (``cached``),
checked on disk at its end, else says why its calls are left to the GPU (``fallback``)."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from unittest import mock

from aklr.core.aot import artifacts
from aklr.core.aot.async_compile import AsyncCompile, ProcessResult, available_resources, default_workers
from aklr.core.platform.device import DeviceTarget

if TYPE_CHECKING:
    from triton.compiler import ASTSource, CompiledKernel

    from aklr.core.contract.op import OpContract
    from aklr.core.runtime.builder import HipBuilder

__all__ = ["ACTIONS", "STATUSES", "CompileOutcome", "CompileReport", "CompileTask", "Compiler"]

# what a task's process does with its payload:
# aiter_module (a module name), hip (an OpContract), command (an argv), replay (a picklable call taking the
# Compiler and answering {"calls": int, "fallbacks": [str]}), runtime_helpers and aiter_core (nothing)
ACTIONS = ("aiter_module", "hip", "command", "replay", "runtime_helpers", "aiter_core")
STATUSES = ("compiled", "cached", "fallback", "failed", "timed_out", "not_started", "skipped")
CACHE_VARIABLES = {
    "triton": "TRITON_CACHE_DIR",
    "flydsl-runtime": "FLYDSL_RUNTIME_CACHE_DIR",
    "aklr-kernels": "AKLR_KERNEL_CACHE_DIR",
    "tilelang": "TILELANG_CACHE_DIR",
    "tvm-ffi": "TVM_FFI_CACHE_DIR",
    "aiter-jit": "AITER_JIT_DIR",
    "aiter-root": "AITER_ROOT_DIR",
}
MEMORY_PER_COMPILE_JOB = 1_500_000_000
# Actions whose build runs many jobs of its own (AITER_MAX_JOBS): each holds half the workers' slots, CPUs and
# memory, so at most two run at once and a straggler among them still builds with many jobs.
HEAVY_ACTIONS = ("aiter_module", "command")
AITER_CORE = "aiter core"
WORKER = "from aklr.core.aot.compiler import _worker_main; _worker_main()"
REASONS_KEPT = 20


@dataclass(frozen=True)
class CompileTask:
    """One unit of ahead-of-time work, keyed: ``action`` (one of :data:`ACTIONS`) on ``payload``, in a process
    of its own. Heavier ``cost`` starts first; ``covers`` names what the outcome speaks for (schema paths)."""

    key: str
    action: str
    payload: Any = None
    cost: float = 1.0
    covers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"no action {self.action!r}: the actions are {', '.join(ACTIONS)}")


@dataclass(frozen=True)
class CompileOutcome:
    """How a task ended (one of :data:`STATUSES`): the cache files its process filed (``written``) and reused
    (``reused``), the calls that returned, and why calls were left to the GPU (``fallbacks``)."""

    key: str
    action: str
    status: str
    reason: str = ""
    covers: tuple[str, ...] = ()
    written: int = 0
    reused: int = 0
    calls: int = 0
    fallbacks: tuple[str, ...] = ()
    elapsed_secs: float = 0.0


@dataclass(frozen=True)
class CompileReport:
    outcomes: tuple[CompileOutcome, ...]
    workers: int
    cpus: int
    memory: int
    elapsed_secs: float

    def counts(self) -> dict[str, int]:
        return {status: sum(outcome.status == status for outcome in self.outcomes) for status in STATUSES}

    def as_dict(self) -> dict[str, Any]:
        return {
            "workers": self.workers,
            "cpus": self.cpus,
            "memory_gib": round(self.memory / 2**30, 1),
            "elapsed_secs": self.elapsed_secs,
            "statuses": self.counts(),
            "outcomes": [asdict(outcome) for outcome in sorted(self.outcomes, key=lambda o: o.key)],
        }


class Compiler:
    """The ahead-of-time compiles for ``target``, one of :attr:`TARGETS`, each with its device name, number of
    compute units and bytes of shared memory (LDS) a workgroup may use."""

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

    @contextmanager
    def triton_compile_context(self) -> Iterator[None]:
        """Triton as on the target, compiling each launch into Triton's cache and launching nothing: Triton's
        active driver is one of the target that loads no binary and launches nothing, whose benchmarker runs
        each autotune config once (compiling it) and times none; a GPU tensor made inside is a FakeTensor (of
        the fake mode already active, else of a new one); and a FakeTensor's ``data_ptr`` is 256-byte aligned
        as the GPU's allocator aligns a tensor, plus its offset, so Triton specializes a launch (its pointers'
        divisibility by 16) and keys its cache as on the GPU. All restored on exit."""
        import torch
        from torch._guards import detect_fake_mode
        from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
        from triton.runtime.driver import driver

        try:
            previous = driver.active
        except RuntimeError:  # no GPU here: Triton makes its driver at first use, as it did before
            previous = None
        data_ptr = torch.Tensor.data_ptr

        def aligned_data_ptr(tensor: torch.Tensor) -> int:
            if not isinstance(tensor, FakeTensor):
                return data_ptr(tensor)
            if tensor.numel() == 0:
                return 0
            storage = tensor.untyped_storage()._cdata << 8
            return storage + tensor.storage_offset() * tensor.element_size()

        driver.set_active(_compile_only_driver(self))
        torch.Tensor.data_ptr = aligned_data_ptr
        try:
            with detect_fake_mode() or FakeTensorMode():
                yield
        finally:
            torch.Tensor.data_ptr = data_ptr
            driver.set_active(previous)

    @contextmanager
    def compile_context(self) -> Iterator[None]:
        """Real host code run on the CPU as on the target, compiling every launch it reaches: aiter's FlyDSL AOT
        dry run (FakeTensors on a logical GPU, aiter's Python ops run, FlyDSL compiling each launch into its
        cache under ``COMPILE_ONLY=1``) with :meth:`triton_compile_context` over it, so a Triton launch compiles
        too; and ``flydsl.compiler.compile`` of a kernel, which compiles and returns None under
        ``COMPILE_ONLY=1``, answers a callable that does nothing, so a kernel of stages compiled then called
        one after another compiles them all. ``RuntimeError`` unless the process started with aiter's
        ``replay_env`` for the target."""
        import flydsl.compiler as flyc
        from aiter.aot.flydsl.common import check_replay_process
        from aiter.aot.flydsl.dry_run import dry_run

        check_replay_process(self.target.arch)
        compile_type = type(flyc.compile)
        compile_call = compile_type.__call__

        def compile_and_continue(callable_self: Any, func: Any, *args: Any, **kwargs: Any) -> Any:
            result = compile_call(callable_self, func, *args, **kwargs)
            if result is None and (args or kwargs) and os.environ.get("COMPILE_ONLY") == "1":
                return _noop
            return result

        with (
            dry_run(self.target.arch, self.cu_num, self.device_name, python_ops=True),
            self.triton_compile_context(),
            mock.patch.object(compile_type, "__call__", compile_and_continue),
        ):
            yield

    def compile_triton(
        self, source: ASTSource, *, options: Mapping[str, object] | None = None
    ) -> CompiledKernel:
        """Compiles a Triton kernel's ``source``, its signature, constexprs and specialization, with the compile
        ``options`` (``num_warps``, ``num_stages``, ...) by :func:`triton.compile` for the target, into Triton's
        cache where its first call with them on the target finds it; the compiled kernel, not loaded."""
        import triton
        from triton.backends.compiler import GPUTarget

        arch = (options or {}).get("arch") or triton.knobs.runtime.override_arch or self.target.arch
        if arch != self.target.arch:
            raise ValueError(f"no ahead-of-time compile for {arch}: only for {self.target.arch}")
        target = GPUTarget("hip", self.target.arch, self.warp_size)
        return triton.compile(source, target=target, options=options)

    @cached_property
    def _hip_builder(self) -> HipBuilder:
        from aklr.core.runtime.builder import HipBuilder

        return HipBuilder()

    def hip_package(self, schema: OpContract) -> str | None:
        """The torch extension a HIP kernel builds into, schemas of one package building once; None for a kernel
        in another language."""
        if not self._hip_builder.can_build(schema):
            return None
        return self._hip_builder._get_package_name_and_build_path(schema)[0]

    def compile_hip(self, schema: OpContract) -> Path:
        """Builds a HIP kernel's library where :class:`HipBuilder` on the target loads it; its path."""
        from aklr.core.jit import hip_extension

        if schema.kernel is None or not self._hip_builder.can_build(schema):
            raise ValueError(f"{schema.name} is not a hip kernel")
        if not DeviceTarget.matches_target(self.target, schema.kernel.targets):
            targets = ", ".join(map(str, schema.kernel.targets))
            raise ValueError(f"{schema.name} is for {targets}, not {self.target}")
        package, build_path = self._hip_builder._get_package_name_and_build_path(schema)
        sources = {source.path: source.content for source in schema.kernel.sources}
        return hip_extension.load_library(package, sources, build_path, self.target.arch)

    def aiter_modules(
        self, schemas: Iterable[OpContract], *, ranks_of: Callable[[OpContract], int] | None = None
    ) -> list[str]:
        """The aiter jit modules the Baselines of ``schemas`` build at their first calls (each Baseline's
        ``aot_modules`` at its ranks, heaviest first), each once: by the earliest place a Baseline names it.
        ``ranks_of`` a schema; by default the ranks of its first workload's Point."""
        rank: dict[str, int] = {}
        for schema in schemas:
            if ranks_of is None:
                ranks = schema.ranks_at(schema.point(schema.workloads[0].axes))
            else:
                ranks = ranks_of(schema)
            for index, module in enumerate(schema.baseline.aot_modules(schema, ranks)):
                rank[module] = min(index, rank.get(module, index))
        return sorted(rank, key=rank.__getitem__)

    def aot_commands(self, schema: OpContract, axes: Mapping[str, int], ranks: int) -> list[tuple[str, ...]]:
        """The commands that compile ahead what the Baseline of ``schema`` calls at its workload of var ``axes``
        on ``ranks`` (its ``aot_commands``); none for most."""
        return [tuple(command) for command in schema.baseline.aot_commands(schema, axes, ranks)]

    def compile_aiter_module(self, name: str) -> Path:
        """Builds aiter's jit module ``name`` as its first call would, with aiter's own build arguments
        (``jit/optCompilerConfig.json``), unless aiter's jit dir has it; the library's path, ``RuntimeError`` if
        the build leaves none. aiter builds for the archs ``GPU_ARCHS`` names, fixed at its import:
        ``ValueError``, before importing aiter, unless that is the target's."""
        if os.environ.get("GPU_ARCHS") != self.target.arch:
            raise ValueError(f"GPU_ARCHS is {os.environ.get('GPU_ARCHS')}, not {self.target.arch}")
        from aiter.jit import core

        library = Path(core.get_user_jit_dir(), f"{name}{core.JIT_LIB_EXT}")
        if library.is_file():
            return library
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
        return library

    def compile_runtime_helpers(self) -> tuple[list[Path], dict[str, str]]:
        """Compiles what the GPU's bench builds before its first kernel: AKLR's kernel tracer, Triton's HIP
        utilities, tvm_ffi's torch addon for ROCm (when tvm_ffi is installed) and the L2 flush kernel of
        ``aklr.core.utils.testing``, the last into Triton's cache by :meth:`triton_compile_context`. The
        libraries built, and the steps that failed with why."""
        built: list[Path] = []
        failed: dict[str, str] = {}

        def flush_l2_cache() -> None:
            testing = importlib.import_module("aklr.core.utils.testing")
            with self.triton_compile_context():
                testing.flush_l2_cache()

        def hip_utilities() -> None:
            from triton import knobs
            from triton.backends.amd.driver import HIPUtils

            try:
                HIPUtils()
            except RuntimeError:
                # Triton compiles hip_utils into its cache, then loads it, which asks the HIP runtime (by
                # hipGetProcAddress) for a GPU: only a compile that left no library failed.
                if not list(Path(knobs.cache.dir).glob("*/hip_utils*.so")):
                    raise

        steps: dict[str, Callable[[], object]] = {
            "kernel tracer": lambda: built.append(
                Path(importlib.import_module("aklr.core.utils.testing").kernel_tracer().__file__)
            ),
            "Triton's HIP utilities": hip_utilities,
            "flush_l2_cache": flush_l2_cache,
        }
        if importlib.util.find_spec("tvm_ffi") is not None:
            steps["tvm_ffi's ROCm addon"] = lambda: built.append(tvm_ffi_rocm_addon())
        for name, step in steps.items():
            try:
                step()
            except Exception as error:
                failed[name] = message(error)
        return built, failed

    def compile_batch(
        self,
        tasks: Iterable[CompileTask],
        *,
        cache_dirs: Mapping[str, Path] | None = None,
        workers: int | None = None,
        timeout_secs: float = 1800.0,
        budget_secs: float | None = None,
        scratch: Path | None = None,
    ) -> CompileReport:
        """Runs each task (the first of a key), heaviest first, ``workers`` slots at once (by default from the
        CPUs and memory), each in a process of its own stopped after ``timeout_secs``, none started once
        ``budget_secs`` have passed. A task of :data:`HEAVY_ACTIONS` holds half the slots, any other one; each
        gets the CPUs, and build jobs within the memory, of its slots. aiter's first import runs alone first. ``cache_dirs`` maps a cache of
        :data:`artifacts.CACHES` to the directory the environment names for it (by default each set variable of
        :data:`CACHE_VARIABLES`): what a task files or reads there is what it compiled or reused."""
        started = time.monotonic()
        if cache_dirs is None:
            cache_dirs = {
                cache: Path(os.environ[name]) for cache, name in CACHE_VARIABLES.items() if name in os.environ
            }
        roots = {cache: Path(directory).absolute() for cache, directory in cache_dirs.items()}
        cpus, memory = available_resources()
        workers = workers or default_workers(cpus, memory)
        heavy_slots = max(1, workers // 2)
        unique: dict[str, CompileTask] = {}
        for task in tasks:
            unique.setdefault(task.key, task)
        ordered = sorted(unique.values(), key=lambda task: task.cost, reverse=True)
        outcomes: list[CompileOutcome] = []
        with ExitStack() as stack:
            if scratch is None:
                scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="aot-")))
            scratch.mkdir(parents=True, exist_ok=True)
            compiling = stack.enter_context(AsyncCompile(workers, budget_secs=budget_secs))
            replay_env = None
            if ordered and importlib.util.find_spec("aiter") is not None:
                core = CompileTask(AITER_CORE, "aiter_core")
                outcome, record = self._run(compiling, core, scratch, roots, dict(os.environ), timeout_secs)
                outcomes.append(outcome)
                replay_env = record.get("replay_env")
            futures = []
            for task in ordered:
                task_slots = heavy_slots if task.action in HEAVY_ACTIONS else 1
                task_cpus = max(1, cpus * task_slots // workers)
                task_memory = memory * task_slots // workers
                task_jobs = max(1, min(task_cpus, task_memory // MEMORY_PER_COMPILE_JOB))
                environment = self._environment(task.action, replay_env, task_cpus, task_jobs)
                futures.append(
                    compiling.submit(
                        task.key,
                        self._run,
                        compiling,
                        task,
                        scratch,
                        roots,
                        environment,
                        timeout_secs,
                        slots=task_slots,
                    )
                )
            outcomes += [future.result()[0] for future in futures]
        return CompileReport(tuple(outcomes), workers, cpus, memory, round(time.monotonic() - started, 1))

    def _environment(
        self, action: str, replay_env: Mapping[str, Any] | None, threads: int, jobs: int
    ) -> dict[str, str]:
        """The environment a task's process starts with: a replay's or an aiter command's is aiter's
        ``replay_env`` for the target, with the CPUs it may use."""
        env = dict(os.environ)
        if action in ("replay", "runtime_helpers", "command") and replay_env is not None:
            env = {name: value for name, value in env.items() if name not in replay_env["unset"]}
            env |= replay_env["set"]
        if action in ("replay", "runtime_helpers"):
            env |= {"OMP_NUM_THREADS": str(threads), "CU_NUM": str(self.cu_num)}
        if action in ("aiter_module", "command"):
            env["AITER_MAX_JOBS"] = str(jobs)
        if action == "hip":
            env["MAX_JOBS"] = str(jobs)
        return env

    def _run(
        self,
        compiling: AsyncCompile,
        task: CompileTask,
        scratch: Path,
        roots: Mapping[str, Path],
        env: Mapping[str, str],
        timeout_secs: float,
    ) -> tuple[CompileOutcome, dict[str, Any]]:
        """Runs ``task`` in a worker process of its own; its outcome and the worker's record."""
        name = hashlib.sha256(task.key.encode()).hexdigest()[:16]
        request, result = scratch / f"{name}.request", scratch / f"{name}.json"
        try:
            request.write_bytes(pickle.dumps((self.target, task.action, task.payload, dict(roots))))
        except Exception as error:
            reason = f"the task could not be handed to a worker: {message(error)}"
            return CompileOutcome(task.key, task.action, "failed", reason, task.covers), {}
        argv = [sys.executable, "-c", WORKER, str(request), str(result)]
        process = compiling.run_subprocess(
            task.key, argv, env=env, log_path=scratch / f"{name}.log", timeout_secs=timeout_secs
        )
        try:
            record = json.loads(result.read_text())
        except (OSError, ValueError):
            record = {}
        return outcome_of(task, process, record), record


def outcome_of(task: CompileTask, process: ProcessResult, record: Mapping[str, Any]) -> CompileOutcome:
    """The outcome of ``task`` whose worker ended in ``process`` and wrote ``record`` (empty if none)."""
    done = {
        "key": task.key,
        "action": task.action,
        "covers": task.covers,
        "elapsed_secs": process.elapsed_secs,
        "written": record.get("written", 0),
        "reused": record.get("reused", 0),
        "calls": record.get("calls", 0),
        "fallbacks": tuple(record.get("fallbacks", ())),
    }
    tail = " ".join(process.log_tail.split())[-1500:]
    if process.not_started:
        return CompileOutcome(status="not_started", reason=process.error or "", **done)
    if process.timed_out:
        return CompileOutcome(
            status="timed_out", reason=f"stopped after {process.elapsed_secs} s: {tail}", **done
        )
    if process.error is not None:
        return CompileOutcome(status="failed", reason=f"the worker did not start: {process.error}", **done)
    if process.returncode != 0 or "written" not in record:
        reason = f"the worker ended with exit {process.returncode}: {tail}"
        return CompileOutcome(status="failed", reason=reason, **done)
    if record.get("error"):
        return CompileOutcome(status="failed", reason=record["error"], **done)
    fallbacks = "; ".join(done["fallbacks"])
    if done["written"]:
        reason = f"left to the GPU: {fallbacks}" if fallbacks else ""
        return CompileOutcome(status="compiled", reason=reason, **done)
    if done["reused"]:
        reason = f"left to the GPU: {fallbacks}" if fallbacks else ""
        return CompileOutcome(status="cached", reason=reason, **done)
    reason = fallbacks or (
        "it returned but filed or reused no compiled artifact in the caches: the GPU compiles at its first call"
    )
    return CompileOutcome(status="fallback", reason=reason, **done)


def message(error: BaseException) -> str:
    return f"{type(error).__name__}: {' '.join(str(error).split())[:300]}"


def _noop(*args: Any, **kwargs: Any) -> None:
    return None


def _no_launcher(src: Any, metadata: Any) -> Callable[..., None]:
    return _noop


def _compile_only_benchmark(
    fn: Callable[[], object], quantiles: Sequence[float] | None = None, **_: Any
) -> Any:
    """Runs ``fn`` once, compiling the config it launches, and times every config the same: no timing
    taken on a CPU stands for the GPU's."""
    fn()
    return [1.0] * len(quantiles) if quantiles else 1.0


def _compile_only_driver(compiler: Compiler) -> Any:
    """Triton's HIP driver for ``compiler``'s target that loads no binary and launches nothing."""
    import torch
    from triton.backends.amd.driver import HIPDriver
    from triton.backends.compiler import GPUTarget

    class CompileOnlyUtils:
        def get_device_properties(self, device: int) -> dict[str, Any]:
            return {
                "max_shared_mem": compiler.shared_memory,
                "multiprocessor_count": compiler.cu_num,
                "warpSize": compiler.warp_size,
                "arch": compiler.target.arch,
            }

        def load_binary(self, name: str, kernel: bytes, shared: int, device: int) -> tuple[Any, ...]:
            # no module handle: CompiledKernel's finalizer has nothing to unload
            return (None, None, 0, 0, 1024)

    class CompileOnlyHIPDriver(HIPDriver):
        def __init__(self) -> None:
            self.utils = CompileOnlyUtils()
            self.launcher_cls = _no_launcher

        def get_current_target(self) -> GPUTarget:
            return GPUTarget("hip", compiler.target.arch, compiler.warp_size)

        def get_current_device(self) -> int:
            return 0

        def get_current_stream(self, device: int | None = None) -> int:
            return 0

        def get_active_torch_device(self) -> torch.device:
            return torch.device("cuda", 0)

        def get_benchmarker(self) -> Callable[..., Any]:
            return _compile_only_benchmark

    return CompileOnlyHIPDriver()


def tvm_ffi_rocm_addon() -> Path:
    """Builds, unless its cache holds it, the torch addon tvm_ffi loads on a ROCm GPU; its path."""
    import torch

    major, minor = torch.__version__.split(".")[:2]
    name = f"libtorch_c_dlpack_addon_torch{major}{minor}-rocm.so"
    cache = Path(os.environ.get("TVM_FFI_CACHE_DIR", "~/.cache/tvm-ffi")).expanduser()
    if not (cache / name).exists():
        script = "tvm_ffi.utils._build_optional_torch_c_dlpack"
        build = ["--output-dir", str(cache), "--libname", name, "--build-with-rocm"]
        environment = os.environ | {"TVM_FFI_DISABLE_TORCH_C_DLPACK": "1"}
        subprocess.run([sys.executable, "-m", script, *build], env=environment, check=True)
    return cache / name


class _CacheFiles:
    """An audit hook (PEP 578) noting each file under the caches' ``roots`` this process places (``open`` to
    write, ``os.replace``/``os.rename``, ``os.link``) or opens to read: what it compiled and what it reused."""

    def __init__(self, roots: Mapping[str, Path]) -> None:
        self.roots = {cache: f"{os.path.abspath(root)}{os.sep}" for cache, root in roots.items()}
        self.written: set[str] = set()
        self.read: set[str] = set()

    def __call__(self, event: str, args: tuple[Any, ...]) -> None:
        if event in ("os.rename", "os.link"):
            self.note(args[1], self.written)
        elif event == "open" and isinstance(args[0], str | bytes | os.PathLike):
            mode, flags = args[1], args[2]
            if isinstance(mode, str):
                writes = any(letter in mode for letter in "wax+")
            else:
                writes = isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR))
            self.note(args[0], self.written if writes else self.read)

    def note(self, path: Any, into: set[str]) -> None:
        if isinstance(path, str | bytes | os.PathLike):
            text = os.path.abspath(os.fsdecode(path))
            if any(text.startswith(root) for root in self.roots.values()):
                into.add(text)

    def packed(self, text: str, addon: str | None) -> bool:
        """Whether ``text`` is a regular file an artifact of its cache packs."""
        if os.path.islink(text) or not os.path.isfile(text):
            return False
        cache, root = max(
            (item for item in self.roots.items() if text.startswith(item[1])), key=lambda item: len(item[1])
        )
        return artifacts.kept(cache, tuple(text[len(root) :].split(os.sep)), addon)

    def artifacts(self, explicit: Iterable[Path], started_ns: int) -> tuple[set[str], set[str]]:
        """The files compiled and reused: those noted that an artifact packs, and the ``explicit`` files a
        compiler outside this process built, compiled if changed since ``started_ns``, else reused."""
        addon = artifacts.rocm_addon()
        written = {text for text in self.written if self.packed(text, addon)}
        reused = {text for text in self.read if self.packed(text, addon)}
        for path in explicit:
            text = os.path.abspath(path)
            if os.path.isfile(text):
                (written if os.stat(text).st_mtime_ns >= started_ns else reused).add(text)
        return written, reused - written


def _perform(
    compiler: Compiler, action: str, payload: Any, roots: Mapping[str, Path]
) -> tuple[dict, list[Path]]:
    """Does ``action`` on ``payload`` in this process: its record and the files compilers outside it built."""
    if action == "aiter_module":
        return {}, [compiler.compile_aiter_module(payload)]
    if action == "hip":
        return {}, [compiler.compile_hip(payload)]
    if action == "command":
        return {}, _run_command(payload, roots)
    if action == "replay":
        record = payload(compiler)
        return {"calls": int(record.get("calls", 0)), "fallbacks": list(record.get("fallbacks", ()))}, []
    if action == "runtime_helpers":
        built, failed = compiler.compile_runtime_helpers()
        return {"fallbacks": [f"{step}: {why}" for step, why in failed.items()]}, built
    return _aiter_core(compiler)


def _run_command(argv: Sequence[str], roots: Mapping[str, Path]) -> list[Path]:
    """Runs an ahead-of-time command with a FlyDSL runtime cache of its own, then links what it filed into the
    FlyDSL runtime cache of ``roots``, a file already there kept: those files."""
    root = roots.get("flydsl-runtime")
    if root is None:
        raise ValueError("a command files FlyDSL kernels: name the flydsl-runtime cache")
    root.mkdir(parents=True, exist_ok=True)
    placed = []
    with tempfile.TemporaryDirectory(prefix=".aot-command-", dir=root.parent) as own:
        subprocess.run(list(argv), env=os.environ | {"FLYDSL_RUNTIME_CACHE_DIR": own}, check=True)
        for path in sorted(Path(own).rglob("*")):
            if path.is_symlink() or not path.is_file() or path.name.startswith(".") or path.suffix == ".lock":
                continue
            final = root / path.relative_to(own)
            final.parent.mkdir(parents=True, exist_ok=True)
            # os.link's audit event comes before the link: only a file this call places is noted as written
            if not final.exists():
                with contextlib.suppress(FileExistsError):
                    os.link(path, final)
            placed.append(final)
    return placed


def _aiter_core(compiler: Compiler) -> tuple[dict, list[Path]]:
    """aiter's first import, which builds module_aiter_core into an empty jit dir, and the changes aiter's
    ``replay_env`` for the target makes to this environment."""
    importlib.import_module("aiter")
    from aiter.jit import core

    libraries = sorted(Path(core.get_user_jit_dir()).glob("module_aiter_core*.so"))
    try:
        from aiter.aot.flydsl.common import replay_env

        importlib.import_module("aiter.aot.flydsl.dry_run")
    except ImportError as error:
        return {"fallbacks": [f"this aiter has no FlyDSL AOT dry run: {message(error)}"]}, libraries
    env = replay_env(compiler.target.arch)
    changes = {
        "set": {name: value for name, value in env.items() if os.environ.get(name) != value},
        "unset": sorted(set(os.environ) - set(env)),
    }
    return {"replay_env": changes}, libraries


def _worker_main() -> None:
    """A task's process: ``sys.argv[1]`` its pickled request, ``sys.argv[2]`` the JSON record it writes."""
    request, result = map(Path, sys.argv[1:3])
    target, action, payload, roots = pickle.loads(request.read_bytes())
    compiler = Compiler(target)
    files = _CacheFiles(roots)
    sys.addaudithook(files)
    started = time.time_ns()
    record: dict[str, Any] = {"calls": 0, "fallbacks": [], "error": None}
    explicit: list[Path] = []
    try:
        done, explicit = _perform(compiler, action, payload, roots)
        record |= done
    except Exception as error:
        record["error"] = f"{message(error)}\n{''.join(traceback.format_exception(error))[-1500:]}"
    written, reused = files.artifacts(explicit, started)
    record["fallbacks"] = list(dict.fromkeys(record["fallbacks"]))[:REASONS_KEPT]
    record |= {"written": len(written), "reused": len(reused)}
    partial = result.with_name(f".{result.name}.partial")
    partial.write_text(json.dumps(record, default=str))
    partial.replace(result)
