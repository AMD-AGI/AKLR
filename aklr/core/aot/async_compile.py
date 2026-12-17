# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections import deque
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from threading import Condition, Lock
from typing import IO, Any, Self

from aklr.core.aot._backends import AiterBackend, FlyDSLBackend, HipBackend
from aklr.core.aot.compilation import AOTBackend, CompileOutcome, CompileRequest, CompileTask
from aklr.core.platform.device import DeviceTarget

__all__ = ["compile", "AsyncCompile", "ProcessResult"]


@dataclass(frozen=True)
class ProcessResult:
    key: Hashable
    returncode: int | None
    elapsed_secs: float
    timed_out: bool = False
    not_started: bool = False
    log_tail: str = ""
    error: str | None = None


class AsyncCompile:
    def __init__(self, workers: int | None = None, *, budget_secs: float | None = None) -> None:
        self.workers = 1 if workers is None else workers
        self.deadline = None if budget_secs is None else time.monotonic() + budget_secs
        self._pool = ThreadPoolExecutor(max_workers=self.workers)
        self._futures: dict[Hashable, Future[Any]] = {}
        self._lock = Lock()
        self._slots_freed = Condition(self._lock)
        self._used_slots = 0
        self._waiters: deque[object] = deque()
        self._closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        with self._lock:
            self._closed = True
        self._pool.shutdown()

    def submit(
        self, key: Hashable, fn: Callable[..., Any], /, *args: Any, slots: int = 1, **kwargs: Any
    ) -> Future[Any]:
        need = min(max(1, slots), self.workers)
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncCompile is closed")
            if key not in self._futures:
                ticket = object()
                self._futures[key] = self._pool.submit(self._run_holding, ticket, need, fn, args, kwargs)
                self._waiters.append(ticket)

                def discard_cancelled(future: Future[Any]) -> None:
                    if future.cancelled():
                        with self._slots_freed:
                            self._waiters.remove(ticket)
                            self._slots_freed.notify_all()

                self._futures[key].add_done_callback(discard_cancelled)
            return self._futures[key]

    def _run_holding(
        self, ticket: object, need: int, fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        with self._slots_freed:
            try:
                while self._waiters[0] is not ticket or self._used_slots + need > self.workers:
                    self._slots_freed.wait()
                self._used_slots += need
            finally:
                self._waiters.remove(ticket)
                self._slots_freed.notify_all()
        try:
            return fn(*args, **kwargs)
        finally:
            with self._slots_freed:
                self._used_slots -= need
                self._slots_freed.notify_all()

    def run_subprocess(
        self,
        key: Hashable,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        log_path: Path | None = None,
        timeout_secs: float | None = None,
    ) -> ProcessResult:
        started = time.monotonic()
        remaining = timeout_secs
        if self.deadline is not None:
            if started >= self.deadline:
                return ProcessResult(key, None, 0.0, not_started=True, error="the time budget ran out first")
            left = self.deadline - started
            remaining = left if remaining is None else min(remaining, left)
        with log_file(log_path) as log:
            try:
                process = subprocess.Popen(
                    list(argv),
                    env=None if env is None else dict(env),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except OSError as error:
                elapsed = round(time.monotonic() - started, 1)
                return ProcessResult(key, None, elapsed, error=f"{type(error).__name__}: {error}")
            timed_out = False
            try:
                returncode: int | None = process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                timed_out, returncode = True, None
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            size = log.seek(0, os.SEEK_END)
            log.seek(max(0, size - 2000))
            tail = log.read().decode(errors="replace")
        elapsed = round(time.monotonic() - started, 1)
        return ProcessResult(key, returncode, elapsed, timed_out=timed_out, log_tail=tail)

    def wait(self) -> list[Any]:
        with self._lock:
            futures = list(self._futures.values())
        wait(futures)
        return [future.result() for future in futures]


@contextlib.contextmanager
def log_file(path: Path | None) -> Iterator[IO[bytes]]:
    stream: IO[bytes]
    if path is None:
        stream = tempfile.TemporaryFile()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("w+b")
    with stream:
        yield stream


def compile(
    tasks: Iterable[CompileTask | CompileRequest],
    *,
    target: DeviceTarget,
    workers: int | None = None,
    timeout_secs: float = 1800.0,
    budget_secs: float | None = None,
    scratch: Path | None = None,
    jobs_per_worker: int | None = None,
) -> tuple[CompileOutcome, ...]:
    AOTBackend.check_target(target)
    results: list[CompileOutcome] = []
    first: dict[tuple[str, str], CompileTask] = {}
    for item in tasks:
        task = _task_of(item) if isinstance(item, CompileRequest) else item
        if isinstance(task, CompileOutcome):
            results.append(task)
            continue
        owner = first.setdefault((task.backend, task.key), task)
        first[task.backend, task.key] = replace(
            owner, covers=tuple(dict.fromkeys(owner.covers + task.covers))
        )
    ordered = sorted(first.values(), key=lambda task: (task.heavy, task.cost), reverse=True)
    with ExitStack() as stack:
        if scratch is not None:
            scratch.mkdir(parents=True, exist_ok=True)
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="aot-", dir=scratch)))
        compiling = stack.enter_context(AsyncCompile(workers, budget_secs=budget_secs))
        heavy_slots = max(1, compiling.workers // 2)
        replay_env = None
        if core_task := AiterBackend.preparation(ordered):
            core_results, extra = _run(target, compiling, core_task, scratch, dict(os.environ), timeout_secs)
            results.append(core_results)
            replay_env = extra.get("replay_env")
        for task in ordered:
            task_slots = heavy_slots if task.heavy else 1
            env = _environment(task, replay_env, jobs_per_worker, task_slots)
            compiling.submit(
                (task.backend, task.key),
                _run,
                target,
                compiling,
                task,
                scratch,
                env,
                timeout_secs,
                slots=task_slots,
            )
        for task_results, _ in compiling.wait():
            results.append(task_results)
    return tuple(results)


def _task_of(request: CompileRequest) -> CompileTask | CompileOutcome:
    covers = request.covers or (request.key,)
    kernel = None if request.schema is None else request.schema.kernel
    language = "unknown" if kernel is None else kernel.language
    if request.ranks > 1:
        reason = (
            f"{request.ranks} ranks: the dry run replays one process, so these calls compile at their first call"
            " on the GPU"
        )
        return CompileOutcome(request.key, language, "fallback", request.role, reason, covers)
    if request.schema is None or language == "flydsl":
        run = partial(FlyDSLBackend.replay, calls=request.calls, key=request.key, role=request.role)
        return CompileTask(request.key, "flydsl", run, request.role, request.cost, covers=covers)
    if kernel is None:
        return CompileOutcome(
            request.key, language, "skipped", request.role, "the schema has no kernel", covers
        )
    if language == "hsaco":
        return CompileOutcome(request.key, language, "cached", request.role, "embedded HSACO", covers)
    if language == "hip" and (package := HipBackend.package(request.schema)):
        run = partial(HipBackend.compile, schema=request.schema, role=request.role)
        return CompileTask(package, "hip", run, request.role, request.cost, covers=covers)
    reason = f"{language} compiles at its first call on the GPU, unless static extraction compiled it already"
    return CompileOutcome(request.key, language, "fallback", request.role, reason, covers)


def _environment(
    task: CompileTask, replay_env: Mapping[str, Any] | None, jobs_per_worker: int | None, slots: int
) -> dict[str, str]:
    env = dict(os.environ)
    if task.backend == "flydsl" and replay_env is not None:
        env = {name: value for name, value in env.items() if name not in replay_env["unset"]}
        env |= replay_env["set"]
    if jobs_per_worker is not None:
        env.setdefault("OMP_NUM_THREADS", str(jobs_per_worker))
        env.setdefault("MAX_JOBS", str(jobs_per_worker * slots))
        env.setdefault("AITER_MAX_JOBS", env["MAX_JOBS"])
    return env


def _run(
    target: DeviceTarget,
    compiling: AsyncCompile,
    task: CompileTask,
    scratch: Path,
    env: Mapping[str, str],
    timeout_secs: float,
) -> tuple[CompileOutcome, dict[str, Any]]:
    name = hashlib.sha256(f"{task.backend}:{task.key}".encode()).hexdigest()
    request, result_file = scratch / f"{name}.request", scratch / f"{name}.json"
    try:
        request.write_bytes(pickle.dumps((target, AOTBackend.resolve(task.backend), task.run)))
    except Exception as error:
        reason = f"the task could not be handed to a worker: {error}"
        return CompileOutcome(
            task.key, task.backend, "failed", role=task.role, reason=reason, covers=task.covers
        ), {}
    argv = [
        sys.executable,
        "-c",
        "from aklr.core.aot.async_compile import _worker_main; _worker_main()",
        str(request),
        str(result_file),
    ]

    def execute(environment: Mapping[str, str], limit: float) -> tuple[CompileOutcome, dict[str, Any]]:
        result_file.unlink(missing_ok=True)
        process = compiling.run_subprocess(
            task.key, argv, env=environment, log_path=scratch / f"{name}.log", timeout_secs=limit
        )
        try:
            record = json.loads(result_file.read_text())
        except (OSError, ValueError):
            record = {}
        return _results_of(task, process, record), record.get("extra", {})

    started = time.monotonic()
    result, extra = execute(env, timeout_secs)
    if result.status != "requested":
        return result, extra

    def replay(**settings: str) -> tuple[CompileOutcome, dict[str, Any]]:
        remaining = max(0.0, timeout_secs - (time.monotonic() - started))
        return execute({**env, **settings}, remaining)

    checked = AOTBackend.resolve(task.backend).verify(result, extra, replay)
    return replace(checked, elapsed_secs=round(time.monotonic() - started, 1)), {}


def _results_of(task: CompileTask, process: ProcessResult, record: Mapping[str, Any]) -> CompileOutcome:
    tail = " ".join(process.log_tail.split())[-1500:]
    result = CompileOutcome(
        task.key, task.backend, "failed", task.role, covers=task.covers, elapsed_secs=process.elapsed_secs
    )
    if process.not_started:
        return replace(result, status="not_started", reason=process.error or "")
    if process.timed_out:
        return replace(result, status="timed_out", reason=f"stopped after {process.elapsed_secs} s: {tail}")
    if process.error is not None:
        return replace(result, reason=f"the worker did not start: {process.error}")
    if record.get("error"):
        return replace(result, reason=record["error"])
    if process.returncode != 0 or "result" not in record:
        return replace(result, reason=f"the worker ended with exit {process.returncode}: {tail}")
    item = CompileOutcome(**record["result"])
    return replace(
        item,
        key=task.key,
        role=item.role or task.role,
        covers=tuple(item.covers or task.covers),
        fallbacks=tuple(item.fallbacks[:20]),
        elapsed_secs=process.elapsed_secs,
    )


def _worker_main() -> None:
    request, result_file = map(Path, sys.argv[1:3])
    target, backend_type, run = pickle.loads(request.read_bytes())
    backend = backend_type(target)
    record: dict[str, Any] = {}
    try:
        result = run(backend)
        record["extra"] = backend.extra
        record["result"] = asdict(result)
    except Exception:
        record["error"] = traceback.format_exc()[-1500:]
    partial = result_file.with_name(f".{result_file.name}.partial")
    partial.write_text(json.dumps(record))
    partial.replace(result_file)
