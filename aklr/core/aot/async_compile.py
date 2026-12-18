# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import contextlib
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
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Condition, Lock, get_ident
from typing import IO, Any, Self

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


class _Worker:
    """One isolated interpreter for consecutive jobs with the same backend and environment."""

    def __init__(self, backend: str, env: Mapping[str, str]) -> None:
        self.backend = backend
        self.env = env
        self.channel, child = Pipe()
        self.log = tempfile.TemporaryFile()
        self.jobs = 0
        with child:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "from aklr.core.aot.async_compile import _serve; _serve()",
                    str(child.fileno()),
                ],
                env=env,
                pass_fds=(child.fileno(),),
                start_new_session=True,
                stdout=self.log,
                stderr=subprocess.STDOUT,
            )

    def close(self) -> None:
        self.channel.close()
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait()
        self.log.close()

    def run(self, key: str, request: Path, limit: float) -> ProcessResult:
        self.jobs += 1
        start = time.monotonic()
        begin = self.log.tell()
        code = None
        timed_out = False
        try:
            self.channel.send_bytes(os.fsencode(request))
            if self.channel.poll(limit):
                self.channel.recv_bytes()
                code = 0
            else:
                timed_out = True
        except (EOFError, OSError):
            try:
                code = self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                code = -signal.SIGKILL
        tail = os.pread(self.log.fileno(), 2000, max(begin, self.log.tell() - 2000))
        return ProcessResult(
            key,
            code,
            round(time.monotonic() - start, 1),
            timed_out=timed_out,
            log_tail=tail.decode(errors="replace"),
        )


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
        self._interpreters: dict[tuple[int, bool], _Worker] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        with self._lock:
            self._closed = True
        self._pool.shutdown()
        for worker in self._interpreters.values():
            worker.close()

    def _execute(
        self, task: CompileTask, request: Path, env: Mapping[str, str], limit: float, *, checking: bool
    ) -> ProcessResult:
        if self.deadline is not None:
            limit = min(limit, self.deadline - time.monotonic())
        if limit <= 0:
            return ProcessResult(task.key, None, 0.0, not_started=True, error="the time budget ran out first")
        # Each submitting thread owns its workers. A run-only check must never
        # observe the in-memory cache of the compiler that produced its artifact.
        slot = (get_ident(), checking)
        worker = self._interpreters.get(slot)
        if worker is not None and (worker.backend != task.backend or worker.env != env):
            self._interpreters.pop(slot).close()
            worker = None
        if worker is None:
            worker = self._interpreters[slot] = _Worker(task.backend, env)
        result = worker.run(task.key, request, limit)
        if result.returncode != 0 or worker.jobs >= 32:
            self._interpreters.pop(slot).close()
        return result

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
    first: dict[tuple[str, str | int], CompileTask] = {}
    for item in tasks:
        task = item if isinstance(item, CompileTask) else item.task()
        if isinstance(task, CompileOutcome):
            results.append(task)
            continue
        if task.identify is not None:
            first[task.backend, len(first)] = task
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
        environments = {}
        prepared = set()
        for backend in dict.fromkeys(task.backend for task in ordered):
            prepare = AOTBackend.resolve(backend).preparation()
            if prepare is None or (prepare.backend, prepare.key) in prepared:
                continue
            prepared.add((prepare.backend, prepare.key))
            outcome, extra = _run(target, compiling, prepare, scratch, dict(os.environ), timeout_secs)
            results.append(outcome)
            environments.update(extra.get("environments", {}))

        def submit(task: CompileTask, identity: Hashable, *, identify: bool = False) -> Future:
            slots = heavy_slots if task.heavy else 1
            env = _environment(environments.get(task.backend), jobs_per_worker, slots)
            return compiling.submit(
                (task.backend, identity),
                _run,
                target,
                compiling,
                task,
                scratch,
                env,
                timeout_secs,
                identify=identify,
                slots=slots,
            )

        submitted = [
            (task, submit(task, index if task.identify else task.key, identify=task.identify is not None))
            for index, task in enumerate(ordered)
        ]
        discovered = []
        for task, future in submitted:
            outcome, evidence = future.result()
            if evidence.get("specializations"):
                discovered.append((task, outcome, evidence["specializations"]))
            else:
                results.append(outcome)

        # Prefer complete calls as representatives. One call may require several
        # specializations, so retain its whole key set for the run-only check.
        owners: dict[tuple[str, str], Future] = {}
        pending = []
        for task, outcome, groups in sorted(discovered, key=lambda row: bool(row[1].fallbacks)):
            selection = {}
            keys = set()
            for index, group in groups:
                missing = [key for key in group if (task.backend, key) not in owners and key not in keys]
                if missing:
                    selection[index] = tuple(group)
                keys.update(group)
            if selection:
                build = replace(task, run=partial(task.run, selection=selection), identify=None)
                future = submit(build, tuple(sorted(keys)))
                for key in keys:
                    owners.setdefault((task.backend, key), future)
            dependencies = dict.fromkeys(owners[task.backend, key] for key in sorted(keys))
            pending.append((outcome, dependencies, len(keys), future if selection else None))
        for outcome, dependencies, count, owned in pending:
            build = owned.result()[0] if owned else None
            results.append(_combined(outcome, [f.result()[0] for f in dependencies], count, build))
    return tuple(results)


def _combined(
    scan: CompileOutcome, built: list[CompileOutcome], count: int, owned: CompileOutcome | None
) -> CompileOutcome:
    dependencies = [scan, *built]
    errors = tuple(dict.fromkeys(error for item in dependencies for error in item.fallbacks))
    reasons = dict.fromkeys(item.reason for item in dependencies if item.reason)
    priority = ("failed", "timed_out", "not_started", "fallback", "skipped", "compiled", "cached", "verified")
    statuses = {item.status for item in dependencies}
    status = next(s for s in priority if s in statuses)
    return replace(
        scan,
        status=status,
        calls=count,
        reused=count if status == "verified" else 0,
        written=owned.written if owned else 0,
        build_calls=owned.build_calls if owned else 0,
        fallbacks=errors[:20],
        reason="; ".join(reasons),
        elapsed_secs=round(scan.elapsed_secs + (owned.elapsed_secs if owned else 0), 1),
    )


def _environment(
    settings: Mapping[str, Any] | None, jobs_per_worker: int | None, slots: int
) -> dict[str, str]:
    env = dict(os.environ)
    if settings is not None:
        env = {name: value for name, value in env.items() if name not in settings["unset"]}
        env |= settings["set"]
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
    *,
    identify: bool = False,
) -> tuple[CompileOutcome, dict[str, Any]]:
    directory = Path(tempfile.mkdtemp(dir=scratch))
    request, result_file = directory / "task.request", directory / "task.json"
    try:
        request.write_bytes(
            pickle.dumps((target, AOTBackend.resolve(task.backend), task.identify if identify else task.run))
        )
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

    def execute(
        environment: Mapping[str, str], limit: float, *, checking: bool = False
    ) -> tuple[CompileOutcome, dict[str, Any]]:
        result_file.unlink(missing_ok=True)
        if task.reusable:
            process = compiling._execute(task, request, environment, limit, checking=checking)
        else:
            process = compiling.run_subprocess(
                task.key, argv, env=environment, log_path=directory / "worker.log", timeout_secs=limit
            )
        try:
            record = json.loads(result_file.read_text())
        except (OSError, ValueError):
            record = {}
        return _results_of(task, process, record), record.get("extra", {})

    started = time.monotonic()
    result, extra = execute(env, timeout_secs)
    if identify or result.status != "requested":
        return result, extra

    def replay(**settings: str) -> tuple[CompileOutcome, dict[str, Any]]:
        remaining = max(0.0, timeout_secs - (time.monotonic() - started))
        return execute({**env, **settings}, remaining, checking=True)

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
    _work(*map(Path, sys.argv[1:3]))


def _serve() -> None:
    with Connection(int(sys.argv[1])) as channel:
        while True:
            try:
                request = Path(os.fsdecode(channel.recv_bytes()))
            except EOFError:
                return
            _work(request, request.with_suffix(".json"))
            channel.send_bytes(b"")


def _work(request: Path, result_file: Path) -> None:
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
