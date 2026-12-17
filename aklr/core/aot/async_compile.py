# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One bounded pool of compile work, as PyTorch Inductor's ``AsyncCompile`` keeps one: work submitted by key
runs once, its Future shared by every submission of the key, holding as many of the pool's slots as it asks; a
compile in a process of its own runs in a session of its own, is killed with its whole process group past its
timeout, and starts only while the pool's time budget lasts; ``wait`` waits for all of it and raises the first
failure."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import tempfile
import time
from collections import deque
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Lock
from typing import IO, Any, Self

__all__ = ["AsyncCompile", "ProcessResult", "available_resources", "default_workers"]

CPUS_PER_WORKER = 8
MEMORY_PER_WORKER = 16 * 2**30
LOG_TAIL = 2000


@dataclass(frozen=True)
class ProcessResult:
    """How a compile in a process of its own ended: its exit status (None if it never started or was killed),
    whether its timeout or the budget stopped it, the end of its output, and why it did not start."""

    key: Hashable
    returncode: int | None
    elapsed_secs: float
    timed_out: bool = False
    not_started: bool = False
    log_tail: str = ""
    error: str | None = None


def available_resources(
    cgroup: Path = Path("/sys/fs/cgroup"), meminfo: Path = Path("/proc/meminfo")
) -> tuple[int, int]:
    """The CPUs and bytes of memory this process may use: the tightest of its CPU affinity, the cgroup's (v2
    or v1) CPU quota and memory limit, and the memory available."""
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


def default_workers(cpus: int, memory: int) -> int:
    """Compiles at once: one for each 8 CPUs and 16 GiB, at least one."""
    return max(1, min(cpus // CPUS_PER_WORKER, memory // MEMORY_PER_WORKER))


class AsyncCompile:
    """``workers`` compiles at once (by default :func:`default_workers` of :func:`available_resources`); no
    process starts once ``budget_secs`` from now have passed."""

    def __init__(self, workers: int | None = None, *, budget_secs: float | None = None) -> None:
        self.workers = workers or default_workers(*available_resources())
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
        """``fn(*args, **kwargs)`` in the pool, in the order submitted, once it holds ``slots`` of the
        ``workers`` slots (1 to ``workers``), so a unit that runs several jobs counts for them; the Future of
        the first submission of ``key``, which runs once."""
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
        """``fn(*args, **kwargs)`` while holding ``need`` slots, given back however it ends."""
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
        """Runs ``argv`` in a session of its own with ``env`` (this process's by default), its output to
        ``log_path``, until it exits or ``timeout_secs`` (cut to what the budget leaves) pass; then kills its
        process group, whatever it left running."""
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
            log.seek(0)
            tail = log.read()[-LOG_TAIL:].decode(errors="replace")
        elapsed = round(time.monotonic() - started, 1)
        return ProcessResult(key, returncode, elapsed, timed_out=timed_out, log_tail=tail)

    def wait(self) -> list[Any]:
        """Waits for every unit submitted so far, returning their results in submission order and raising
        the first failure, if any."""
        with self._lock:
            futures = list(self._futures.values())
        wait(futures)
        return [future.result() for future in futures]


@contextlib.contextmanager
def log_file(path: Path | None) -> Iterator[IO[bytes]]:
    """``path`` opened to write and read back, else a temporary file."""
    stream: IO[bytes]
    if path is None:
        stream = tempfile.TemporaryFile()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("w+b")
    with stream:
        yield stream
