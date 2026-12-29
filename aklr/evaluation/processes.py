# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import multiprocessing
import os
import queue
import socket
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection, wait
from typing import Any, TypeVar

from aklr.core.platform.env import environment_set

T = TypeVar("T")
R = TypeVar("R")

# a call: a kernel's every workload going through a task. One stuck would keep the evaluation waiting for ever
TIMEOUT_S = 1800
# held while os.environ is set to start processes: kernels start on several threads
_STARTING = threading.Lock()


def each_on_a_device(fn: Callable[[T, int], R], items: list[T], devices: list[int]) -> Iterator[R]:
    """fn(item, device) for each item, in the items' order, as many at once as there are devices, each
    with a device no other has meanwhile.
    """
    free: queue.Queue[int] = queue.Queue()
    for device in devices:
        free.put(device)

    def one(item: T) -> R:
        device = free.get()
        try:
            return fn(item, device)
        finally:
            free.put(device)

    if items:
        with ThreadPoolExecutor(len(devices)) as pool:
            yield from pool.map(one, items)


class Processes:
    """A new process on each of devices, its default device, which run the calls given them one after
    another until closed. distributed, they are one torch.distributed group, whose ranks are in the order
    of devices. start is called in each process before its first call; what it raises is that call's
    outcome.
    """

    def __init__(
        self,
        devices: list[int],
        distributed: bool,
        start: Callable[[], None] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        context = multiprocessing.get_context("spawn")
        port = None
        if distributed:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]  # a free one, for the group to meet at
        self._devices = devices
        self._distributed = distributed
        env = dict(env or {})
        self._processes = []  # (process, the connection to it), by rank
        with _STARTING, environment_set(env):  # spawn copies os.environ
            for rank, device in enumerate(devices):
                ours, theirs = context.Pipe()
                member = (rank, len(devices), port) if port is not None else None
                process = context.Process(target=_serve, args=(device, member, start, env, theirs))
                process.start()
                theirs.close()
                self._processes.append((process, ours))

    def call(self, fn: Callable[[], R], timeout: float = TIMEOUT_S) -> list[R] | Exception:
        """fn() in every process at once: what each returned, in the order of devices. An exception where
        one raises or dies, or they are not all done in timeout seconds; they are then good for nothing
        more. fn and the values must pickle, and no value holds a tensor: a tensor is fetched from its
        process, which may be gone by then.
        """
        try:
            for _, connection in self._processes:
                connection.send(fn)
        except OSError as e:  # one died since the call before
            return RuntimeError(f"a process is gone: {e}")
        deadline = time.monotonic() + timeout
        waiting = {connection: rank for rank, (_, connection) in enumerate(self._processes)}
        values: dict[int, Any] = {}
        while waiting:
            ready = wait(list(waiting), timeout=max(0.0, deadline - time.monotonic()))
            if not ready:
                late = (
                    f"ranks {sorted(waiting.values())} were" if self._distributed else f"{self._name(0)} was"
                )
                return TimeoutError(f"{late} not done in {timeout} s")
            for connection in [connection for connection in waiting if connection in ready]:
                rank = waiting.pop(connection)
                try:
                    failed, value = connection.recv()
                except (EOFError, OSError):  # it died before sending
                    process = self._processes[rank][0]
                    process.join()
                    return RuntimeError(f"{self._name(rank)} died, exit code {process.exitcode}")
                if failed:
                    return RuntimeError(f"rank {rank}: {value}" if self._distributed else value)
                values[rank] = value
        return [values[rank] for rank in range(len(self._processes))]

    def close(self) -> None:
        """Kills them, rank 0 last: the others of a group meet at it, and complain when it is gone."""
        for process, connection in reversed(self._processes):
            connection.close()
            process.kill()
            process.join()

    def _name(self, rank: int) -> str:
        if self._distributed:
            return f"the process of rank {rank}"
        return f"the process on device {self._devices[rank]}"


def _serve(
    device: int,
    member: tuple[int, int, int] | None,
    start: Callable[[], None] | None,
    env: dict[str, str],
    connection: Connection,
) -> None:
    """In a process: each call received is run and what it returned sent back, or what it raised, as text:
    not every exception pickles. It ends when killed, or when the evaluation is gone. member is its rank,
    how many ranks there are and the port they meet at; env what it must find set.
    """
    import torch

    torch.cuda.set_device(device)
    with torch.device("cuda", device), torch.no_grad():
        try:
            unset = {name: value for name, value in env.items() if os.environ.get(name) != value}
            if unset:
                raise RuntimeError(f"the process was started without {unset} set")
            if member is not None:
                rank, size, port = member
                torch.distributed.init_process_group(
                    "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=size
                )
            if start is not None:
                start()
        except Exception as e:  # noqa: BLE001 - sent on as the outcome of the first call
            connection.send((True, f"{type(e).__name__}: {e}"))
            return
        while True:
            try:
                fn = connection.recv()
            except EOFError:
                return
            try:
                connection.send((False, fn()))
            except Exception as e:  # noqa: BLE001 - whatever a call raises is sent on
                connection.send((True, f"{type(e).__name__}: {e}"))
