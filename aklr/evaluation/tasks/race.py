# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import dataclasses
import functools
import json
import re
import sys
import tempfile
import threading
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from aklr.core.kernel import Kernel, TaskResult, build
from aklr.core.operator import DistOperator, FixedValue, Operator
from aklr.evaluation.processes import TIMEOUT_S
from aklr.evaluation.tasks.base import Task, input_groups
from aklr.evaluation.tasks.waitcheck import CACHES, write_flydsl_code_objects


@dataclasses.dataclass
class _Emulator:
    """A process whose GPU is emulated, and the directory its reports and all it compiles go to."""

    session: Any  # rocjitsu.Session
    directory: tempfile.TemporaryDirectory[str]

    @property
    def reports(self) -> str:
        file = Path(self.directory.name) / "race.log"
        return file.read_text(errors="replace") if file.exists() else ""

    @property
    def compiled(self) -> Path:
        """Where all it compiles goes, apart from the reports, which name the code of libraries too."""
        return Path(self.directory.name) / "compiled"


class RaceTask(Task):
    """Runs the kernel on a GPU that rocjitsu emulates on the CPU, and fails it if its threads race.

    For example, this fails, as a thread may read what another has not written yet:

        shared[threadIdx.x] = x;
        y = shared[255 - threadIdx.x];  // needs __syncthreads() before it

    A race in a library the kernel calls, such as torch.matmul's, does not fail it. Two writes that race
    are not found.
    """

    name = "race"
    needs_gpu = False

    def __init__(self) -> None:
        self._of_thread = threading.local()  # a process runs one call at a time: each thread has its own

    def run(self, kernel: Kernel, operator: type[Operator], seeds: list[int]) -> list[TaskResult]:
        passed, reason = self._check_kernel(kernel, operator, seeds)
        return [TaskResult(task=self.name, passed=passed, metrics={}, reason=reason)] * len(kernel.workloads)

    def _check_kernel(
        self, kernel: Kernel, operator: type[Operator], seeds: list[int]
    ) -> tuple[bool | None, str | None]:
        try:
            import rocjitsu  # on use: the other tasks do without it

            presets = [name for name in rocjitsu.config.names() if name.startswith(f"{kernel.arch}_")]
        except (ImportError, FileNotFoundError) as e:
            return None, f"not checked: {e}; scripts/install_rocjitsu.sh installs rocjitsu"
        if not presets:
            return None, f"not checked: rocjitsu cannot emulate {kernel.arch}"
        call_kernel: Callable[[], None] = functools.partial(_call_kernel, kernel, operator, seeds)
        mode = "local"
        if issubclass(operator, DistOperator):
            ranks = kernel.workloads[0].axes["ranks"]  # the runner gives the workloads of one number of ranks
            assert isinstance(ranks, FixedValue)  # DistOperator.workload_from_json sees to it
            call_kernel = functools.partial(_call_on_ranks, ranks.size, call_kernel)
            mode = "daemon"  # one emulator for all the processes
        emulators = self._of_thread.__dict__
        # an emulator keeps the env it started with: one per env
        key = f"{kernel.arch} {mode} {sorted(kernel.env.items())}"
        error = None
        before = 0
        try:
            if key not in emulators:
                # the plain GPU: its variants sort after it
                emulators[key] = _start(presets[0], mode, kernel.env)
            before = len(emulators[key].reports)
            emulators[key].session.run(call_kernel, timeout=TIMEOUT_S)
        except (TimeoutError, rocjitsu.RemoteError, rocjitsu.WorkerError) as e:  # it raised, or died
            error = str(e).strip().rpartition("\n")[2]
        if key not in emulators:  # it did not start
            return None, f"not checked: {error}"
        emulator = emulators[key]
        if error is not None:
            emulators.pop(key).session.close()
        return read_reports(emulator.reports[before:], emulator.compiled, error)


def _start(preset: str, mode: str, env: dict[str, str]) -> _Emulator:
    import rocjitsu

    directory = tempfile.TemporaryDirectory()
    config = json.loads(Path(getattr(rocjitsu.config, preset)).read_text())
    config |= {
        "wait_checking": "on",  # which the plugin needs
        "plugins": {"race": {}},
        "require_all_plugins": True,  # without it, a plugin that does not load is left out
        "sinks": {"types": ["file"], "dir": directory.name},
    }
    environment = env | {
        "PYTHONPATH": ":".join(filter(None, sys.path)),  # the operators' modules
        "HSA_ENABLE_SDMA": "0",  # copies by the emulated copy engine take ten times as long
        "HSA_ENABLE_IPC_MODE_LEGACY": "1",  # the way to share memory between ranks that the emulator has
    }
    emulator = _Emulator(None, directory)
    environment |= {cache: str(emulator.compiled / cache) for cache in CACHES}
    emulator.session = rocjitsu.Session(
        config, mode=mode, env=environment, capture_output=True, startup_timeout=300
    )
    weakref.finalize(emulator, emulator.session.close)  # with its thread, before its directory goes
    return emulator


def _call_on_ranks(ranks: int, call_kernel: Callable[[], None]) -> None:
    """In the emulated process: call_kernel() in a process a rank, all on its GPU."""
    with tempfile.TemporaryDirectory() as directory:
        torch.multiprocessing.spawn(_on_rank, (ranks, f"file://{directory}/group", call_kernel), ranks)


def _on_rank(rank: int, ranks: int, meet_at: str, call_kernel: Callable[[], None]) -> None:
    # not nccl, which does not run in the emulator
    torch.distributed.init_process_group("gloo", init_method=meet_at, rank=rank, world_size=ranks)
    call_kernel()
    torch.distributed.barrier()  # until every rank is done with the memory of the others


def _call_kernel(kernel: Kernel, operator: type[Operator], seeds: list[int]) -> None:
    """In the emulated process: calls the kernel on its inputs."""
    with torch.no_grad():
        with torch.device("cuda", 0):
            function = build(kernel)
        for workload in kernel.workloads:
            with torch.device("cpu"):  # emulating what makes them takes longer than emulating the kernel
                groups = input_groups(operator, workload, seeds)
            for group in groups:
                inputs = on_device(group, torch.device("cuda", 0))
                with torch.device("cuda", 0):
                    function(**inputs)
                torch.cuda.synchronize()
                del inputs
        torch.cuda.empty_cache()  # the process stays for the next kernel


def on_device(group: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Copies the group's tensors to device, keeping their strides, shared storage and attributes."""
    storages: dict[int, torch.UntypedStorage] = {}

    def moved(value: Any) -> Any:
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
            return value
        storage = value.untyped_storage()
        if storage.data_ptr() not in storages:
            flat = torch.empty(0, dtype=torch.uint8, device="cpu").set_(storage)  # type: ignore[call-overload]  # torch's stub lacks it
            pinned = flat.pin_memory() if device.type == "cuda" else flat  # copied faster
            storages[storage.data_ptr()] = pinned.to(device, copy=True).untyped_storage()
        there = torch.empty(0, dtype=value.dtype, device=device)
        there.set_(storages[storage.data_ptr()], value.storage_offset(), value.shape, value.stride())
        there.__dict__.update(value.__dict__)
        return there

    return {name: moved(value) for name, value in group.items()}


def read_reports(reports: str, compiled: Path, error: str | None) -> tuple[bool | None, str | None]:
    """Whether the kernel's own code has no race, None where it did not run to its end, and why.

    compiled is the directory of what its process compiled, error why it did not end.
    """
    own: list[tuple[str, str]] = []
    others: list[tuple[str, str]] = []
    of_library: dict[str, bool] = {}
    # rocjitsu only writes text: a line that names the kernel and its symbol, then one that says what raced
    for name, symbol, what in re.findall(r"^RACE kernel=(.*?) symbol=(\S+) .*\n(.*)$", reports, re.MULTILINE):
        if symbol not in of_library:
            of_library[symbol] = _is_of_library(symbol, compiled)
        (others if of_library[symbol] else own).append((name, what))
    if own:
        more = f"; and {len(own) - 3} more" if len(own) > 3 else ""
        return False, "; ".join(f"{name}: {what}" for name, what in own[:3]) + more
    if error is not None:
        return None, f"not checked: {error}"
    if others:
        names = sorted({name[:60] for name, _ in others})
        return True, f"races in code the kernel calls, not its own: {', '.join(names[:3])}"
    return True, None


def _is_of_library(symbol: str, compiled: Path) -> bool:
    """Whether no file in compiled has the symbol, as for Tensile's code that torch.matmul runs.

    False where that cannot be told, so that the race counts as the kernel's.
    """
    if symbol == "?":
        return False
    try:
        write_flydsl_code_objects(compiled / "FLYDSL_RUNTIME_CACHE_DIR")
    except ValueError:
        return False
    return not any(symbol.encode() in file.read_bytes() for file in compiled.rglob("*") if file.is_file())
