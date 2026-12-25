# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import dataclasses
import functools
import json
import re
import shutil
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from aklr.core.kernel import Kernel, TaskResult, build
from aklr.core.operator import DistOperator, FixedValue, Operator
from aklr.evaluation.processes import TIMEOUT_S
from aklr.evaluation.tasks.base import Task, input_groups
from aklr.evaluation.tasks.waitcheck import CACHES, write_flydsl_code_objects

TOOL = "rocjitsu"  # ROCm's emulator of a GPU, which scripts/install_rocjitsu.sh installs with its Python API
CONFIGS = {"gfx942": "gfx942_cdna3", "gfx950": "gfx950_mi350x"}  # the emulator's name of a GPU of each arch
# a report's first line names the kernel and its symbol in the compiled code, its second says what raced
RACE = re.compile(r"^RACE kernel=(.*?) symbol=(\S+) .*\n(.*)$", re.MULTILINE)
ERROR = re.compile(r"^Traceback .*\n(?:\s.*\n)*(\S.*)$", re.MULTILINE)  # Python's; the first line it says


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
    """The kernel called on each group of inputs in a process whose GPU is emulated on the CPU, where every
    access to a workgroup's shared memory and to registers is watched: two threads' accesses to the same
    bytes with nothing that orders them are a race, as is an access that does not wait for an earlier one.
    The result is the kernel's, the same on every workload. What could not be checked is neither passed nor
    failed, and the reason says why. A race in code that the kernel calls and is not its own, as
    torch.matmul's, does not fail it, and the reason tells of it.

    The process stays for the next kernel, unless this one did not end well: starting one takes seconds. The
    inputs are made on the CPU, as emulating what makes them takes longer than emulating the kernel.

    A kernel of several GPUs is called on as many ranks, which share the one GPU the emulator can watch.
    Where the GPU has no room for every rank's workgroups at once, those that wait for the rest never end,
    and the kernel is not checked.

    Only the code the inputs reach is seen. Two writes that race are not reported: the emulator cannot tell
    those of one value, which do no harm, from the others.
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
        except ImportError:
            rocjitsu = None
        if rocjitsu is None or shutil.which(TOOL) is None:
            return (
                None,
                f"not checked: no {TOOL} on PATH and in Python; scripts/install_rocjitsu.sh installs it",
            )
        call_kernel: Callable[[], None] = functools.partial(_call_kernel, kernel, operator, seeds)
        mode = "local"
        if issubclass(operator, DistOperator):
            ranks = kernel.workloads[0].axes["ranks"]  # the runner gives the workloads of one number of ranks
            assert isinstance(ranks, FixedValue)  # DistOperator.workload_from_json sees to it
            call_kernel = functools.partial(_call_on_ranks, ranks.size, call_kernel)
            mode = "daemon"  # one emulator for all the processes
        emulators = self._of_thread.__dict__
        key = f"{kernel.arch} {mode}"
        error = None
        before = 0
        try:
            if key not in emulators:
                emulators[key] = _start(kernel.arch, mode)
            before = len(emulators[key].reports)
            emulators[key].session.run(call_kernel, timeout=TIMEOUT_S)
        except TimeoutError:
            error = f"not done in {TIMEOUT_S} s"
        except rocjitsu.RemoteError as e:  # what the kernel raised
            error = (ERROR.findall(e.remote_traceback) or [str(e)])[-1]
        except rocjitsu.WorkerError as e:  # the process died
            error = " ... ".join(dict.fromkeys(str(e).strip().splitlines()[i] for i in (0, -1)))
        if key not in emulators:  # it did not start
            return None, f"not checked: {error}"
        emulator = emulators[key]
        if error is not None:
            emulators.pop(key).session.close()
        return read_reports(emulator.reports[before:], emulator.compiled, error)


def _start(arch: str, mode: str) -> _Emulator:
    import rocjitsu

    directory = tempfile.TemporaryDirectory()
    config = json.loads(Path(getattr(rocjitsu.config, CONFIGS[arch])).read_text())
    config |= {
        "wait_checking": "on",  # which the plugin needs
        "plugins": {"race": {}},
        "require_all_plugins": True,  # without it, a plugin that does not load is left out
        "sinks": {"types": ["file"], "dir": directory.name},
    }
    environment = {
        "PYTHONPATH": ":".join(filter(None, sys.path)),  # the operators' modules
        "HSA_ENABLE_SDMA": "0",  # copies by the emulated copy engine take ten times as long
        "HSA_ENABLE_IPC_MODE_LEGACY": "1",  # the way to share memory between ranks that the emulator has
    }
    emulator = _Emulator(None, directory)
    environment |= {cache: str(emulator.compiled / cache) for cache in CACHES}
    emulator.session = rocjitsu.Session(
        config, mode=mode, env=environment, capture_output=True, startup_timeout=300
    )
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
            with torch.device("cpu"):
                groups = input_groups(operator, workload, seeds)
            for group in groups:
                inputs = on_device(group, torch.device("cuda", 0))
                with torch.device("cuda", 0):
                    function(**inputs)
                torch.cuda.synchronize()
                del inputs
        torch.cuda.empty_cache()  # the process stays for the next kernel


def on_device(group: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """The group with its tensors on device as they were made: each one's strides and offset, the storage
    tensors share, their marks. One that is on a GPU already stays.
    """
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
    """Whether the kernel ran to its end with no race reported in its own code, None where it did not, and
    the reason. compiled is the directory of what its process compiled, error why it did not end.
    """
    own: list[tuple[str, str]] = []
    others: list[tuple[str, str]] = []
    of_library: dict[str, bool] = {}
    for name, symbol, what in RACE.findall(reports):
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
    """Whether the code of this symbol came compiled, as Tensile's that torch.matmul runs: it is in none of
    the files in compiled. False where that cannot be told: the emulator did not find the symbol, or the code
    of a version FlyDSL compiled cannot be read.
    """
    if symbol == "?":
        return False
    try:
        write_flydsl_code_objects(compiled / "FLYDSL_RUNTIME_CACHE_DIR")
    except ValueError:
        return False
    return not any(symbol.encode() in file.read_bytes() for file in compiled.rglob("*") if file.is_file())
