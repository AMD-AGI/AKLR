# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import dataclasses
import functools
import json
import sys
import tempfile
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from aklr.core.kernel import Kernel
from aklr.core.kernel.build import BUILDERS, cache_directory
from aklr.core.operator import DistOperator, FixedValue, Operator
from aklr.evaluation.tasks.base import input_groups

TIMEOUT_S = 300  # a kernel that takes longer is stopped
# where aklr, Triton and FlyDSL are told to keep what they compile
CACHES = ("AKLR_KERNEL_CACHE_DIR", "TRITON_CACHE_DIR", "FLYDSL_RUNTIME_CACHE_DIR")


class EmulatorError(Exception):
    """No emulator started, and why."""


@dataclasses.dataclass
class Emulator:
    """A process whose GPU rocjitsu emulates on the CPU, and where its reports and all it compiles go."""

    session: Any  # rocjitsu.Session
    directory: tempfile.TemporaryDirectory[str]

    @property
    def reports(self) -> str:
        """What rocjitsu's plugin race found."""
        file = Path(self.directory.name) / "race.log"
        return file.read_text(errors="replace") if file.exists() else ""

    @property
    def compiled(self) -> Path:
        """Where all it compiles goes, apart from the reports, which name the code of libraries too."""
        return Path(self.directory.name) / "compiled"

    def call(self, kernel: Kernel, operator: type[Operator], seeds: list[int]) -> str | None:
        """Calls the kernel on its inputs. Returns why it did not end, and then the emulator is closed."""
        import rocjitsu

        call_kernel: Callable[[], None] = functools.partial(_call_kernel, kernel, operator, seeds)
        if issubclass(operator, DistOperator):
            ranks = kernel.workloads[0].axes["ranks"]  # the runner gives the workloads of one number of ranks
            assert isinstance(ranks, FixedValue)  # DistOperator.workload_from_json sees to it
            call_kernel = functools.partial(_call_on_ranks, ranks.size, call_kernel)
        try:
            self.session.run(call_kernel, timeout=TIMEOUT_S)
        except (TimeoutError, rocjitsu.RemoteError, rocjitsu.WorkerError) as e:  # it raised, or died
            self.session.close()
            return _last_line(e)
        return None


def start(arch: str, distributed: bool, plugins: dict[str, Any]) -> Emulator:
    """Starts an emulator of a GPU of arch, for the kernels of a DistOperator or for the others.

    Raises EmulatorError where it does not start.
    """
    try:
        import rocjitsu  # on use: the other tasks do without it

        presets = [name for name in rocjitsu.config.names() if name.startswith(f"{arch}_")]
    except (ImportError, FileNotFoundError) as e:
        raise EmulatorError(f"{e}; scripts/install_rocjitsu.sh installs rocjitsu") from e
    if not presets:
        raise EmulatorError(f"rocjitsu cannot emulate {arch}")
    directory = tempfile.TemporaryDirectory()
    config = json.loads(Path(getattr(rocjitsu.config, presets[0])).read_text())  # its variants sort after it
    config |= {
        "wait_checking": "on",  # which the plugin race needs
        "plugins": plugins,
        "require_all_plugins": True,  # without it, a plugin that does not load is left out
        "sinks": {"types": ["file"], "dir": directory.name},
    }
    environment = {
        "PYTHONPATH": ":".join(filter(None, sys.path)),  # the operators' modules
        "HSA_ENABLE_SDMA": "0",  # copies by the emulated copy engine take ten times as long
        "HSA_ENABLE_IPC_MODE_LEGACY": "1",  # the way to share memory between ranks that the emulator has
        "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1",  # or a kernel that dies leaves a file of gigabytes
    }
    emulator = Emulator(None, directory)
    environment |= {cache: str(emulator.compiled / cache) for cache in CACHES}
    try:
        emulator.session = rocjitsu.Session(
            config,
            mode="daemon" if distributed else "local",  # a daemon is one emulator for all the processes
            env=environment,
            capture_output=True,
            startup_timeout=300,
        )
    except (TimeoutError, rocjitsu.RemoteError, rocjitsu.WorkerError) as e:
        raise EmulatorError(_last_line(e)) from e
    weakref.finalize(emulator, emulator.session.close)  # with its thread, before its directory goes
    return emulator


def _last_line(error: Exception) -> str:
    return str(error).strip().rpartition("\n")[2]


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
    """In the emulated process: compiles the kernel, even one compiled ahead, and calls it on its inputs."""
    builder, directory = BUILDERS[kernel.language], cache_directory(kernel)
    with torch.no_grad():
        with torch.device("cuda", 0):
            builder.compile(kernel, directory)
            function = builder.load(kernel, directory)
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
