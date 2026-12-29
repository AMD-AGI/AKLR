# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import re
import threading
from pathlib import Path

from aklr.core.kernel import Kernel, TaskResult
from aklr.core.operator import DistOperator, Operator
from aklr.evaluation import emulator
from aklr.evaluation.tasks.base import Task
from aklr.evaluation.tasks.waitcheck import write_flydsl_code_objects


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
        emulators = self._of_thread.__dict__
        distributed = issubclass(operator, DistOperator)
        key = f"{kernel.arch} {distributed}"
        if key not in emulators:
            try:
                emulators[key] = emulator.start(kernel.arch, distributed, plugins={"race": {}})
            except emulator.EmulatorError as e:
                return None, f"not checked: {e}"
        emulated = emulators[key]
        before = len(emulated.reports)
        error = emulated.call(kernel, operator, seeds)
        if error is not None:
            del emulators[key]  # it is closed
        return read_reports(emulated.reports[before:], emulated.compiled, error)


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
