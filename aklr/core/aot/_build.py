# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from aklr.core.aot._toolchain import Toolchain
from aklr.core.platform.device import DeviceTarget

__all__ = ["Outcome", "Unit", "build"]

_REASON_LINES: Final = 20
UNSUPPORTED: Final = 3  # the exit code of a unit that raised NeedsGpu


@dataclass(frozen=True)
class Unit:
    """What one process compiles: ``run`` calls the kernels, and pickles into that process."""

    name: str
    language: str
    run: Callable[[], None]


@dataclass(frozen=True)
class Outcome:
    name: str
    status: Literal["built", "unsupported", "failed"]
    reason: str = ""
    seconds: float = 0.0


def build(
    units: Sequence[Unit], target: DeviceTarget, root: Path, *, workers: int, timeout: float
) -> Iterator[Outcome]:
    """Compile ``units`` for ``target`` into the caches under ``root``, each in a process of its own that
    may run for ``timeout`` seconds, ``workers`` at a time; the outcomes as they come."""
    for unit in units:
        Toolchain.resolve(unit.language)
    environment = os.environ | Toolchain.cache_env(root) | {"OMP_NUM_THREADS": "1"}

    def compile_unit(unit: Unit) -> Outcome:
        started = time.monotonic()
        try:
            done = subprocess.run(
                [sys.executable, "-m", "aklr.core.aot"],
                input=pickle.dumps((target, unit)),
                env=environment,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Outcome(unit.name, "failed", f"ran for {timeout:g} s", timeout)
        seconds = time.monotonic() - started
        if done.returncode == 0:
            return Outcome(unit.name, "built", seconds=seconds)
        lines = done.stderr.decode(errors="replace").strip().splitlines()
        reason = "\n".join(lines[-_REASON_LINES:]) or f"exited with {done.returncode}"
        status = "unsupported" if done.returncode == UNSUPPORTED else "failed"
        return Outcome(unit.name, status, reason, seconds)

    with ThreadPoolExecutor(workers) as pool:
        for done in as_completed([pool.submit(compile_unit, unit) for unit in units]):
            yield done.result()
