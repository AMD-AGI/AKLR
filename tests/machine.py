# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a test asks of the machine it runs on: GPUs, a compiler for hip, an assembler, processes on GPUs."""

import functools
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils import cpp_extension

from aklr.core.platform.versions import version
from aklr.evaluation.processes import TIMEOUT_S, Processes


def needs_gpus(count: int) -> pytest.MarkDecorator:
    """A test so marked is skipped where there are fewer GPUs."""
    return pytest.mark.skipif(torch.cuda.device_count() < count, reason=f"needs {count} GPUs")


needs_triton = pytest.mark.skipif(
    version("triton") is None, reason="needs Triton, which compiles without a GPU"
)
needs_flydsl = pytest.mark.skipif(
    version("flydsl") is None, reason="needs FlyDSL, which compiles without a GPU"
)
needs_emulator = pytest.mark.skipif(
    not Path(cpp_extension.ROCM_HOME or "/opt/rocm", "bin", "mirage").is_file(),
    reason="needs mirage, of ROCm's SDK, which emulates a GPU",
)
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
needs_hip = pytest.mark.skipif(
    version("hip") is None, reason="needs hipcc and ninja, to compile a hip kernel"
)
needs_asm = pytest.mark.skipif(
    version("asm") is None, reason="needs ROCm's clang, ld.lld and llvm-readelf, to build an asm kernel"
)


def in_processes(
    fn: Callable[[Any], Any],
    item: Any,
    devices: list[int],
    timeout: float = TIMEOUT_S,
    distributed: bool = True,
) -> list[Any] | Exception:
    """fn(item) in a new process on each of devices at once, one torch.distributed group unless distributed
    is False: what each returned, or the exception that stands for them.
    """
    processes = Processes(devices, distributed)
    try:
        return processes.call(functools.partial(fn, item), timeout)
    finally:
        processes.close()
