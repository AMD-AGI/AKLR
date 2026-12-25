# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compiles kernels ahead of time into artifacts, which build loads in place of compiling. It needs no GPU."""

import json
import os
import shutil
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import torch
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensorMode,
)

from aklr.core.kernel import Kernel
from aklr.core.kernel.build import BUILDERS, DslBuilder, artifact_path, write_sources
from aklr.core.logger import logger
from aklr.core.operator import DistOperator, FixedValue, Operator, RangeValue, Workload
from aklr.core.platform.device import Arch
from aklr.core.platform.versions import toolchain, unsatisfied_requirements

MAX_SIZES = 64  # of a range compiled at every size


def build_artifacts(
    kernels: list[tuple[Kernel, type[Operator]]], arch: Arch, out: Path, workers: int = 8
) -> int:
    """Compiles the kernels, each with its operator, that are for the arch and can be compiled ahead into out,
    in place of what it holds for the arch. Returns how many codes. Raises where one fails: out then holds
    nothing that is used for the arch, as its manifest is written last.
    """
    codes: dict[Path, list[tuple[Kernel, type[Operator]]]] = {}  # the kernels of each code, by artifact_path
    for kernel, operator in kernels:
        by_calling = isinstance(BUILDERS[kernel.language], DslBuilder)
        if kernel.arch != arch or (by_calling and issubclass(operator, DistOperator)):
            continue
        missed = unsatisfied_requirements(operator.requires) + unsatisfied_requirements(kernel.requires)
        if missed:
            logger.warning("kernel %s is not compiled ahead: %s", kernel.id, "; ".join(missed))
            continue
        codes.setdefault(artifact_path(kernel), []).append((kernel, operator))
    if (out / arch).exists():
        shutil.rmtree(out / arch)
    (out / arch).mkdir(parents=True)
    pool = ProcessPoolExecutor(workers, get_context("spawn"))
    try:
        compiling = {pool.submit(_compile, of_code, out / path): of_code for path, of_code in codes.items()}
        for compiled in as_completed(compiling):
            try:
                compiled.result()
            except Exception as error:
                error.add_note(f"compiling {', '.join(kernel.id for kernel, _ in compiling[compiled])}")
                raise
    finally:
        pool.shutdown(cancel_futures=True)  # begins no other, waits for those begun
    (out / arch / "manifest.json").write_text(json.dumps(toolchain(), indent=2) + "\n")
    return len(codes)


def _compile(kernels: list[tuple[Kernel, type[Operator]]], directory: Path) -> None:
    """In a process of the pool: compiles one code, that of the kernels, into directory."""
    kernel, _ = kernels[0]
    _set_target(kernel, directory / "cache")
    write_sources(kernel.sources, directory)
    builder = BUILDERS[kernel.language]
    builder.compile(kernel, directory)
    entry = builder.load(kernel, directory)  # raises here, not in serving, where it cannot be loaded
    if not isinstance(builder, DslBuilder):
        return
    without_data = FakeTensorMode()  # an entry that reads a tensor's values raises, where it would take any
    for kernel, operator in kernels:
        for workload in kernel.workloads:
            for part in (workload, *_each_size(workload, operator)):
                for inputs in operator.inputs_from_workload(part, seed=0):
                    call = {
                        name: without_data.from_tensor(value) if isinstance(value, torch.Tensor) else value
                        for name, value in inputs.items()
                    }
                    try:
                        with without_data:
                            entry(**call)
                    except (DataDependentOutputException, DynamicOutputShapeException) as error:
                        # these cannot be passed on to the process that waits
                        raise RuntimeError(f"{kernel.entry} reads a tensor's values: {error}") from error
    if not any(directory.glob("cache/*/*")):
        raise RuntimeError(f"{kernel.entry} compiles nothing")


def _each_size(workload: Workload, operator: type[Operator]) -> Iterator[Workload]:
    """The workload at each size of its range, where it has one of MAX_SIZES or fewer and is otherwise fixed
    in full: its test inputs are of some sizes only, and a kernel may be compiled another way for each.
    """
    ranges = {name: value for name, value in workload.axes.items() if isinstance(value, RangeValue)}
    if len(ranges) == 1:
        ((name, value),) = ranges.items()
        if value.max - value.min < MAX_SIZES:
            for size in range(value.min, value.max + 1):
                sized = replace(workload, axes=workload.axes | {name: FixedValue(size=size)}, traces=[])
                if operator.is_fixed(sized):
                    yield sized


def _set_target(kernel: Kernel, cache: Path) -> None:
    """Has the kernel's language compile for its arch, launch nothing, and keep what it compiles in cache."""
    os.environ |= {
        "TRITON_CACHE_DIR": str(cache),
        "TRITON_STORE_BINARY_ONLY": "1",
        "FLYDSL_RUNTIME_CACHE_DIR": str(cache),
        "FLYDSL_GPU_ARCH": kernel.arch,
        "COMPILE_ONLY": "1",  # FlyDSL's own: compile, launch nothing
    }
    os.environ.pop("ARCH", None)  # some versions of FlyDSL prefer it to FLYDSL_GPU_ARCH
    if kernel.language == "triton":
        _set_triton_driver(kernel.arch)


def _set_triton_driver(arch: str) -> None:
    """Gives Triton a driver for the arch that needs no GPU: what a kernel launches is compiled as it is when
    serving, and neither loaded nor launched.
    """
    from triton.backends.amd.driver import HIPDriver
    from triton.backends.compiler import GPUTarget
    from triton.runtime.driver import driver

    class NoGPU:
        """In place of HIPUtils, which loads the HIP runtime."""

        def get_device_properties(self, device: int) -> dict[str, int]:
            return {"max_shared_mem": sys.maxsize}

        def load_binary(self, *binary: Any) -> tuple[None, None, int, int, int]:
            return None, None, 0, 0, sys.maxsize  # module, function, registers, spills, most threads

    class CompilingDriver(HIPDriver):
        def __init__(self) -> None:
            self.utils = NoGPU()
            self.launcher_cls = lambda source, metadata: lambda *launch: None

        def get_current_target(self) -> GPUTarget:
            return GPUTarget("hip", str(arch), 64)

        def get_current_device(self) -> int:
            return 0

        def get_current_stream(self, device: int) -> int:
            return 0

    driver.set_active(CompilingDriver())
