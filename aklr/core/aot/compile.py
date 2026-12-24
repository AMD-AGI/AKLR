# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compiles kernels ahead of time into artifacts, which build loads in place of compiling. It needs no GPU."""

import json
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

from aklr.core.kernel import Kernel
from aklr.core.kernel.build import BUILDERS, artifact_path, write_sources
from aklr.core.kernel.files import read_kernel
from aklr.core.kernel.kernel import PRECOMPILED_LANGUAGES
from aklr.core.logger import logger
from aklr.core.platform.device import Arch
from aklr.core.platform.versions import toolchain, unsatisfied_requirements

WORKER_BYTES = 4 * 2**30  # the memory a compiling process is taken to need


def build_artifacts(files: list[Path], arch: Arch, out: Path, workers: int | None = None) -> int:
    """Compiles the kernels in files that are for the arch and can be compiled ahead into out, in place of
    what it holds for the arch. Returns how many codes. Raises where one fails: out then holds nothing that
    is used for the arch, as its manifest is written last.
    """
    codes: dict[Path, list[Path]] = {}  # the files of each code, by its artifact_path
    for file in files:
        kernel, operator = read_kernel(file)
        if kernel.arch != arch or (kernel.language in PRECOMPILED_LANGUAGES and not kernel.precompile):
            continue
        missed = unsatisfied_requirements(operator.requires) + unsatisfied_requirements(kernel.requires)
        if missed:
            logger.warning("kernel %s is not compiled ahead: %s", kernel.id, "; ".join(missed))
            continue
        codes.setdefault(artifact_path(kernel), []).append(file)
    shutil.rmtree(out / arch, ignore_errors=True)
    # a process per code: torch names the second hip library it compiles of one code in a process otherwise
    with ProcessPoolExecutor(
        workers or _default_workers(), get_context("spawn"), max_tasks_per_child=1
    ) as pool:
        compiling = {pool.submit(_compile, of_code, out / path): of_code for path, of_code in codes.items()}
        for compiled in as_completed(compiling):
            try:
                compiled.result()
            except Exception as error:
                pool.shutdown(cancel_futures=True)  # begins no other, waits for those begun
                error.add_note(f"compiling {', '.join(map(str, compiling[compiled]))}")
                raise
    manifest = out / arch / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"toolchain": toolchain()}, indent=2) + "\n")
    return len(codes)


def _compile(files: list[Path], directory: Path) -> None:
    """In a process of the pool: compiles one code, that of the kernels in files, into directory."""
    for file in files:
        kernel, operator = read_kernel(file)
        _set_target(kernel, directory / "cache")
        if not directory.exists():
            write_sources(kernel.sources, directory)
        builder = BUILDERS[kernel.language]
        builder.compile(kernel, directory)
        if kernel.precompile is None:
            builder.load(kernel, directory)  # raises here, not in serving, where it cannot be loaded
            continue
        precompile = builder.load(replace(kernel, entry=kernel.precompile), directory)
        for workload in kernel.workloads:
            for inputs in operator.inputs_from_workload(workload, seed=0):
                precompile(**inputs)
        if not any(directory.glob("cache/*/*.hsaco")) and not any(directory.glob("cache/*/*.pkl")):
            raise RuntimeError(f"{kernel.precompile} compiles nothing")


def _set_target(kernel: Kernel, cache: Path) -> None:
    """Has the kernel's language compile for its arch, launch nothing, and keep what it compiles in cache."""
    os.environ |= {
        "TRITON_CACHE_DIR": str(cache),
        "TRITON_STORE_BINARY_ONLY": "1",
        "FLYDSL_RUNTIME_CACHE_DIR": str(cache),
        "FLYDSL_GPU_ARCH": kernel.arch,
        "COMPILE_ONLY": "1",  # else FlyDSL launches what is given addresses in place of tensors
    }
    os.environ.pop("ARCH", None)  # some versions of FlyDSL prefer it to FLYDSL_GPU_ARCH
    if kernel.language == "triton":
        _set_triton_driver(kernel.arch)


def _set_triton_driver(arch: str) -> None:
    """Gives Triton a driver that names the arch, where its own asks the GPU."""
    import torch
    from triton.backends.amd.driver import HIPDriver
    from triton.backends.compiler import GPUTarget
    from triton.runtime.driver import driver

    class CompilingDriver(HIPDriver):
        def __init__(self) -> None:
            """Not HIPDriver's, which loads the HIP runtime."""

        def get_current_target(self) -> GPUTarget:
            return GPUTarget("hip", str(arch), 64)

        def get_current_device(self) -> int:
            return 0

        def get_current_stream(self, device: int) -> int:
            return 0

        def get_active_torch_device(self) -> torch.device:
            return torch.device("cpu")

    driver.set_active(CompilingDriver())


def _default_workers() -> int:
    """As many as there are CPUs for this process and memory for, at least 1."""
    memory = int(re.findall(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[0]) * 1024
    # a container's limit, by cgroup v2 and v1
    for limit in Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        if limit.exists() and (text := limit.read_text().strip()) != "max":
            memory = min(memory, int(text))
    return max(1, min(len(os.sched_getaffinity(0)), memory // WORKER_BYTES))
