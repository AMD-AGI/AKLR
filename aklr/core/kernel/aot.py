# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compiles kernels ahead of time into artifacts, which build loads in place of compiling. It needs no GPU."""

import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import torch.distributed as dist
import torch.testing._internal.distributed.fake_pg  # noqa: F401 - registers the "fake" process group
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensorMode,
)

from aklr.core.kernel import Kernel
from aklr.core.kernel.build import BUILDERS, DslBuilder, artifact_path, cache_directory
from aklr.core.logger import logger
from aklr.core.operator import Operator, Workload
from aklr.core.platform.device import Arch
from aklr.core.platform.versions import toolchain, unsatisfied_requirements


def build_artifacts(
    kernels: list[tuple[Kernel, type[Operator]]], arch: Arch, out: Path, workers: int = 8
) -> int:
    """Compiles the kernels, each with its operator, that are for the arch and can be compiled ahead into out,
    in place of what it holds for the arch once all are compiled. Returns how many codes. Raises where one
    fails: out is then as it was.
    """
    codes: dict[Path, list[tuple[Kernel, type[Operator]]]] = {}  # the kernels of each code, by artifact_path
    for kernel, operator in kernels:
        if kernel.arch != arch:
            continue
        if isinstance(BUILDERS[kernel.language], DslBuilder) and not kernel.precompile:
            continue
        missed = unsatisfied_requirements(operator.requires) + unsatisfied_requirements(kernel.requires)
        if missed:
            logger.warning("kernel %s is not compiled ahead: %s", kernel.id, "; ".join(missed))
        else:
            codes.setdefault(artifact_path(kernel), []).append((kernel, operator))
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as temporary:
        built = Path(temporary)
        # a process a code: what one imports, as an operator its engine, may change what the next compiles
        pool = ProcessPoolExecutor(workers, get_context("spawn"), max_tasks_per_child=1)
        try:
            (built / arch).mkdir()
            compiling = {
                pool.submit(_compile, of_code, built / path): of_code for path, of_code in codes.items()
            }
            for compiled in as_completed(compiling):
                ids = ", ".join(kernel.id for kernel, _ in compiling[compiled])
                try:
                    seconds = compiled.result()
                except Exception as error:
                    error.add_note(f"compiling {ids}")
                    raise
                logger.info("kernels %s are compiled in %.1f s", ids, seconds)
            (built / arch / "manifest.json").write_text(json.dumps(toolchain(), indent=2) + "\n")
            if (out / arch).exists():
                (out / arch).rename(built / "replaced")  # deleted with built
            (built / arch).rename(out / arch)
        finally:
            pool.shutdown(cancel_futures=True)  # begins no other, waits for those begun
    return len(codes)


def _compile(kernels: list[tuple[Kernel, type[Operator]]], directory: Path) -> float:
    """In a process of the pool: compiles one code, that of the kernels, into directory. Returns seconds.
    It is compiled in its cache_directory, where what was compiled before is found, and copied from there.
    """
    started = time.monotonic()
    kernel, _ = kernels[0]
    cache = cache_directory(kernel)
    compiled = cache / "compiled" / kernel.arch  # the language's own cache
    _set_target(kernel, compiled)
    builder = BUILDERS[kernel.language]
    builder.compile(kernel, cache)
    for kernel, operator in kernels:
        if kernel.precompile is None:
            builder.load(kernel, cache)  # raises here, not in serving, where it cannot be loaded
            continue
        precompile = builder.load(replace(kernel, entry=kernel.precompile), cache)
        for workload in kernel.workloads:
            _compile_workload(precompile, operator, workload)
        if not any(compiled.glob("*/*")):
            raise RuntimeError(f"{kernel.precompile} compiles nothing")
    # not read by what loads the artifact
    unread = shutil.ignore_patterns("compiled", "__pycache__", "*.lock", "*.source", "__grp__*")
    # copyfile leaves the modes behind: FlyDSL's cache is its owner's alone, an artifact is for all users
    shutil.copytree(cache, directory, ignore=unread, copy_function=shutil.copyfile)
    if compiled.exists():
        shutil.copytree(compiled, directory / "cache", ignore=unread, copy_function=shutil.copyfile)
    return time.monotonic() - started


def _compile_workload(precompile: Callable[..., Any], operator: type[Operator], workload: Workload) -> None:
    """Calls precompile with each call the evaluation makes of the workload, as rank 0 of its ranks. The
    tensors have no data, but those of an Initializer that reads what it makes.
    """
    calls: list[dict[str, Any]] = []
    ranks = getattr(workload.axes.get("ranks"), "size", 1)
    dist.init_process_group("fake", store=dist.HashStore(), rank=0, world_size=ranks)
    try:
        with (
            suppress(DataDependentOutputException, DynamicOutputShapeException),
            FakeTensorMode(allow_non_fake_inputs=True),
        ):
            calls = operator.inputs_from_workload(workload, seed=0)
        calls = calls or operator.inputs_from_workload(workload, seed=0)  # the Initializer reads its own
        with FakeTensorMode(allow_non_fake_inputs=True):
            for inputs in calls:
                precompile(**inputs)
    except (DataDependentOutputException, DynamicOutputShapeException) as error:
        # it cannot be sent to the process that waits for this one
        raise RuntimeError(f"precompile reads a tensor, which has no data: {error.func}") from error
    finally:
        dist.destroy_process_group()


def _set_target(kernel: Kernel, cache: Path) -> None:
    """Has the kernel's language compile for its arch, launch nothing, and keep what it compiles in cache."""
    os.environ |= {
        "TRITON_CACHE_DIR": str(cache),
        "TRITON_STORE_BINARY_ONLY": "1",
        "FLYDSL_RUNTIME_CACHE_DIR": str(cache),
        "FLYDSL_GPU_ARCH": kernel.arch,
        "COMPILE_ONLY": "1",  # else FlyDSL launches what is given addresses in place of tensors
        "GPU_ARCHS": kernel.arch,
        "AITER_AOT_REPLAY": "1",  # has aiter, which an operator may ask, take GPU_ARCHS for the GPU's arch
    }
    os.environ.pop("ARCH", None)  # some versions of FlyDSL prefer it to FLYDSL_GPU_ARCH
    if kernel.language == "triton":
        _set_triton_driver(kernel.arch)


def _set_triton_driver(arch: str) -> None:
    """Gives Triton a driver that names the arch, where its own asks the GPU."""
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

    driver.set_active(CompilingDriver())
