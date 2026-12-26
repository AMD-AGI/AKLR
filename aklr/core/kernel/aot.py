# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compiles kernels ahead of time into artifacts, which build loads in place of compiling. It needs no GPU."""

import json
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

from aklr.core.kernel import Kernel
from aklr.core.kernel.build import BUILDERS, DslBuilder, artifact_path, write_sources
from aklr.core.kernel.fake_gpu import call_without_data, use_fake_gpu
from aklr.core.logger import logger
from aklr.core.operator import DistOperator, FixedValue, Operator, RangeValue, Workload
from aklr.core.platform.device import Arch
from aklr.core.platform.versions import toolchain, unsatisfied_requirements

_MAX_SIZES = 64  # of a range compiled at every size


def build_artifacts(
    kernels: list[tuple[Kernel, type[Operator]]],
    arch: Arch,
    out: Path,
    workers: int = 8,
    disable_jit: bool = False,
) -> int:
    """Compiles the kernels, each with its operator, that are for the arch and can be compiled ahead into out,
    in place of what it holds for the arch once all are compiled. Returns how many codes. Raises where one
    fails, or where disable_jit and a kernel would be left to JIT: out is then as it was.
    """
    codes: dict[Path, list[tuple[Kernel, type[Operator]]]] = {}  # the kernels of each code, by artifact_path
    skipped = []  # the ids of the kernels not compiled ahead
    for kernel, operator in kernels:
        if kernel.arch != arch:
            continue
        reasons = unsatisfied_requirements(operator.requires) + unsatisfied_requirements(kernel.requires)
        if issubclass(operator, DistOperator) and isinstance(BUILDERS[kernel.language], DslBuilder):
            reasons.append("its entry is called on several GPUs")
        if reasons:
            logger.warning("kernel %s is not compiled ahead: %s", kernel.id, "; ".join(reasons))
            skipped.append(kernel.id)
        else:
            codes.setdefault(artifact_path(kernel), []).append((kernel, operator))
    if disable_jit and skipped:
        raise ValueError(
            f"with JIT disabled, leave out the kernels that cannot be compiled ahead: {', '.join(skipped)}"
        )
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as temporary:
        built = Path(temporary)
        (built / arch).mkdir()
        pool = ProcessPoolExecutor(workers, get_context("spawn"))
        try:
            compiling = {
                pool.submit(_compile, of_code, built / path): of_code for path, of_code in codes.items()
            }
            for done in as_completed(compiling):
                ids = ", ".join(kernel.id for kernel, _ in compiling[done])
                try:
                    seconds = done.result()
                except Exception as error:
                    error.add_note(f"compiling {ids}")
                    raise
                logger.info("kernels %s are compiled in %.1f s", ids, seconds)
        finally:
            pool.shutdown(cancel_futures=True)  # begins no other, waits for those begun
        (built / arch / "manifest.json").write_text(json.dumps(toolchain(), indent=2) + "\n")
        if (out / arch).exists():
            (out / arch).rename(built / "replaced")  # deleted with built
        (built / arch).rename(out / arch)
    return len(codes)


def _compile(kernels: list[tuple[Kernel, type[Operator]]], directory: Path) -> float:
    """In a process of the pool: compiles one code, that of the kernels, into directory. Returns seconds."""
    started = time.monotonic()
    code = kernels[0][0]  # any of the kernels
    builder = BUILDERS[code.language]
    write_sources(code.sources, directory)
    if not isinstance(builder, DslBuilder):
        builder.compile(code, directory)
        builder.load(code, directory)  # raises here, not in serving, where it cannot be loaded
        return time.monotonic() - started
    compiled = directory / "compiled"  # the language's own cache, of which the artifact gets a copy
    os.environ |= {
        "TRITON_CACHE_DIR": str(compiled),
        "TRITON_STORE_BINARY_ONLY": "1",
        "FLYDSL_RUNTIME_CACHE_DIR": str(compiled),
        "FLYDSL_GPU_ARCH": code.arch,
    }
    os.environ.pop("ARCH", None)  # some versions of FlyDSL prefer it to FLYDSL_GPU_ARCH
    use_fake_gpu(code.language, Arch(code.arch))
    entry = builder.load(code, directory)
    for kernel, operator in kernels:
        for workload in kernel.workloads:
            for part in (workload, *_each_size(workload, operator)):
                for inputs in operator.inputs_from_workload(part, seed=0):
                    call_without_data(entry, inputs)
    if not any(compiled.glob("*/*")):
        raise RuntimeError(f"{code.entry} compiles nothing")
    unread = shutil.ignore_patterns("*.lock", "*.source", "__grp__*")  # by what loads the artifact
    # copyfile leaves the modes behind: FlyDSL's cache is its owner's alone, an artifact is for all users
    shutil.copytree(compiled, directory / "cache", ignore=unread, copy_function=shutil.copyfile)
    shutil.rmtree(compiled)
    return time.monotonic() - started


def _each_size(workload: Workload, operator: type[Operator]) -> Iterator[Workload]:
    """The workload at each size of its range, where it has one of _MAX_SIZES or fewer and is otherwise fixed
    in full: its test inputs are of some sizes only, and a kernel may be compiled another way for each.
    """
    ranges = [(name, value) for name, value in workload.axes.items() if isinstance(value, RangeValue)]
    if len(ranges) != 1:
        return
    name, value = ranges[0]
    if value.max - value.min >= _MAX_SIZES:
        return
    for size in range(value.min, value.max + 1):
        sized = replace(workload, axes=workload.axes | {name: FixedValue(size=size)}, traces=[])
        if operator.is_fixed(sized):
            yield sized
