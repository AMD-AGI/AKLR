# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compiles kernels ahead of time into artifacts, which build loads in place of compiling. It needs no GPU.
What was compiled before is in the kernels' cache_directory, and is not compiled again.
"""

import json
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from aklr.core.kernel import Kernel
from aklr.core.kernel.build import BUILDERS, DslBuilder, artifact_path, cache_directory, write_sources
from aklr.core.logger import logger
from aklr.core.operator import Operator
from aklr.core.platform.device import Arch
from aklr.core.platform.versions import toolchain, unsatisfied_requirements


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
        needs_precompile = isinstance(BUILDERS[kernel.language], DslBuilder)
        missed = unsatisfied_requirements(operator.requires) + unsatisfied_requirements(kernel.requires)
        if needs_precompile and not kernel.precompile:
            skipped.append(kernel.id)
        elif missed:
            logger.warning("kernel %s is not compiled ahead: %s", kernel.id, "; ".join(missed))
            skipped.append(kernel.id)
        else:
            codes.setdefault(artifact_path(kernel), []).append((kernel, operator))
    if disable_jit and skipped:
        raise ValueError(f"kernels that cannot be compiled ahead: {', '.join(skipped)}")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as temporary:
        built = Path(temporary)
        pool = ProcessPoolExecutor(workers, get_context("spawn"))
        try:
            (built / arch).mkdir()
            compiling = {
                pool.submit(_compile, of_code, built / path): of_code for path, of_code in codes.items()
            }
            for compiled in as_completed(compiling):
                ids = ", ".join(kernel.id for kernel, _ in compiling[compiled])
                try:
                    seconds, reused, versions = compiled.result()
                except Exception as error:
                    error.add_note(f"compiling {ids}")
                    raise
                logger.info(
                    "kernels %s are compiled in %.1f s, %d of %d versions were before",
                    ids,
                    seconds,
                    reused,
                    versions,
                )
            (built / arch / "manifest.json").write_text(json.dumps(toolchain(), indent=2) + "\n")
            if (out / arch).exists():
                (out / arch).rename(built / "replaced")  # deleted with built
            (built / arch).rename(out / arch)
        finally:
            pool.shutdown(cancel_futures=True)  # begins no other, waits for those begun
    return len(codes)


def _compile(kernels: list[tuple[Kernel, type[Operator]]], directory: Path) -> tuple[float, int, int]:
    """In a process of the pool: compiles one code, that of the kernels, into directory. Returns the seconds,
    how many of its versions were compiled before, and how many it has. A hip or asm kernel has one.
    """
    started = time.monotonic()
    kernel, _ = kernels[0]
    write_sources(kernel.sources, directory)
    builder = BUILDERS[kernel.language]
    if isinstance(builder, DslBuilder):
        reused, versions = _compile_versions(kernels, builder, directory)
    else:
        cache = cache_directory(kernel)
        output = builder.output(kernel, cache)
        reused, versions = int((output / "compiled").exists()), 1
        builder.compile(kernel, cache)
        # raises here, not in serving, where it cannot be loaded. Not from directory: compiling a hip kernel
        # has loaded its library, and a second one of its name aborts the process
        builder.load(kernel, cache)
        _copy(output, builder.output(kernel, directory))
    return time.monotonic() - started, reused, versions


def _compile_versions(
    kernels: list[tuple[Kernel, type[Operator]]], builder: DslBuilder, directory: Path
) -> tuple[int, int]:
    """_compile's, for a language that compiles as its kernels run. Its own cache, which is kept, tells what
    was compiled before: directory gets a copy of the versions used now, and of no other.
    """
    kernel, _ = kernels[0]
    # not named cache, which DslBuilder.load takes for an artifact's
    cache = cache_directory(kernel) / "compiled" / kernel.arch
    _set_target(kernel, cache)
    before = {*cache.glob("*"), *cache.glob("*/*")}
    used: set[Path] = set()
    for kernel, operator in kernels:
        assert kernel.precompile is not None  # build_artifacts leaves out those without
        precompile = builder.load(replace(kernel, entry=kernel.precompile), directory)
        with _versions_asked_for(kernel.language) as versions:
            for workload in kernel.workloads:
                for inputs in operator.inputs_from_workload(workload, seed=0):
                    precompile(**inputs)
        compiled = {version for version in versions if version.exists()}
        if not compiled:
            raise RuntimeError(f"{kernel.precompile} compiles nothing")
        used |= compiled
    for version in used:
        _copy(version, directory / "cache" / version.relative_to(cache))
    return len(used & before), len(used)


def _copy(compiled: Path, to: Path) -> None:
    """Copies what was compiled, a file or a directory, without what loading does not read. copyfile leaves
    the modes behind: FlyDSL's cache is its owner's alone, an artifact is for all users.
    """
    if compiled.is_dir():
        unread = shutil.ignore_patterns("*.lock", "*.source", "__grp__*")
        shutil.copytree(compiled, to, ignore=unread, copy_function=shutil.copyfile)
    else:
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(compiled, to)


@contextmanager
def _versions_asked_for(language: str) -> Iterator[set[Path]]:
    """Gives the versions that the kernels run in it ask for, compiled now or before, by where each is in the
    language's cache: a directory of triton's, a file of flydsl's.
    """
    versions: set[Path] = set()
    if language == "triton":
        from triton import knobs  # not at the top: only triton kernels need it

        listener = knobs.compilation.listener
        knobs.compilation.listener = lambda **compiled: versions.update(
            Path(file).parent for file in compiled["metadata_group"].values()
        )
        try:
            yield versions
        finally:
            knobs.compilation.listener = listener
    else:
        from flydsl.compiler.jit_function import JitCacheManager  # not at the top: only flydsl needs it

        cache_file = JitCacheManager._cache_file

        def noted(manager: Any, key: str) -> Path:
            versions.add(file := cache_file(manager, key))
            return file

        JitCacheManager._cache_file = noted
        try:
            yield versions
        finally:
            JitCacheManager._cache_file = cache_file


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
