# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compiles kernels ahead of time into artifacts, which build loads in place of compiling. It needs no GPU."""

import inspect
import itertools
import json
import math
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.testing._internal.distributed.fake_pg
from torch._subclasses.fake_tensor import DataDependentOutputException, FakeTensorMode

from aklr.core.kernel import Kernel
from aklr.core.kernel.build import BUILDERS, DslBuilder, artifact_path, cache_directory
from aklr.core.logger import logger
from aklr.core.operator import (
    Definition,
    FixedValue,
    Operator,
    RangeValue,
    ScalarValue,
    Tensor,
    TensorValue,
    Workload,
)
from aklr.core.platform.device import Arch
from aklr.core.platform.versions import toolchain, unsatisfied_requirements

SCAN = 1 << 16  # calls: a workload whose traces core cannot read is compiled at every size, up to these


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
        pool = ProcessPoolExecutor(workers, get_context("spawn"))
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
    """Compiles what the workload's calls need, as rank 0 of its ranks, 1 where it has none, whose
    communication does nothing. The calls are made of the workload and its traces, and their tensors have no
    data: a precompile that reads one raises.
    """
    ranks = getattr(workload.axes.get("ranks"), "size", 1)
    dist.init_process_group("fake", store=dist.HashStore(), rank=0, world_size=ranks)
    try:
        with FakeTensorMode(allow_non_fake_inputs=True):
            for point in _points(operator, workload):
                precompile(**_inputs(operator.definition, workload, point))
    except DataDependentOutputException as error:  # it cannot be sent to the process that waits for this one
        raise RuntimeError(f"precompile reads a tensor, which has no data: {error.func}") from error
    finally:
        dist.destroy_process_group()


def _points(operator: type[Operator], workload: Workload) -> list[dict[str, Any]]:
    """The calls evaluation tests the workload at, each its axes' sizes and its scalars, by name: what the
    workload writes, with each point of its traces, as the operators' Initializers join them. Any other size
    in a range is compiled for when a call has it. Traces whose points are not objects are read by the
    operator's Initializer alone: every size of the ranges then, or both ends where those are more than SCAN
    calls, the rest being for the precompile to compile.
    """
    fixed = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
    ranges = {name: value for name, value in workload.axes.items() if isinstance(value, RangeValue)}
    scalars = {name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)}
    points: list[dict[str, Any]] = []
    for trace in workload.traces:
        text = (Path(inspect.getfile(operator)).parent / trace).read_text()
        steps = map(json.loads, text.splitlines()) if trace.endswith(".jsonl") else json.loads(text)
        if isinstance(steps, dict):
            steps = steps["steps"]
        points += [step for step in steps if isinstance(step, dict) and ranges.keys() <= step.keys()]
    if ranges and not points:
        sizes = [range(value.min, value.max + 1) for value in ranges.values()]
        calls: Iterable[tuple[int, ...]] = itertools.product(*sizes)
        if math.prod(map(len, sizes)) > SCAN:
            calls = [tuple(size[end] for size in sizes) for end in (0, -1)]
        points = [dict(zip(ranges, call, strict=True)) for call in calls]
    return [point | fixed | scalars for point in points or [{}]]


def _inputs(definition: Definition, workload: Workload, point: dict[str, Any]) -> dict[str, Any]:
    """A call of the workload at this point: every input by name. A tensor has no data, a storage of its own
    and no gaps. What neither the workload nor the point writes is the plainest it may be: an axis 1, an
    optional input left out, another tensor of its first dtype, another scalar the first value it may take. A
    kernel that compiles one way for that and another for the rest is to compile the rest in its precompile.
    """
    inputs: dict[str, Any] = {}
    for name, arg in definition.inputs.items():
        written = workload.inputs.get(name)
        if isinstance(arg, Tensor):
            unwritten = None if arg.optional else arg.dtypes[0]
            dtype = written.dtype if isinstance(written, TensorValue) else unwritten
            sizes = [point.get(axis.name, 1) for axis in arg.shape]
            shape = [size if isinstance(size, int) else 1 for size in sizes]  # else not the axis's size
            inputs[name] = None if dtype is None else torch.empty(shape, dtype=dtype)
        elif name in point:
            inputs[name] = point[name]
        else:
            inputs[name] = arg.default if arg.optional else arg.values[0] if arg.values else arg.type()
    return inputs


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
