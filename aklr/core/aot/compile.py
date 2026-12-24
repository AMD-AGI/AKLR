# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compiles kernels ahead of time into artifacts, which build loads in place of compiling. It needs no GPU.

python -m aklr.core.aot.compile <directory> <kernel file>... compiles one code, that of all the files, in a
process of its own.
"""

import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NoReturn

import torch

from aklr.core.kernel import Kernel, KernelResults, qualified_workloads
from aklr.core.kernel.build import BUILDERS, artifact_path, write_sources
from aklr.core.kernel.files import read_kernel
from aklr.core.kernel.kernel import PRECOMPILED_LANGUAGES
from aklr.core.operator import Operator
from aklr.core.platform.device import Arch
from aklr.core.platform.versions import toolchain, unsatisfied_requirements

WORKER_BYTES = 4 * 2**30  # the memory a compiling process is taken to need

# What loading needs of each directory a language compiles into, the marker written last first among them.
# Those directories are in the kernel's, those of PRECOMPILED_LANGUAGES a level deeper: in cache, the
# language's own, with one per compiled function.
_COMPILED_FILES = {
    "triton": ("__grp__*", "*.hsaco", "*.json"),
    "flydsl": ("*.pkl",),
    "hip": ("compiled", "*.so"),
    "asm": ("compiled", "kernel.co", "kernel.json"),
}
# EF_AMDGPU_MACH, the low byte of a code object's e_flags
_ELF_MACHINE = {Arch.GFX942: 0x4C, Arch.GFX950: 0x4F}


@dataclass
class Report:
    """What became of each kernel file: compiled, those of one code together, or not compiled ahead, with the
    reason.
    """

    directory: Path  # the arch's artifacts
    compiled: list[str] = field(default_factory=list)
    left_out: dict[str, str] = field(default_factory=dict)

    def text(self) -> str:
        lines = [f"not compiled ahead  {file}: {reason}" for file, reason in self.left_out.items()]
        lines += [f"compiled  {files}" for files in self.compiled]
        lines.append(f"{len(self.compiled)} codes compiled, {len(self.left_out)} kernels not compiled ahead")
        lines.append(f"{self.directory} is written")
        return "\n".join(lines)


def build_artifacts(
    files: list[Path],
    arch: Arch,
    out: Path,
    qualified: bool = False,
    workers: int | None = None,
) -> Report:
    """Compiles the kernels in files for the arch, each code once, workers at a time, and replaces what out
    holds for the arch. Raises where one fails, once those already compiling are done, and leaves out as it
    was: no other is begun.
    """
    # one manifest is for every arch in out
    if any((out / other).exists() for other in Arch if other != arch):
        built = json.loads((out / "manifest.json").read_text())["toolchain"]
        if built != toolchain():
            raise ValueError(
                f"{out} holds another arch's artifacts, of another toolchain: {built}, here {toolchain()}."
                " Remove them, or give another --out"
            )
    report = Report(out / arch)
    codes: dict[Path, dict[Path, Kernel]] = {}  # each code's kernels by their files, by its artifact_path
    for file in dict.fromkeys(files):
        kernel, operator = read_kernel(file)
        reason = _reason_to_leave_out(file, kernel, operator, arch, qualified)
        if reason:
            report.left_out[str(file)] = reason
        else:
            codes.setdefault(artifact_path(kernel), {})[file] = kernel
    for path, kernels in list(codes.items()):
        if len({kernel.precompile for kernel in kernels.values()}) > 1:
            told = "\n".join(f"{file}: {kernel.precompile}" for file, kernel in kernels.items())
            raise ValueError(f"files of one code name different functions as precompile:\n{told}")
        kernel = next(iter(kernels.values()))
        if kernel.language in PRECOMPILED_LANGUAGES and not kernel.precompile:
            report.left_out |= {str(file): "it has no precompile" for file in kernels}
            del codes[path]
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{arch}.", dir=out) as temporary:
        new = Path(temporary, arch)
        new.mkdir()
        with ThreadPoolExecutor(workers or _default_workers()) as pool:

            def compile_one(path: Path) -> None:
                try:
                    _compile_in_process(codes[path], Path(temporary, path))
                except Exception as error:
                    pool.shutdown(wait=False, cancel_futures=True)  # before this thread begins another
                    error.add_note(f"compiling {_names(codes[path])}; {report.directory} is left as it was")
                    raise

            list(pool.map(compile_one, codes))  # raises what one raised
        report.compiled += map(_names, codes.values())
        manifest = Path(temporary, "manifest.json")
        manifest.write_text(json.dumps({"toolchain": toolchain()}, indent=2) + "\n")
        # in this order: no artifact is ever beside the manifest of another toolchain
        if (out / arch).exists():
            (out / arch).rename(Path(temporary, "old"))
        manifest.replace(out / "manifest.json")
        new.rename(out / arch)
    return report


def _names(kernels: dict[Path, Kernel]) -> str:
    """The files of one code, as they are told of."""
    return ", ".join(map(str, kernels))


def _reason_to_leave_out(
    file: Path, kernel: Kernel, operator: type[Operator], arch: Arch, qualified: bool
) -> str:
    """Why the kernel is not to be compiled ahead; empty where it is."""
    if kernel.arch != arch:
        return f"it is for {kernel.arch}"
    unsatisfied = unsatisfied_requirements(operator.requires) + unsatisfied_requirements(kernel.requires)
    if unsatisfied:
        return "; ".join(unsatisfied)
    if qualified:
        measured = (file.resolve().parents[2] / "results" / arch).glob(f"*/{kernel.id}.results.json")
        results = [KernelResults.from_json(operator, json.loads(path.read_text())) for path in measured]
        if not any(qualified_workloads(kernel, of_machine) for of_machine in results):
            return f"it is qualified on no {arch} machine"
    return ""


def _compile_in_process(kernels: dict[Path, Kernel], directory: Path) -> None:
    """Compiles the one code of the kernels, given by their files, into directory, in a new process, and
    strips what loading does not need. Raises the end of what the process wrote where it failed.
    """
    command = [sys.executable, "-m", "aklr.core.aot.compile", str(directory), *map(str, kernels)]
    kernel = next(iter(kernels.values()))
    environment = os.environ | {
        "PYTHONDONTWRITEBYTECODE": "1",  # none among the artifacts
    }
    if kernel.language in PRECOMPILED_LANGUAGES:
        environment["HIP_VISIBLE_DEVICES"] = "-1"  # none: a precompile that uses a GPU fails on any machine
    if kernel.language == "triton":
        environment |= {
            "TRITON_CACHE_DIR": str(directory / "cache"),
            "TRITON_STORE_BINARY_ONLY": "1",
        }
    if kernel.language == "flydsl":
        environment |= {
            "FLYDSL_RUNTIME_CACHE_DIR": str(directory / "cache"),
            "FLYDSL_GPU_ARCH": kernel.arch,
            "COMPILE_ONLY": "1",  # else FlyDSL launches what is given addresses in place of tensors
        }
        environment.pop("ARCH", None)  # some versions of FlyDSL prefer it to FLYDSL_GPU_ARCH
    done = subprocess.run(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=environment, check=False
    )
    if done.returncode != 0:
        said = done.stderr.decode(errors="replace").splitlines()[-30:]
        raise RuntimeError("\n".join([f"exit code {done.returncode}", *said]))
    _strip(kernel, directory)


def _strip(kernel: Kernel, directory: Path) -> None:
    """Removes what compiling left in directory and loading does not need. Raises where that is no artifact
    of the kernel's.
    """
    kept = _COMPILED_FILES[kernel.language]
    within = directory / "cache" if kernel.language in PRECOMPILED_LANGUAGES else directory
    compiled = {marker.parent for marker in within.glob(f"*/{kept[0]}")}
    if not compiled or not all(any(one.glob(pattern)) for one in compiled for pattern in kept):
        raise RuntimeError(f"it wrote no artifact: {', '.join(kept)} are not all in a directory of {within}")
    for one in compiled:
        # hip is compiled for kernel.arch alone
        for code_object in (*one.glob("*.hsaco"), *one.glob("kernel.co")):
            machine = code_object.read_bytes()[48]  # an ELF64 header's e_flags, little-endian
            if machine != _ELF_MACHINE[Arch(kernel.arch)]:
                raise RuntimeError(
                    f"its code object is not for {kernel.arch}: the machine in its e_flags is {machine:#x}"
                )
        for version in one.glob("*.pkl"):
            chips = _chips(version)
            if chips != {kernel.arch}:
                raise RuntimeError(
                    f"its code object is not for {kernel.arch}: {version.name} names {sorted(chips)}"
                )
        for path in one.iterdir():
            if path.is_dir():
                shutil.rmtree(path)
            elif not any(path.match(pattern) for pattern in kept):
                path.unlink()
        one.with_suffix(".lock").unlink(missing_ok=True)
    # a function of which FlyDSL keeps no version in its cache leaves its locks alone
    for locks in {lock.parent for lock in within.glob("*/*.lock")}:
        shutil.rmtree(locks)
    for one in compiled:
        for group in one.glob("__grp__*"):  # Triton takes it for a miss where a file it names is not there
            names = json.loads(group.read_text())["child_paths"]
            files = {name: name for name in names if (one / name).exists()}  # linking makes them full paths
            group.write_text(json.dumps({"child_paths": files}))


def _chips(version: Path) -> set[str]:
    """The GPUs a version FlyDSL compiled is for: its .pkl holds the compiled module as MLIR's text, where
    each code object names its target.
    """
    module = pickle.loads(version.read_bytes())._ir_text
    return set(re.findall(r'#rocdl\.target<[^>]*?chip = "([^"]+)"', module))


def _default_workers() -> int:
    """As many as there are CPUs for this process and memory for, at least 1."""
    memory = int(re.findall(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[0]) * 1024
    # a container's limit, by cgroup v2 and v1
    for limit in Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        if limit.exists() and (text := limit.read_text().strip()) != "max":
            memory = min(memory, int(text))
    return max(1, min(len(os.sched_getaffinity(0)), memory // WORKER_BYTES))


def _compile(directory: Path, files: list[Path]) -> None:
    """In the process of one code, that of the kernels in files: compiles it into directory, by its Builder,
    or by calling precompile for every workload of every file.
    """
    kernels = [read_kernel(file) for file in files]
    kernel, _ = kernels[0]
    write_sources(kernel.sources, directory)
    builder = BUILDERS[kernel.language]
    builder.compile(kernel, directory)
    if kernel.precompile is None:
        builder.load(kernel, directory)  # raises here, not in serving, where it cannot be loaded
        return
    if kernel.language == "triton":
        _have_triton_compile_for(kernel.arch)
    precompile = builder.load(replace(kernel, entry=kernel.precompile), directory)
    for of_file, operator in kernels:
        for workload in of_file.workloads:
            for inputs in operator.inputs_from_workload(workload, seed=0):
                precompile(**inputs)


def _have_triton_compile_for(arch: str) -> None:
    """Has Triton compile for a GPU of the arch in this process, which needs none and can launch nothing."""
    from triton.backends.amd.driver import HIPDriver
    from triton.backends.compiler import GPUTarget
    from triton.runtime.driver import driver

    target = GPUTarget("hip", str(arch), 64)  # its repr is in the cache's keys, where an Arch reads otherwise

    class CompilingDriver(HIPDriver):
        def __init__(self) -> None:
            """Not HIPDriver's, which loads the HIP runtime."""

        def get_current_target(self) -> GPUTarget:
            return target

        def get_current_device(self) -> int:
            return 0

        def get_current_stream(self, device: int) -> int:
            return 0

        def get_active_torch_device(self) -> torch.device:
            return torch.device("cpu")

        def launcher_cls(self, source: Any, metadata: Any) -> NoReturn:
            raise RuntimeError(
                f"{source.name} is launched while compiling ahead, where there is no GPU: precompile must"
                " only compile it, by its warmup"
            )

        @property
        def utils(self) -> NoReturn:
            raise RuntimeError("the GPU is used while compiling ahead, where there is none")

    driver.set_active(CompilingDriver())


if __name__ == "__main__":
    _compile(Path(sys.argv[1]), [Path(file) for file in sys.argv[2:]])
