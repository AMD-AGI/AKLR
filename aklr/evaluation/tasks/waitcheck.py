# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import json
import pickle
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from aklr.core.kernel import Kernel, TaskResult
from aklr.core.kernel.aot import build_artifacts
from aklr.core.kernel.build import aot_directory, artifact_path
from aklr.core.operator import Operator
from aklr.core.platform.device import Arch
from aklr.core.platform.versions import rocm_llvm_bin
from aklr.evaluation.tasks.base import Task

# where aklr, Triton and FlyDSL are told to keep what they compile
CACHES = ("AKLR_KERNEL_CACHE_DIR", "TRITON_CACHE_DIR", "FLYDSL_RUNTIME_CACHE_DIR")


class WaitcheckTask(Task):
    """Reads the kernel's instructions for a missing wait, without running them: those compiled ahead, or
    where there are none, those it is compiled to here in the same way.

    For example, this fails, as s2 may not be loaded yet when it is used:

        s_load_dword s2, s[0:1], 0x0
        s_add_u32 s3, s2, 1             # needs s_waitcnt lgkmcnt(0) before it
    """

    name = "waitcheck"
    needs_gpu = False

    def run(self, kernel: Kernel, operator: type[Operator], seeds: list[int]) -> list[TaskResult]:
        passed, reason = _check_kernel(kernel, operator)
        return [TaskResult(task=self.name, passed=passed, metrics={}, reason=reason)] * len(kernel.workloads)


def _check_kernel(kernel: Kernel, operator: type[Operator]) -> tuple[bool | None, str | None]:
    if shutil.which("rj_waitcheck") is None:
        return None, "not checked: rj_waitcheck is not on PATH; scripts/install_rocjitsu.sh installs it"
    with tempfile.TemporaryDirectory() as directory:
        compiled = Path(directory) / artifact_path(kernel)
        ahead = aot_directory(kernel)
        try:
            if ahead is not None:
                shutil.copytree(ahead, compiled)  # to write FlyDSL's code objects beside its .pkl files
            elif not build_artifacts([(kernel, operator)], Arch(kernel.arch), Path(directory), workers=1):
                return None, "not checked: it has no precompile, or what it requires is not installed"
            write_flydsl_code_objects(compiled)
        except Exception as error:  # noqa: BLE001 - whatever compiling raises, there is nothing to check
            return None, f"not checked: compiling the kernel: {error}"
        return check_code_objects(compiled, kernel.arch)


def write_flydsl_code_objects(cache: Path) -> None:
    """Writes the code objects FlyDSL keeps inside its .pkl files to files of their own, beside them.

    Raises ValueError where FlyDSL compiled something that cannot be read: it did not keep it, and only its
    .lock is there, or its process died while it wrote the .pkl.
    """
    for lock in cache.rglob("*.lock"):
        if not lock.with_suffix(".pkl").exists():
            raise ValueError(f"FlyDSL did not cache what it compiled for {lock.parent.name}")
    for artifact in cache.rglob("*.pkl"):
        from flydsl._mlir import ir  # on use: only FlyDSL's kernels need it
        from flydsl._mlir.dialects import gpu

        with ir.Context():
            try:
                module = ir.Module.parse(pickle.loads(artifact.read_bytes()).ir)
            except (pickle.UnpicklingError, EOFError, AttributeError, ImportError, ir.MLIRError) as e:
                raise ValueError(
                    f"what FlyDSL compiled for {artifact.parent.name} cannot be read: {e}"
                ) from e
            binaries = [op for op in module.body.operations if op.name == "gpu.binary"]
            objects = [item for op in binaries for item in ir.ArrayAttr(op.attributes["objects"])]
            for i, item in enumerate(objects):
                artifact.with_suffix(f".{i}.hsaco").write_bytes(gpu.ObjectAttr(item).object)
        if not objects:
            raise ValueError(f"no code object is found in what FlyDSL compiled for {artifact.parent.name}")


def check_code_objects(directory: Path, arch: str) -> tuple[bool | None, str | None]:
    """Whether no code object in directory misses a wait, None where one could not be checked, and why."""
    for unlinked in directory.rglob("*.o"):  # rj_waitcheck counts one as code it could not check
        unlinked.unlink()
    with tempfile.NamedTemporaryFile("r") as report:
        sweep = ("--exhaustive", "--target", arch, "--no-fail", "--diagnostics-jsonl", report.name)
        done = subprocess.run(
            ["rj_waitcheck", *sweep, str(directory)], capture_output=True, text=True, check=False
        )
        found = [json.loads(line) for line in report]
    hazards = [
        f"{each['kernel_name']} at .text+{each['section_offset_hex']}: {each['message']}" for each in found
    ]
    error = None
    if done.returncode != 0:  # with --no-fail, only where it could not check everything
        error = done.stderr.strip().rpartition("\n")[2]
    try:
        hazards += writes_before_barriers(directory, arch)
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        error = error or str(e)
    if hazards:
        more = f"; and {len(hazards) - 3} more" if len(hazards) > 3 else ""
        return False, "; ".join(hazards[:3]) + more
    return (True, None) if error is None else (None, f"not checked: {error}")


def writes_before_barriers(directory: Path, arch: str) -> list[str]:
    """The barriers in directory's code objects that a write to LDS may reach without a wait.

    rj_waitcheck does not look for these, and LLVM can leave that wait out.
    """
    llvm = rocm_llvm_bin()
    if llvm is None:
        raise ValueError("ROCm's LLVM tools are not found")
    objdump = functools.partial(subprocess.run, capture_output=True, text=True, check=True)
    for library in directory.rglob("*.so"):  # writes the code objects in a hip library beside it
        objdump([str(llvm / "llvm-objdump"), "--offloading", str(library)])
    hazards = []
    for path in sorted(path for path in directory.rglob("*") if path.is_file()):
        with path.open("rb") as file:
            header = file.read(20)
        if header[:4] == b"\x7fELF" and header[16:] == b"\x03\x00\xe0\x00":  # linked, for an AMD GPU
            options = ("-d", "--symbolize-operands", f"--mcpu={arch}")
            hazards += _unwaited_barriers(objdump([str(llvm / "llvm-objdump"), *options, str(path)]).stdout)
    return hazards


def _unwaited_barriers(disassembly: str) -> list[str]:
    """Follows every path through the code, counting the LDS operations issued since the last write to LDS.

    They end in order, so lgkmcnt(n), which leaves n operations at most, covers the write if n is not above
    that count. Loads of other kinds use the counter too, but may end before the write. A FLAT store may be to
    LDS, and ends in no order with the others: only lgkmcnt(0) covers it.
    """
    code: list[tuple[str, str]] = []  # an instruction, and where it is
    labels: dict[str, int] = {}  # the index in code of what follows a label
    function = ""
    for line in disassembly.splitlines():
        if label := re.fullmatch(r"(?:[0-9a-f]+ )?<(.+)>:", line):
            labels[label[1]] = len(code)
            if not re.fullmatch(r"L\d+", label[1]):  # llvm-objdump's name for the target of a jump
                function = label[1]
        elif "//" in line:  # an instruction, its address after it
            instruction, _, address = line.partition("//")
            code.append((instruction.strip(), f"{function} at {int(address.partition(':')[0], 16):#x}"))
    found, seen = set(), set()
    paths: list[tuple[int, int | None]] = [(start, None) for start in labels.values()]
    while paths:
        i, since = paths.pop()  # since: None where no write to LDS is in flight, -1 where a FLAT one is
        if (i, since) in seen or i >= len(code):
            continue
        seen.add((i, since))
        instruction, where = code[i]
        name, _, operand = instruction.partition(" ")
        wait = re.search(r"lgkmcnt\((\d+)\)", instruction)
        if re.match(r"ds_(?!read|gws|nop|permute|bpermute|swizzle|consume|append)", name):
            since = -1 if since == -1 else 0
        elif re.match(r"flat_(?!load)", name):
            since = -1
        elif since is not None and wait and int(wait[1]) <= max(since, 0):
            since = None
        elif since is not None and since >= 0 and name.startswith("ds_"):
            since = min(since + 1, 14)  # the counter's limit: lgkmcnt(15) does not wait
        elif since is not None and name == "s_barrier":
            found.add(f"{where}: missing s_waitcnt lgkmcnt(0) between a write to LDS and s_barrier")
        if name.startswith(("s_branch", "s_cbranch")):
            if operand not in labels:
                raise ValueError(f"{where}: {instruction} jumps to no known label")
            paths.append((labels[operand], since))
        if name not in ("s_endpgm", "s_branch", "s_setpc_b64"):
            paths.append((i + 1, since))
    return sorted(found)
