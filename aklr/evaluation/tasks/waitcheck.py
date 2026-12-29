# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import json
import os
import pickle
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

from aklr.core.kernel import Kernel, TaskResult, build
from aklr.core.operator import DistOperator, Operator
from aklr.core.platform.versions import rocm_llvm_bin
from aklr.evaluation.processes import Processes
from aklr.evaluation.tasks.base import Task, call, input_groups

# where aklr, Triton and FlyDSL are told to keep what they compile
CACHES = ("AKLR_KERNEL_CACHE_DIR", "TRITON_CACHE_DIR", "FLYDSL_RUNTIME_CACHE_DIR")


class WaitcheckTask(Task):
    """Compiles the kernel and reads its instructions for a missing wait, without running them.

    For example, this fails, as s2 may not be loaded yet when it is used:

        s_load_dword s2, s[0:1], 0x0
        s_add_u32 s3, s2, 1             # needs s_waitcnt lgkmcnt(0) before it
    """

    name = "waitcheck"

    def run(self, kernel: Kernel, operator: type[Operator], seeds: list[int]) -> list[TaskResult]:
        passed, reason = _check_kernel(kernel, operator, seeds)
        return [TaskResult(task=self.name, passed=passed, metrics={}, reason=reason)] * len(kernel.workloads)


def _check_kernel(
    kernel: Kernel, operator: type[Operator], seeds: list[int]
) -> tuple[bool | None, str | None]:
    if shutil.which("rj_waitcheck") is None:
        return None, "not checked: rj_waitcheck is not on PATH; scripts/install_rocjitsu.sh installs it"
    devices = [torch.cuda.current_device()]
    torch.cuda.empty_cache()  # the new processes need room for the inputs once more
    if issubclass(operator, DistOperator):
        of_ranks: list[int] = [0] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(of_ranks, devices[0])
        devices = of_ranks
        if torch.distributed.get_rank() != 0:
            return True, None  # rank 0 checks, and the runner merges the ranks' results
    with tempfile.TemporaryDirectory() as directory:
        processes = Processes(devices, distributed=issubclass(operator, DistOperator), env=kernel.env)
        try:
            outcome = processes.call(functools.partial(_compile, kernel, operator, seeds, directory))
        finally:
            processes.close()
        if isinstance(outcome, Exception):
            return None, f"not checked: compiling the kernel: {outcome}"
        return check_code_objects(Path(directory), kernel.arch)


def _compile(kernel: Kernel, operator: type[Operator], seeds: list[int], directory: str) -> None:
    """In a new process, or one a rank: calls the kernel, so that all it compiles is written to directory."""
    for cache in CACHES:
        os.environ[cache] = directory
    if issubclass(operator, DistOperator):
        operator.reference.setup()
        operator.baseline.setup()
    function = build(kernel)
    for workload in kernel.workloads:
        for group in input_groups(operator, workload, seeds):
            call(operator, function, group)
    if issubclass(operator, DistOperator):
        torch.distributed.barrier()  # until every rank has compiled
        if torch.distributed.get_rank() != 0:
            return
    if kernel.language == "flydsl":
        write_flydsl_code_objects(Path(directory))


def write_flydsl_code_objects(cache: Path) -> None:
    """Writes the code objects FlyDSL keeps inside its .pkl files to files of their own, beside them.

    Raises ValueError where FlyDSL compiled something that cannot be read: it did not keep it, and only its
    .lock is there, or its process died while it wrote the .pkl.
    """
    for lock in cache.rglob("*.lock"):
        artifact = lock.with_suffix(".pkl")
        if not artifact.exists():
            raise ValueError(f"FlyDSL did not cache what it compiled for {lock.parent.name}")
        from flydsl._mlir import ir  # on use: only FlyDSL's kernels need it
        from flydsl._mlir.dialects import gpu

        with ir.Context():
            try:
                module = ir.Module.parse(pickle.loads(artifact.read_bytes()).ir)
            except (pickle.UnpicklingError, EOFError, AttributeError, ImportError, ir.MLIRError) as e:
                raise ValueError(f"what FlyDSL compiled for {lock.parent.name} cannot be read: {e}") from e
            binaries = [op for op in module.body.operations if op.name == "gpu.binary"]
            objects = [item for op in binaries for item in ir.ArrayAttr(op.attributes["objects"])]
            for i, item in enumerate(objects):
                artifact.with_suffix(f".{i}.hsaco").write_bytes(gpu.ObjectAttr(item).object)
        if not objects:
            raise ValueError(f"no code object is found in what FlyDSL compiled for {lock.parent.name}")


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
