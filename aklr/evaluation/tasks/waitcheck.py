# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import itertools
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

TOOL = "rj_waitcheck"  # ROCm's, which scripts/install_rocjitsu.sh installs
# the files with a language's compiled code: a hip library holds its code objects, and the tool finds them
CODE_OBJECTS = {"triton": "*.hsaco", "flydsl": "*.hsaco", "hip": "*.so", "asm": "kernel.co"}
TIMEOUT_S = 120  # for one code object
# where each language keeps what it compiles
CACHES = ("AKLR_KERNEL_CACHE_DIR", "TRITON_CACHE_DIR", "FLYDSL_RUNTIME_CACHE_DIR")
CLEAN, HAZARDS = 0, 4  # what the tool exits with; anything else is a code object it could not check
# a line of llvm-objdump's disassembly: the instruction, its address, its first word
INSTRUCTION = re.compile(r"\s+(\S.*?)\s*// ([0-9A-F]+): ([0-9A-F]{8})")
LABEL = re.compile(r"([0-9a-f]+) <(.+)>:")
LDS_WRITE = re.compile(r"ds_(?!read|gws|nop|permute|bpermute|swizzle|consume|append)")
LGKM_COUNTED = ("ds_", "flat_", "s_load", "s_buffer_load", "s_dcache", "s_memtime", "s_sendmsg")
ENDS = ("s_endpgm", "s_branch", "s_setpc_b64")  # what the next instruction does not follow


class WaitcheckTask(Task):
    """The kernel's compiled code, read for an instruction that uses what an earlier one has not finished
    loading, with no wait between them. The kernel is called on each group of inputs in a new process whose
    caches are empty, so that everything it compiles is written there, and it alone; the tool then
    reads the code without running it. The result is the kernel's, the same on every workload. What could
    not be checked is neither passed nor failed, and the reason says why.

    A kernel of several GPUs is called in a new process on each of them, one group as in the evaluation.
    The evaluation runs this task on every rank and merges their results: rank 0 checks, and the others
    pass, which leaves the result rank 0's.

    The tool does not look for a wait missing between a write to LDS and a barrier, after which other
    threads may read what is not written yet. writes_before_barriers does: LLVM can leave that wait out.
    """

    name = "waitcheck"

    def run(self, kernel: Kernel, operator: type[Operator], seeds: list[int]) -> list[TaskResult]:
        passed, reason = _check_kernel(kernel, operator, seeds)
        return [TaskResult(task=self.name, passed=passed, metrics={}, reason=reason)] * len(kernel.workloads)


def _check_kernel(
    kernel: Kernel, operator: type[Operator], seeds: list[int]
) -> tuple[bool | None, str | None]:
    tool = shutil.which(TOOL)
    if tool is None:
        return None, f"not checked: {TOOL} is not on PATH; scripts/install_rocjitsu.sh installs it"
    devices = [torch.cuda.current_device()]
    if issubclass(operator, DistOperator):
        torch.cuda.empty_cache()  # the new processes need room for the inputs once more
        of_ranks: list[int] = [0] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(of_ranks, devices[0])
        devices = of_ranks
        if torch.distributed.get_rank() != 0:
            return True, None
    with tempfile.TemporaryDirectory() as directory:
        processes = Processes(devices, distributed=issubclass(operator, DistOperator))
        try:
            outcome = processes.call(functools.partial(_compile, kernel, operator, seeds, directory))
        finally:
            processes.close()
        if isinstance(outcome, Exception):
            return None, f"not checked: compiling the kernel: {outcome}"
        code_objects = sorted(Path(directory).rglob(CODE_OBJECTS[kernel.language]))
        return check_code_objects(tool, code_objects, kernel.arch)


def _compile(kernel: Kernel, operator: type[Operator], seeds: list[int], directory: str) -> None:
    """In a new process, or each of a group's: calls the kernel on its inputs, all it compiles going into
    directory, which the group shares.
    """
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
    """Writes the code objects in FlyDSL's cache to files beside the .pkl of each version it compiled, which
    holds the compiled module as MLIR's text, a code object being a string in it. A version FlyDSL does not
    cache, as one that links a library, leaves its .lock alone: this raises, as its code cannot be read.
    """
    for lock in cache.rglob("*.lock"):
        version = lock.with_suffix(".pkl")
        if not version.exists():
            raise ValueError(f"FlyDSL did not cache what it compiled for {lock.parent.name}")
        module = pickle.loads(version.read_bytes())._ir_text
        code_objects = re.findall(r'"(\\7FELF[^"]*)"', module)
        if not code_objects:
            raise ValueError(f"no code object is found in what FlyDSL compiled for {lock.parent.name}")
        for i, text in enumerate(code_objects):
            # MLIR writes a backslash as two, and a byte that does not print as a backslash and its hex
            code = re.sub(
                rb"\\(\\|[0-9A-F]{2})",
                lambda found: b"\\" if found[1] == b"\\" else bytes.fromhex(found[1].decode()),
                text.encode(),
            )
            version.with_suffix(f".{i}.hsaco").write_bytes(code)


def check_code_objects(tool: str, code_objects: list[Path], arch: str) -> tuple[bool | None, str | None]:
    """Whether no code object misses a wait, None where one could not be checked, and the reason."""
    if not code_objects:
        return None, "not checked: the kernel compiled to no code object"
    hazards: list[str] = []
    unchecked: list[str] = []
    for path in code_objects:
        try:
            done = subprocess.run(
                [tool, "--target", arch, str(path)],
                capture_output=True,
                text=True,
                check=False,
                timeout=TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            unchecked.append(f"{TOOL} was not done in {TIMEOUT_S} s")
            continue
        if done.returncode == HAZARDS:
            # a hazard's line is <file>:<target>:kernel=<name>@<where>: missing <wait> before <use>
            found = [line.partition(":kernel=")[2] for line in done.stdout.splitlines() if ":kernel=" in line]
            hazards += found or [f"{TOOL} found a hazard and did not say which"]
        elif done.returncode != CLEAN:
            said = (done.stderr or done.stdout).strip().splitlines()
            unchecked.append(said[-1] if said else f"{TOOL} exited with {done.returncode}")
        try:
            hazards += writes_before_barriers(path, arch)
        except (ValueError, subprocess.CalledProcessError) as error:
            unchecked.append(f"reading {path.name}: {error}")
    if hazards:
        more = f"; and {len(hazards) - 3} more" if len(hazards) > 3 else ""
        return False, "; ".join(hazards[:3]) + more
    if unchecked:
        return None, f"not checked: {len(unchecked)} of {len(code_objects)} code objects: {unchecked[0]}"
    return True, None


def writes_before_barriers(code_object: Path, arch: str) -> list[str]:
    """The barriers some path of the code reaches with a write to LDS that no wait has covered."""
    llvm = rocm_llvm_bin()
    if llvm is None:
        raise ValueError("ROCm's LLVM tools are not found")
    if code_object.suffix == ".so":
        code_object = _extract_code_object(llvm, code_object, arch)
    disassembly = _output_of(llvm / "llvm-objdump", "-d", f"--mcpu={arch}", str(code_object))
    labels: dict[int, str] = {}  # a function's name, or one the assembly jumps to, by its address
    code: dict[int, tuple[str, int]] = {}  # an instruction's name and its first word's low half
    for line in disassembly.splitlines():
        if label := LABEL.fullmatch(line):
            labels[int(label[1], 16)] = label[2]
        elif found := INSTRUCTION.match(line):
            code[int(found[2], 16)] = (found[1].split()[0], int(found[3], 16) & 0xFFFF)
    hazards = []
    for address in _unwaited_barriers(code, list(labels)):
        start = max(label for label in labels if label <= address)
        where = f"{labels[start]}+{address - start:#x}"
        hazards.append(f"{where}: missing s_waitcnt lgkmcnt(0) between a write to LDS and s_barrier")
    return hazards


def _unwaited_barriers(code: dict[int, tuple[str, int]], starts: list[int]) -> list[int]:
    """The addresses of those barriers, every path from the starts being followed with how many operations
    of the same counter were issued since the last write to LDS, None once that write is waited for:
    lgkmcnt(n) waits for all but the last n.
    """
    following = dict(itertools.pairwise(code))
    found, seen = set(), set()
    paths: list[tuple[int | None, int | None]] = [(start, None) for start in starts]
    while paths:
        address, since = paths.pop()
        while address in code and (address, since) not in seen:
            seen.add((address, since))
            name, low = code[address]
            if LDS_WRITE.match(name):
                since = 0
            elif since is not None:
                if name.startswith(LGKM_COUNTED):
                    since = min(since + 1, 14)  # lgkmcnt(15) does not wait
                elif name == "s_waitcnt" and (low >> 8 & 0xF) <= since:
                    since = None
                elif name == "s_barrier":
                    found.add(address)
            if name.startswith(("s_branch", "s_cbranch")):
                words = low - 0x10000 if low & 0x8000 else low
                paths.append((address + 4 + 4 * words, since))
            if name in ENDS:
                break
            address = following.get(address)
    return sorted(found)


def _extract_code_object(llvm: Path, library: Path, arch: str) -> Path:
    """Writes the code object of arch in a hip library to a file beside it."""
    bundle, code_object = library.with_suffix(".hip_fatbin"), library.with_suffix(".hsaco")
    _output_of(llvm / "llvm-objcopy", f"--dump-section=.hip_fatbin={bundle}", str(library), os.devnull)
    bundler, of_bundle = llvm / "clang-offload-bundler", ("--type=o", f"--input={bundle}")
    targets = [target for target in _output_of(bundler, "--list", *of_bundle).split() if arch in target]
    if len(targets) != 1:
        raise ValueError(f"it holds {len(targets)} code objects of {arch}")
    _output_of(bundler, "--unbundle", *of_bundle, f"--targets={targets[0]}", f"--output={code_object}")
    return code_object


def _output_of(tool: Path, *arguments: str) -> str:
    return subprocess.run([str(tool), *arguments], capture_output=True, text=True, check=True).stdout
