# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import inspect
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from aklr.core.kernel import Kernel, KernelResults, qualified_workloads
from aklr.core.kernel.build import missing_to_load
from aklr.core.logger import logger
from aklr.core.operator import Operator, Workload
from aklr.core.platform.device import arch, machine
from aklr.core.platform.versions import unsatisfied_requirements


@dataclass(frozen=True, kw_only=True)
class Row:
    """A workload a kernel is qualified on here, and how many times as fast as the baseline it is there."""

    kernel: Kernel
    workload: Workload
    speedup: float


def results_path(directory: Path, device: torch.device, kernel_id: str) -> Path:
    """Where the results a kernel is used by on the device are, results/<arch>/<machine>/<id>.results.json,
    directory the one of the file defining its operator.
    """
    return directory / "results" / arch(device) / machine(device) / f"{kernel_id}.results.json"


def read_table(operator: type[Operator], device: torch.device) -> tuple[Row, ...]:
    """A row per workload the operator's kernels are qualified on, read from impls/<arch>/ and
    results/<arch>/<machine>/ beside the file defining the operator, arch and machine the device's: no other
    arch's kernels are read, and no results measured on another machine, though of the same arch. A kernel
    counts if it is of this operator (several may share a directory), the installed libraries meet its
    requires and the operator's, it can be built here or is compiled ahead, and its results are of its code
    as it is now.
    """
    unsatisfied = unsatisfied_requirements(operator.requires)
    if unsatisfied:
        logger.info("%s is not used: %s", operator.name, "; ".join(unsatisfied))
        return ()
    directory = Path(inspect.getfile(operator)).parent
    device_arch, device_machine = arch(device), machine(device)
    rows = []
    for path in sorted((directory / "impls" / device_arch).glob("*.json")):
        data = json.loads(path.read_text())
        if data["operator"] != operator.name:
            continue
        kernel = Kernel.from_json(path.stem, operator, data)
        if kernel.arch != device_arch:
            raise ValueError(f"{path}: the kernel is for {kernel.arch}, its directory for {device_arch}")
        reasons = unsatisfied_requirements(kernel.requires)
        reasons += missing_to_load(kernel)
        measured = results_path(directory, device, kernel.id)
        results = (
            KernelResults.from_json(operator, json.loads(measured.read_text())) if measured.exists() else None
        )
        if results is not None and (results.arch, results.machine) != (device_arch, device_machine):
            raise ValueError(
                f"{measured}: the results are of {results.arch} {results.machine},"
                f" their directory for {device_arch} {device_machine}"
            )
        if results is None:
            reasons.append(f"it has no results on {device_machine}")
        elif not results.are_of(kernel):
            reasons.append("its results are of other code")
        if results is None or reasons:
            logger.info("kernel %s is not used: %s", kernel.id, "; ".join(reasons))
            continue
        for workload, times in qualified_workloads(kernel, results):
            rows.append(Row(kernel=kernel, workload=workload, speedup=times))
    return tuple(rows)
