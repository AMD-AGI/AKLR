# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import dataclasses
import functools
import hashlib
import inspect
import random
from collections.abc import Iterator
from pathlib import Path

from aklr.core.kernel import Kernel, KernelResults, TaskResult, WorkloadResult
from aklr.core.kernel.build import missing_to_load
from aklr.core.kernel.files import read_kernel
from aklr.core.logger import logger
from aklr.core.operator import DistOperator, FixedValue, Operator, Tensor, Workload
from aklr.core.platform.device import arch, machine
from aklr.core.platform.versions import unsatisfied_requirements
from aklr.evaluation.processes import Processes, each_on_a_device
from aklr.evaluation.tasks.base import Task


def evaluate(
    paths: list[Path], tasks: list[Task], devices: list[int], seed: int, repeats: int
) -> Iterator[KernelResults]:
    """Each kernel's results as it is done, the kernels in the files at paths that can be tested here each
    put through tasks. Those of an operator one GPU computes go first, as many at once as there are
    devices, each on one; those of a DistOperator after, one at a time: each may take every device.
    repeats seeds are drawn from seed, each making a group of inputs or more per workload. Where no task
    needs a GPU, as static_check alone, devices may be empty, and every kernel is checked.
    """
    read = [read_kernel(path) for path in paths]
    operators = {kernel.id: operator for kernel, operator in read}
    kernels = [kernel for kernel, _ in read]
    if len(operators) < len(kernels):
        raise ValueError("a kernel is given twice")
    on_gpu = any(task.needs_gpu for task in tasks)
    if on_gpu:
        kernels = _testable_kernels(kernels, operators, devices[0])
    # what is wrong before any kernel is tested, not when its turn comes: so too a missing trace, below
    for operator in {operators[kernel.id] for kernel in kernels}:
        _check_criteria(operator)
    for kernel in kernels:
        needed = _devices_needed(kernel, operators[kernel.id])
        if on_gpu and needed > len(devices):
            raise ValueError(f"{kernel.id} takes {needed} devices at once, {len(devices)} are given")
    tested_on = machine(devices[0]) if on_gpu else ""
    unfilled = {  # each kernel's results, yet without a result
        kernel.id: KernelResults(
            kernel=kernel.id,
            arch=kernel.arch,  # the device's too: a kernel for another arch is not tested on it
            machine=tested_on,
            seed=seed,
            repeats=repeats,
            hashes={"kernel": kernel.code_hash(), "traces": _trace_hashes(kernel, operators[kernel.id])},
            results=(),
        )
        for kernel in kernels
    }
    draw = random.Random(seed)
    seeds = [draw.randrange(2**63) for _ in range(repeats)]

    single = [kernel for kernel in kernels if on_gpu and not issubclass(operators[kernel.id], DistOperator)]
    on_one_device = each_on_a_device(
        lambda kernel, device: evaluate_kernel(kernel, operators[kernel.id], tasks, [device], seeds),
        single,
        devices,
    )
    for kernel, results in zip(single, on_one_device, strict=True):
        yield dataclasses.replace(unfilled[kernel.id], results=results)
    for (
        kernel
    ) in kernels:  # the others one at a time: a DistOperator's, and every one where no task needs a GPU
        if kernel not in single:
            results = evaluate_kernel(kernel, operators[kernel.id], tasks, devices, seeds)
            yield dataclasses.replace(unfilled[kernel.id], results=results)


def _testable_kernels(
    kernels: list[Kernel], operators: dict[str, type[Operator]], device: int
) -> list[Kernel]:
    """The kernels, but those for another arch than device's, or whose requires, or their operators', the
    installed libraries miss, or that can neither be built here nor are compiled ahead: a warning says why
    each is left out.
    """
    device_arch = arch(device)
    testable = []
    for kernel in kernels:
        reasons = unsatisfied_requirements(operators[kernel.id].requires) + unsatisfied_requirements(
            kernel.requires
        )
        reasons += missing_to_load(kernel)
        if kernel.arch != device_arch:
            reasons.append(f"it is for {kernel.arch}, the device is {device_arch}")
        if reasons:
            logger.warning("%s is not tested: %s", kernel.id, "; ".join(reasons))
        else:
            testable.append(kernel)
    if not testable:
        raise ValueError("no kernel can be tested here")
    return testable


def _check_criteria(operator: type[Operator]) -> None:
    """Raises unless the reference compares the tensors the function changes, each and no other: the
    Definition's mutable ones.
    """
    definition = operator.definition
    mutable = {
        name
        for name, arg in (definition.inputs | definition.outputs).items()
        if isinstance(arg, Tensor) and arg.mutable
    }
    compared = set(operator.reference.criteria)
    if compared != mutable:
        raise ValueError(
            f"{operator.name}: the reference compares {sorted(compared)},"
            f" the mutable tensors are {sorted(mutable)}"
        )


def _devices_needed(kernel: Kernel, operator: type[Operator]) -> int:
    """How many devices the kernel takes at once: of a DistOperator, the most ranks of its workloads."""
    return max(map(_ranks, kernel.workloads)) if issubclass(operator, DistOperator) else 1


def _trace_hashes(kernel: Kernel, operator: type[Operator]) -> dict[str, str]:
    """sha256 of each trace file the kernel's workloads name, by its path in the operator's directory: a trace
    changed, the workloads tested at it are to be tested again. The runtime does not look at them.
    """
    directory = Path(inspect.getfile(operator)).parent
    traces = sorted({trace for workload in kernel.workloads for trace in workload.traces})
    return {trace: hashlib.sha256((directory / trace).read_bytes()).hexdigest() for trace in traces}


def evaluate_kernel(
    kernel: Kernel, operator: type[Operator], tasks: list[Task], devices: list[int], seeds: list[int]
) -> tuple[WorkloadResult, ...]:
    """The kernel's result on each of its workloads: it goes through tasks in order, and through no more
    once a workload fails one. The tasks that need a GPU run in a new process on the first of devices, one
    after another, started at the first of them. Of a DistOperator the workloads of one number of ranks run
    together, in a process on each of that many devices, one torch.distributed group, between the setup
    and the teardown of the operator's reference and baseline; a workload's result is its ranks' merged.
    What a process raises, or its dying, fails its workloads on the task.
    """
    distributed = issubclass(operator, DistOperator)
    together: dict[int, list[int]] = {}  # the places in the kernel of the workloads run together, by ranks
    for place, workload in enumerate(kernel.workloads):
        together.setdefault(_ranks(workload) if distributed else 1, []).append(place)
    parts = {  # the kernel with those workloads alone
        ranks: dataclasses.replace(kernel, workloads=tuple(kernel.workloads[place] for place in places))
        for ranks, places in together.items()
    }
    processes: dict[int, Processes] = {}
    results: list[list[TaskResult]] = [[] for _ in kernel.workloads]
    passing = True
    try:
        for task in tasks:
            for ranks, places in together.items():
                if not task.needs_gpu:
                    task_results = task.run(parts[ranks], operator, seeds)
                else:
                    if ranks not in processes:
                        start = functools.partial(_setup, operator) if distributed else None
                        processes[ranks] = Processes(devices[:ranks], distributed, start)
                    outcome = processes[ranks].call(
                        functools.partial(task.run, parts[ranks], operator, seeds)
                    )
                    if isinstance(outcome, Exception):
                        failed = TaskResult(task=task.name, passed=False, metrics={}, reason=str(outcome))
                        task_results = [failed] * len(places)
                    elif distributed:
                        task_results = [_merged(of_ranks) for of_ranks in zip(*outcome, strict=True)]
                    else:
                        task_results = outcome[0]
                for place, result in zip(places, task_results, strict=True):
                    results[place].append(result)
            passing = not any(of_workload[-1].passed is False for of_workload in results)
            if not passing:
                break
        if passing and distributed:  # a kernel that failed is only killed: its processes may be stuck
            for group in processes.values():
                group.call(functools.partial(_teardown, operator))
    finally:
        for group in processes.values():
            group.close()
    return tuple(
        WorkloadResult(workload=workload, tasks=tuple(of_workload))
        for workload, of_workload in zip(kernel.workloads, results, strict=True)
    )


def _setup(operator: type[Operator]) -> None:
    assert issubclass(operator, DistOperator)
    operator.reference.setup()
    operator.baseline.setup()


def _teardown(operator: type[Operator]) -> None:
    assert issubclass(operator, DistOperator)
    operator.baseline.teardown()
    operator.reference.teardown()


def _merged(results: tuple[TaskResult, ...]) -> TaskResult:
    """One workload's result from each rank's: passed where every rank passed, each metric the largest of
    the ranks', so a time is the slowest rank's, and the reasons by rank.
    """

    def every(verdicts: list[bool | None]) -> bool | None:
        return None if None in verdicts else all(verdicts)

    return TaskResult(
        task=results[0].task,
        passed=every([result.passed for result in results]),
        baseline_passed=every([result.baseline_passed for result in results]),
        metrics={
            name: max(result.metrics[name] for result in results)
            for name in results[0].metrics
            if all(name in result.metrics for result in results)
        },
        reason="; ".join(f"rank {i}: {result.reason}" for i, result in enumerate(results) if result.reason)
        or None,
    )


def _ranks(workload: Workload) -> int:
    ranks = workload.axes["ranks"]
    assert isinstance(ranks, FixedValue)  # DistOperator.workload_from_json sees to it
    return ranks.size
