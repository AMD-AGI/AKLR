# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
from collections.abc import Callable
from typing import Any

import torch

from aklr.core.kernel import Kernel, TaskResult, build
from aklr.core.operator import Operator, Workload
from aklr.evaluation.tasks.base import Task, call, input_groups, outputs


class CudagraphTask(Task):
    """The kernel in a CUDA graph, as the engines run a decode step: Python runs once, when the graph is
    captured, and a replay runs what was captured on whatever the tensors then hold. For each group of
    inputs the kernel is called once plainly, as the engines warm up, then captured; the graph is replayed
    on the group's own values and on those of another group of the same fingerprint, copied into the
    tensors captured, and each replay is judged by the reference. So a kernel fails that cannot be
    captured, goes by a value it read when captured, or does not write into the tensors of the call
    captured; an output that is also an input must be returned as the tensor given.
    """

    name = "cudagraph"

    def run(self, kernel: Kernel, operator: type[Operator], seeds: list[int]) -> list[TaskResult]:
        function = build(kernel)
        return [_check_workload(operator, function, workload, seeds) for workload in kernel.workloads]


def _check_workload(
    operator: type[Operator], function: Callable[..., Any], workload: Workload, seeds: list[int]
) -> TaskResult:
    # one seed more, so that every group has another of its fingerprint to take values from
    groups = input_groups(operator, workload, [*seeds, seeds[-1] + 1])
    fingerprints = [operator.fingerprint(group) for group in groups]
    reference = operator.reference()
    failures = []
    for i, group in enumerate(groups):
        same = [j for j, fingerprint in enumerate(fingerprints) if fingerprint == fingerprints[i]]
        other = same[(same.index(i) + 1) % len(same)]  # the next of them, the first after the last
        try:
            call(operator, function, group)
            captured = copy.deepcopy(group)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                returned = outputs(operator, function(**captured))
            for name in returned.keys() & captured.keys():
                given, back = captured[name], returned[name]
                if given is not None and back is not None and back is not given:
                    raise ValueError(f"{name} is returned as another tensor than the one given")
            for j in (i, other):
                _replay(graph, captured, returned, groups[j])
                check = reference.check(captured | returned, call(operator, reference.run, groups[j]))
                failures += [
                    f"group {i}, replayed on group {j}: {name}: {failure}"
                    for name, failure in check.failures.items()
                ]
        except Exception as e:  # noqa: BLE001 - a kernel that cannot be captured or replayed fails the group
            failures.append(f"group {i}: {type(e).__name__}: {e}")
    return TaskResult(
        task=CudagraphTask.name, passed=not failures, metrics={}, reason="; ".join(failures) or None
    )


def _replay(
    graph: torch.cuda.CUDAGraph, captured: dict[str, Any], returned: dict[str, Any], values: dict[str, Any]
) -> None:
    """The graph replayed on values: each tensor's copied into the one captured, so an input the call writes
    is as given again; an output that is no input filled with NaN first, a replay that leaves it unwritten
    found.
    """
    for name, value in values.items():
        if isinstance(value, torch.Tensor):
            captured[name].copy_(value)
    for name, value in returned.items():
        if name not in captured and value is not None and value.is_floating_point():
            value.fill_(float("nan"))
    graph.replay()
