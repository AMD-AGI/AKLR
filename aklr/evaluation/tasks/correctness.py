# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import inspect
from collections.abc import Callable
from typing import Any

from aklr.core.kernel import Kernel, TaskResult, build
from aklr.core.operator import Operator, Scalar, Workload
from aklr.evaluation.tasks.base import Task, call, input_groups, outputs


class CorrectnessTask(Task):
    """The kernel against the reference on each group of inputs, and the baseline as well: a baseline that
    disagrees with the reference, or raises, is recorded and reported, someone to find out what is wrong; the
    kernel is judged all the same. A kernel also fails whose function, as built, does not take the operator's
    inputs, or leaves one out at another value than the operator does; and one that returns its outputs in
    another form than the baseline, which is the engine's own function: the engine unpacks what it is given.
    """

    name = "correctness"

    def run(self, kernel: Kernel, operator: type[Operator], seeds: list[int]) -> list[TaskResult]:
        function = build(kernel)
        _check_signature(operator, function)
        return [_check_workload(operator, function, workload, seeds) for workload in kernel.workloads]


def _check_signature(operator: type[Operator], function: Callable[..., Any]) -> None:
    """Raises unless the kernel's function takes the operator's inputs, by name and in order, and leaves out
    each the operator may, at the same value. The tasks pass a kernel every input, by name; an engine
    passes it what it passes its own function, some by position and some left out.
    """
    parameters = inspect.signature(function).parameters
    inputs = operator.definition.inputs
    if list(parameters) != list(inputs):
        raise ValueError(
            f"the kernel's function takes {', '.join(parameters)}, not the operator's inputs, by name and in"
            f" order: {', '.join(inputs)}"
        )
    for name, arg in inputs.items():
        if not arg.optional:
            continue
        default = arg.default if isinstance(arg, Scalar) else None
        given = parameters[name].default
        if given is inspect.Parameter.empty:
            raise ValueError(f"the kernel's function must leave {name} out at {default!r}, as the operator")
        if given != default:
            raise ValueError(
                f"the kernel's function leaves {name} out at {given!r}, the operator at {default!r}"
            )


def _check_workload(
    operator: type[Operator], function: Callable[..., Any], workload: Workload, seeds: list[int]
) -> TaskResult:
    reference, baseline = operator.reference(), operator.baseline()
    failures, baseline_failures = [], []
    for i, group in enumerate(input_groups(operator, workload, seeds)):
        expected = call(operator, reference.run, group)
        kernel_form = None
        try:
            actual, kernel_form = _call(operator, function, group)
        except Exception as e:  # noqa: BLE001 - a kernel that raises fails the group
            failures.append(f"group {i}: {type(e).__name__}: {e}")
        else:
            check = reference.check(actual, expected)
            failures += [f"group {i}: {name}: {failure}" for name, failure in check.failures.items()]
        try:
            theirs, baseline_form = _call(operator, baseline.run, group)
            baseline_check = reference.check(theirs, expected)
        except Exception as e:  # noqa: BLE001 - the engine's own code fails here: to be looked into
            baseline_failures.append(f"group {i}: the baseline raised {type(e).__name__}: {e}")
            continue
        if kernel_form not in (None, baseline_form):
            failures.append(f"group {i}: returns {kernel_form}, the baseline {baseline_form}")
        baseline_failures += [
            f"group {i}: the baseline's {name}: {failure}"
            for name, failure in baseline_check.failures.items()
        ]
    return TaskResult(
        task=CorrectnessTask.name,
        passed=not failures,
        baseline_passed=not baseline_failures,
        metrics={},
        reason="; ".join(failures + baseline_failures) or None,
    )


def _call(
    operator: type[Operator], fn: Callable[..., Any], group: dict[str, Any]
) -> tuple[dict[str, Any], str]:
    """What call gives, and the form fn returned its outputs in."""
    copied = copy.deepcopy(group)
    returned = fn(**copied)
    form = "one value"
    if returned is None:
        form = "nothing"
    elif isinstance(returned, tuple):
        form = f"a tuple of {len(returned)}"
    return copied | outputs(operator, returned), form
