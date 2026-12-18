# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable
from typing import Any

import torch

from aklr.core.kernel import Kernel, TaskResult, build
from aklr.core.operator import Operator, Workload
from aklr.core.runtime import torch_custom_op
from aklr.evaluation.tasks.base import Task, call, input_groups

NOT_CHECKED = (
    "not checked: the runtime makes no custom op of this operator, so compiled code runs the engine's own"
    " function"
)


class TorchCompileTask(Task):
    """The kernel called from code torch.compile compiled, as vLLM's is. Its function is made a torch custom
    op as the runtime makes the operator's (torch_custom_op), the compiler learning its outputs from
    Operator.infer_outputs; a function calling it is compiled whole and run on each group of inputs, and
    the result judged by the reference. So a kernel fails whose outputs are not what infer_outputs gives, or
    that is wrong when called so. The function is compiled anew for each group: the compiler gives up on
    one it has compiled for too many kinds of call. An operator the runtime makes no custom op of passes:
    compiled code runs the engine's own there.
    """

    name = "torch_compile"

    def run(self, kernel: Kernel, operator: type[Operator], seeds: list[int]) -> list[TaskResult]:
        function = build(kernel)
        try:
            op = torch_custom_op(operator, function, f"{operator.name}_{kernel.id}")
        except NotImplementedError:  # an operator the runtime refuses to make one of
            op = None
        if op is None:
            passed = TaskResult(task=self.name, passed=True, metrics={}, reason=NOT_CHECKED)
            return [passed] * len(kernel.workloads)
        return [_check_workload(operator, op, workload, seeds) for workload in kernel.workloads]


def _check_workload(
    operator: type[Operator], op: Callable[..., Any], workload: Workload, seeds: list[int]
) -> TaskResult:
    reference = operator.reference()
    failures = []
    for i, group in enumerate(input_groups(operator, workload, seeds)):
        torch.compiler.reset()
        compiled = torch.compile(lambda **kwargs: op(**kwargs), fullgraph=True)  # no break around the op
        try:
            check = reference.check(call(operator, compiled, group), call(operator, reference.run, group))
            failures += [f"group {i}: {name}: {failure}" for name, failure in check.failures.items()]
        except Exception as e:  # noqa: BLE001 - a kernel that cannot be compiled around fails the group
            failures.append(f"group {i}: {type(e).__name__}: {str(e)[:500]}")  # the compiler's run to pages
    return TaskResult(
        task=TorchCompileTask.name, passed=not failures, metrics={}, reason="; ".join(failures) or None
    )
