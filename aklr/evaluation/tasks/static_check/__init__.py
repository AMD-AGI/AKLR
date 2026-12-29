# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Checks an operator, and a kernel's sources, without running them. A rule is a subclass of OperatorCheck or
of KernelCheck, in a file here named after what it reads. All are found: a new one is only to be written.
"""

import importlib
import pkgutil

from aklr.core.kernel import Kernel, TaskResult
from aklr.core.operator import Operator
from aklr.evaluation.tasks.base import Task
from aklr.evaluation.tasks.static_check.base import KernelCheck, OperatorCheck

for _file in pkgutil.iter_modules(__path__, f"{__name__}."):  # importing a file defines its rules
    importlib.import_module(_file.name)


class StaticCheckTask(Task):
    """Every rule for a kernel's sources. It runs none of their code and needs no GPU, so it goes first."""

    name = "static_check"
    needs_gpu = False

    def run(self, kernel: Kernel, operator: type[Operator], seeds: list[int]) -> list[TaskResult]:
        found = [what for rule in KernelCheck.__subclasses__() for what in rule().check(kernel, operator)]
        result = TaskResult(task=self.name, passed=not found, metrics={}, reason="; ".join(found) or None)
        return [result] * len(kernel.workloads)


def check_operator(operator: type[Operator]) -> list[str]:
    """What is wrong with an operator, by every rule for one."""
    found = []
    for rule in OperatorCheck.__subclasses__():
        try:
            for what in rule().check(operator):
                found.append(what)  # one at a time: what a rule tells before it raises is kept
        except Exception as e:  # noqa: BLE001 - what an operator's own code raises is the finding
            found.append(f"{rule.__name__}: {type(e).__name__}: {e}")
    return found
