# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar

from aklr.core.kernel import Kernel, TaskResult
from aklr.core.operator import Operator, Workload


class Task(ABC):
    """One check of a kernel, minding only itself: which kernels go through it, in which process and on
    which device, is the runner's to decide.
    """

    name: ClassVar[str]
    needs_gpu: ClassVar[bool] = True  # False for a task that runs no kernel

    @abstractmethod
    def run(self, kernel: Kernel, operator: type[Operator], seeds: list[int]) -> list[TaskResult]:
        """A result per workload of the kernel, which is of operator. seeds make the inputs, a group or
        more each. A task that needs a GPU is called in a process whose default device is the kernel's.
        """


def input_groups(operator: type[Operator], workload: Workload, seeds: list[int]) -> list[dict[str, Any]]:
    """The groups of inputs the operator's Initializer makes for workload, from each seed."""
    return [group for seed in seeds for group in operator.inputs_from_workload(workload, seed)]


def call(operator: type[Operator], fn: Callable[..., Any], group: dict[str, Any]) -> dict[str, Any]:
    """fn called as the operator's function, on its own copy of a group of inputs: every input and output by
    name after it ran, as Reference.check takes them. The copy is the group as it was made: each tensor's
    strides, offset and storage, the storage tensors share, their marks.
    """
    copied = copy.deepcopy(group)
    return copied | outputs(operator, fn(**copied))


def outputs(operator: type[Operator], returned: Any) -> dict[str, Any]:
    """What the operator's function returned, by the Definition's outputs. An output not returned is None:
    each one where it returns nothing, those after the last where it returns fewer. Raises where an output
    that is None is not optional, or more are returned than the Definition has.
    """
    defined = operator.definition.outputs
    values = () if returned is None else returned if isinstance(returned, tuple) else (returned,)
    if len(values) > len(defined):
        raise ValueError(f"{len(values)} outputs are returned, the definition has {len(defined)}")
    values += (None,) * (len(defined) - len(values))
    for (name, output), value in zip(defined.items(), values, strict=True):
        if value is None and not output.optional:
            raise ValueError(f"output {name!r} is not returned, and is not optional")
    return dict(zip(defined, values, strict=True))
