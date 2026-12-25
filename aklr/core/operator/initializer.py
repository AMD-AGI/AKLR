# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator.definition import Definition, Tensor
from aklr.core.operator.utils import Hashed
from aklr.core.operator.workload import FixedValue, ScalarValue, TensorValue, Workload


class Initializer(Hashed):
    """Makes a workload's test inputs: one group or more, each holding every input by name. An operator's
    own overrides generate; Operator.inputs_from_workload checks what it makes.
    """

    def __init__(self, definition: Definition) -> None:
        self.definition = definition

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        """At least one group of inputs, the same for the same seed. By default one group, for a workload
        fixed in full without a trace: each scalar its value, each floating-point tensor random on the
        default device. Raises NotImplementedError for what it cannot make.
        """
        if workload.traces:
            raise NotImplementedError(
                f"{type(self).__name__} makes only a workload fixed in full without a trace;"
                " override generate"
            )
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        inputs: dict[str, Any] = {}
        for name, arg in self.definition.inputs.items():  # its order, so the seed draws the same
            value = workload.inputs[name]
            if isinstance(value, ScalarValue):
                inputs[name] = value.value
            elif isinstance(value, TensorValue) and isinstance(arg, Tensor):
                if value.dtype is None:
                    inputs[name] = None
                elif value.dtype.is_floating_point:
                    shape = [sizes[axis.name] for axis in arg.shape]
                    inputs[name] = torch.randn(shape, generator=generator).to(value.dtype)
                else:
                    raise NotImplementedError(
                        f"{type(self).__name__} cannot make {name} of {value.dtype}; override generate"
                    )
        return [inputs]
