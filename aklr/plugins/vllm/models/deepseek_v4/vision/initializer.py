# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Tensor, TensorValue, Workload


class VisionInitializer(Initializer):
    """The inputs of a block of the vision tower or of the aligner. A linear layer's weight, a 2-D tensor
    named *weight, is drawn as N(0, 1 / its columns), so the layer's output is of the size of its input; any
    other tensor as N(0, 1). The scalars are as the workload writes them. One group, of a workload fixed in
    full without a trace.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        missing = set(self.definition.inputs) - set(workload.inputs)
        if missing:
            raise ValueError(f"{workload.operator}: a workload writes every input, not {sorted(missing)}")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        inputs: dict[str, Any] = {}
        for name, arg in self.definition.inputs.items():  # its order, so the seed draws the same
            value = workload.inputs[name]
            if isinstance(value, ScalarValue):
                inputs[name] = value.value
            elif isinstance(value, TensorValue) and isinstance(arg, Tensor) and value.dtype is not None:
                shape = [sizes[axis.name] for axis in arg.shape]
                is_linear_weight = name.endswith("weight") and len(shape) == 2
                scale = 1 / math.sqrt(shape[1]) if is_linear_weight else 1.0
                inputs[name] = (torch.randn(shape, generator=generator) * scale).to(value.dtype)
            else:
                inputs[name] = None
        return [inputs]
