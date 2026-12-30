# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import math
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, RangeValue, ScalarValue, Tensor, TensorValue, Workload


class ConvLayerInitializer(Initializer):
    """x N(0, 1), weight and bias as torch.nn.Conv2d and Conv3d initialize them, as in vLLM's test."""

    # A trace is a file of the sizes of the axes the workload leaves open: [{"batch": 1024}].

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        missing = set(self.definition.inputs) - set(workload.inputs)
        if missing:
            raise ValueError(f"{workload.operator}: a workload writes every input, not {sorted(missing)}")
        fixed = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        ranges = {name for name, value in workload.axes.items() if isinstance(value, RangeValue)}
        points = []
        for trace in workload.traces:
            for point in json.loads((Path(__file__).parent / trace).read_text()):
                if set(point) != ranges:
                    raise ValueError(
                        f"{trace}: {point} names {sorted(point)}, not the ranges' axes {sorted(ranges)}"
                    )
                points.append(fixed | point)
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        groups = []
        for sizes in points or [fixed]:  # no trace: fixed in full, which Operator.workload_from_json sees to
            weight_axes = [
                axis for axis in sizes if axis == "group_in_channels" or axis.startswith("kernel_")
            ]
            fan_in = math.prod(sizes[axis] for axis in weight_axes)
            bound = fan_in**-0.5
            inputs: dict[str, Any] = {}
            for name, arg in self.definition.inputs.items():  # its order, so the seed draws the same
                value = workload.inputs[name]
                if isinstance(value, ScalarValue):
                    inputs[name] = value.value
                elif isinstance(value, TensorValue) and isinstance(arg, Tensor) and value.dtype is not None:
                    shape = [sizes[axis.name] for axis in arg.shape]
                    if name == "x":
                        values = torch.randn(shape, generator=generator)
                    else:
                        values = (2 * torch.rand(shape, generator=generator) - 1) * bound
                    inputs[name] = values.to(value.dtype)
                else:
                    inputs[name] = None
            groups.append(inputs)
        return groups
