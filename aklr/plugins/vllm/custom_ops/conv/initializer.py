# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import math
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, RangeValue, ScalarValue, Tensor, TensorValue, Workload


class ConvLayerInitializer(Initializer):
    """x as N(0, 1), weight and bias as U(-1 / sqrt(fan_in), 1 / sqrt(fan_in)), fan_in the weight's
    elements per output channel: torch.nn.Conv2d and Conv3d's own initialization, drawn in float32 and cast,
    as vLLM v0.35.0's tests/model_executor/layers/test_conv.py L21-L30 and L51-L65 build their inputs. A
    bias the workload writes as no tensor is None, and the scalars are as it writes them. One group of
    inputs at each point the workload is made at: its own sizes if fixed in full, else the fixed ones with
    each point of its traces, files beside this one giving the sizes of the axes written as ranges, such as
    [{"batch": 1024}, {"batch": 4096}].
    """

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
