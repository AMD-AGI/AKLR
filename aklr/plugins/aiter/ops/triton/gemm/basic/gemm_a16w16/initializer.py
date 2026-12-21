# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import (
    FixedValue,
    Initializer,
    RangeValue,
    ScalarValue,
    Tensor,
    TensorValue,
    Workload,
)

STDS_16 = {"x": 1.0, "w": 0.02, "bias": 1.0}


class GemmA16W16ActivationInitializer(Initializer):
    """One group at each point the workload is made at (_sizes). x, w and bias are drawn (STDS_16) and y
    is a buffer of zeros when passed; a tensor the workload does not pass is None; a scalar is as the
    workload has it. The workload must write every input.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        unwritten = sorted(set(self.definition.inputs) - set(workload.inputs))
        if unwritten:
            raise ValueError(f"a workload of {workload.operator} must write every input: {unwritten} are not")
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        groups = []
        for sizes in _sizes(workload):
            group: dict[str, Any] = {}
            for name, arg in self.definition.inputs.items():
                value = workload.inputs[name]
                if isinstance(value, ScalarValue):
                    group[name] = value.value
                elif isinstance(arg, Tensor) and isinstance(value, TensorValue) and value.dtype is not None:
                    shape = [sizes[axis.name] for axis in arg.shape]
                    if name in STDS_16:
                        drawn = torch.randn(shape, generator=generator) * STDS_16[name]
                        group[name] = drawn.to(value.dtype)
                    else:
                        group[name] = torch.zeros(shape, dtype=value.dtype)
                else:
                    group[name] = None
            groups.append(group)
        return groups


def _sizes(workload: Workload) -> list[dict[str, int]]:
    fixed = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
    if not workload.traces:
        return [fixed]
    ranges = {name for name, value in workload.axes.items() if isinstance(value, RangeValue)}
    sizes = []
    for trace in workload.traces:
        for point in json.loads((Path(__file__).parent / trace).read_text()):
            if set(point) != ranges:
                raise ValueError(
                    f"{trace}: {point} names {sorted(point)}, not the ranges' axes {sorted(ranges)}"
                )
            sizes.append(fixed | point)
    return sizes
