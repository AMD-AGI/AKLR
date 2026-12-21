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

# The standard deviation each drawn tensor of the 16-bit GEMM has. Activations N(0, 1) and weights
# N(0, 0.02), as the fp8 GEMMs'.
STDS_16 = {"A": 1.0, "B": 0.02, "bias": 1.0}


class GemmA16W16Initializer(Initializer):
    """One group at each point the workload is made at (_sizes). A, B and bias are drawn (STDS_16) and out
    is a buffer of zeros, each in the dtype the workload passes it; a tensor the workload does not pass is
    None; a scalar is as the workload has it. The workload must write every input.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        unwritten = sorted(set(self.definition.inputs) - set(workload.inputs))
        if unwritten:
            raise ValueError(f"a workload of {workload.operator} must write every input: {unwritten} are not")
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        groups = []
        for sizes in _sizes(workload):
            group: dict[str, Any] = {}
            for name, arg in self.definition.inputs.items():  # in its order, so a seed draws the same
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
    """The sizes of the axes at each point the workload is made at: its own if fixed in full, else the fixed
    ones with each point of its traces, files beside this one giving the sizes of the axes written as ranges,
    such as [{"m": 17}, {"m": 25}].
    """
    fixed = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
    if not workload.traces:  # so fixed in full, which Operator.workload_from_json sees to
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
