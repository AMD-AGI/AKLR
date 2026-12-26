# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


def _random_inputs(
    workload: Workload, seed: int, shapes: Mapping[str, tuple[str, ...]], made_by: str
) -> dict[str, Any]:
    """Each tensor of shapes as N(0, 1) in the workload's dtype, or None where the workload passes none, and
    the scalars the workload writes, for a workload fixed in full.
    """
    if workload.traces:
        raise ValueError(f"{workload.operator}: {made_by} makes fixed workloads only")
    sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
    generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
    inputs: dict[str, Any] = {}
    for name, shape in shapes.items():
        value = workload.inputs[name]
        if not isinstance(value, TensorValue):
            raise ValueError(f"{workload.operator}: {name} must be written as a tensor")
        if value.dtype is None:
            inputs[name] = None
        else:
            inputs[name] = torch.randn(*(sizes[axis] for axis in shape), generator=generator).to(value.dtype)
    scalars = {name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)}
    return inputs | scalars


class MoERunnerRoutedScaleInitializer(Initializer):
    """shared_output, where the workload passes one, and fused_output as N(0, 1), of the order of a MoE's
    output before its scale, and the scale and mode the workload writes.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        shapes = {"fused_output": ("m", "f"), "shared_output": ("m", "s")}
        return [_random_inputs(workload, seed, shapes, type(self).__name__)]


class MoERunnerZeroExpertOutputInitializer(Initializer):
    """result and zero_expert_output as N(0, 1)."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        shapes = {"result": ("m", "h"), "zero_expert_output": ("m", "h")}
        return [_random_inputs(workload, seed, shapes, type(self).__name__)]
