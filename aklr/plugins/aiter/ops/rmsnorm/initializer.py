# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Tensor, TensorValue, Workload


class RmsNormInitializer(Initializer):
    """Draw normal activations and residuals, and log-uniform weights between 0.5 and about 1.5."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{workload.operator} expects fixed workloads without traces")
        sizes = {name: axis.size for name, axis in workload.axes.items() if isinstance(axis, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        group: dict[str, Any] = {}
        for name, arg in self.definition.inputs.items():
            value = workload.inputs[name]
            if isinstance(value, ScalarValue):
                group[name] = value.value
            elif isinstance(arg, Tensor) and isinstance(value, TensorValue):
                shape = [sizes[axis.name] for axis in arg.shape]
                if arg.mutable:
                    group[name] = torch.zeros(shape, dtype=value.dtype)
                elif name == "weight":
                    group[name] = (
                        torch.empty(shape).uniform_(-1, 0.58, generator=generator).exp2_().to(value.dtype)
                    )
                else:
                    group[name] = torch.randn(shape, generator=generator).to(value.dtype)
        return [group]
