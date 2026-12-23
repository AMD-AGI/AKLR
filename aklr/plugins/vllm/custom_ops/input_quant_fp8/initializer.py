# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload

# scale_ub for a workload that passes one: below the absmax of most rows of a few hundred N(0, 1) values,
# so the cap is reached
SCALE_UB = 2.0


class QuantFP8Initializer(Initializer):
    """x as N(0, 1), no scale, scale_ub as SCALE_UB where the workload passes one, and the scalars the
    workload writes, for a workload fixed in full.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise ValueError(f"{workload.operator}: {type(self).__name__} makes fixed workloads only")
        x_value, scale_value, bound_value = (workload.inputs[name] for name in ("x", "scale", "scale_ub"))
        if not isinstance(x_value, TensorValue) or x_value.dtype is None:
            raise ValueError(f"{workload.operator}: x must be written as a tensor of a dtype")
        if scale_value != TensorValue(dtype=None):
            raise ValueError(f"{workload.operator}: scale must be written as not passed, as for dynamic")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        x = torch.randn(sizes["m"], sizes["n"], generator=generator).to(x_value.dtype)
        passed = isinstance(bound_value, TensorValue) and bound_value.dtype is not None
        scale_ub = torch.tensor(SCALE_UB, dtype=torch.float32) if passed else None
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        return [{"x": x, "scale": None, "scale_ub": scale_ub} | scalars]
