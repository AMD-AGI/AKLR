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
    Scalar,
    ScalarValue,
    Tensor,
    TensorValue,
    Workload,
)


class ActivationInitializer(Initializer):
    """The first input as N(0, 1) in the workload's dtype, else its first allowed one, and each scalar as
    the workload has it, else its default, at each point the workload is made at: its own sizes if fixed in
    full, else the fixed ones with each point of its traces, files beside this one giving the sizes of the
    axes written as ranges, such as [{"m": 17}, {"m": 25}].
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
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
        name, x = next(iter(self.definition.inputs.items()))
        if not isinstance(x, Tensor):
            raise TypeError(f"{type(self).__name__} makes {name} as a tensor, not {type(x).__name__}")
        dtype = workload.inputs.get(name, TensorValue(dtype=x.dtypes[0]))
        if not isinstance(dtype, TensorValue) or dtype.dtype is None:
            raise ValueError(f"{workload.operator}: {name} must be written as a tensor of a dtype")
        scalars = {}
        for scalar_name, arg in self.definition.inputs.items():
            if isinstance(arg, Scalar):
                value = workload.inputs.get(scalar_name)
                if isinstance(value, ScalarValue):
                    scalars[scalar_name] = value.value
                elif arg.optional or arg.default is not None:
                    scalars[scalar_name] = arg.default
                else:
                    raise ValueError(
                        f"{workload.operator}: write {scalar_name} in the workload, it has no default"
                    )
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        return [
            {name: torch.randn(sizes["m"], sizes["n"], generator=generator).to(dtype.dtype)} | scalars
            for sizes in points or [fixed]  # no trace: fixed in full
        ]


class XieluInitializer(ActivationInitializer):
    """input as ActivationInitializer makes it, and the parameters and buffers vLLM's XIELU builds by
    default: alpha_p_init and alpha_n_init 0.8, beta 0.5, eps -1e-6, in input's dtype.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        groups = super().generate(workload, seed)
        for group in groups:
            dtype = group["input"].dtype
            device = group["input"].device
            alpha_p = torch.tensor(0.8, dtype=dtype, device=device)
            alpha_n = torch.tensor(0.8 - 0.5, dtype=dtype, device=device)
            group["alpha_p"] = torch.log(torch.exp(alpha_p) - 1).unsqueeze(0)
            group["alpha_n"] = torch.log(torch.exp(alpha_n) - 1).unsqueeze(0)
            group["beta"] = torch.tensor(0.5, dtype=dtype, device=device)
            group["eps"] = torch.tensor(-1e-6, dtype=dtype, device=device)
        return groups
