# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, RangeValue, ScalarValue, TensorValue, Workload

BLOCK = 32  # values a scale is of


def spread(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """x with each BLOCK of a row times a factor of its own in [1/4, 4], so that blocks' scales differ and a
    kernel reading another block's scale fails.
    """
    factor = 4 ** (2 * torch.rand(x.shape[0], x.shape[1] // BLOCK, generator=generator) - 1)
    return x * factor.repeat_interleave(BLOCK, dim=1)


def mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x in MXFP8: fp8 e4m3 values, and per BLOCK of a row the byte of their scale 2**(byte - 127), the
    least power of two that takes the block's largest to 448 at the most.
    """
    blocks = x.unflatten(-1, (-1, BLOCK))
    exponent = torch.ceil(torch.log2(blocks.abs().amax(dim=-1) / 448)).clamp(-127, 127)
    values = (blocks / torch.exp2(exponent).unsqueeze(-1)).to(torch.float8_e4m3fn)
    return values.flatten(-2), (exponent + 127).to(torch.uint8)


class DotScaledMxfp8LinearInitializer(Initializer):
    """A group of inputs at each point the workload is made at: its own sizes if fixed in full, else the fixed
    ones with each point of its traces, files beside this one giving the sizes of the axes written as ranges,
    such as [{"m": 19}, {"m": 23}]. The activations are N(0, 1) and the weights N(0, 1 / k), so that out is
    about 1, each block spread in magnitude.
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
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        groups = []
        for sizes in points or [fixed]:  # no trace: fixed in full
            m, n, k = sizes["m"], sizes["n"], sizes["k"]
            weight, weight_scale = mxfp8(spread(torch.randn(n, k, generator=generator) / k**0.5, generator))
            x = spread(torch.randn(m, k, generator=generator), generator)
            tensors = {"input": x, "weight": weight, "weight_scale": weight_scale}
            inputs: dict[str, Any] = {}
            for name, value in workload.inputs.items():
                if isinstance(value, ScalarValue):
                    inputs[name] = value.value
                elif isinstance(value, TensorValue):
                    inputs[name] = None if value.dtype is None else tensors[name].to(value.dtype)
            groups.append(inputs)
        return groups
