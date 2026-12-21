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
    TensorValue,
    Workload,
)

PADDING = 256  # the bytes vLLM leaves after each row of an fp8 weight on ROCm


def spread(t: torch.Tensor, rows: int, generator: torch.Generator) -> torch.Tensor:
    """t with each rows x 128 block times its own factor in [1/4, 4]."""
    r, c = t.shape
    factor = 4 ** (2 * torch.rand(-(-r // rows), -(-c // 128), generator=generator) - 1)
    return t * factor.repeat_interleave(rows, 0).repeat_interleave(128, 1)[:r, :c]


def quantize(
    t: torch.Tensor, rows: int, dtype: torch.dtype, scale_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """t in dtype with one scale per rows x 128 block."""
    r, c = t.shape
    padded = torch.nn.functional.pad(t, (0, -c % 128, 0, -r % rows))
    blocks = padded.view(padded.shape[0] // rows, rows, padded.shape[1] // 128, 128)
    scale = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12) / torch.finfo(dtype).max
    full = scale.repeat_interleave(rows, 0).repeat_interleave(128, 1)[:r, :c]
    return (t / full).to(dtype), scale.to(scale_dtype)


class GemmA8W8BlockscaleOutInitializer(Initializer):
    """Block-scaled fp8 inputs for triton's gemm_a8w8_blockscale (x, w, x_scale, w_scale, y, ...), with
    vLLM's 256-byte row-padded weight variant where w's row size is a multiple of 512 bytes.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        dtypes = {
            name: value.dtype
            for name, value in workload.inputs.items()
            if isinstance(value, TensorValue) and value.dtype is not None
        }
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        y_dtype = dtypes.get("y")
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        groups = []
        for sizes in _sizes(workload):
            m, n, k = sizes["m"], sizes["n"], sizes["k"]
            x = spread(torch.randn(m, k, generator=generator), 1, generator)
            w = spread(torch.randn(n, k, generator=generator) * 0.02, 128, generator)
            xq, x_scale = quantize(x, 1, dtypes["x"], dtypes["x_scale"])
            wq, w_scale = quantize(w, 128, dtypes["w"], dtypes["w_scale"])
            y = None if y_dtype is None else torch.zeros(m, n, dtype=y_dtype)
            base = {"x": xq, "w": wq, "x_scale": x_scale, "w_scale": w_scale, "y": y} | scalars
            groups.append(base)
            if wq.shape[1] * wq.element_size() % 512 == 0:
                padded = torch.nn.functional.pad(wq, (0, PADDING))[:, :-PADDING]
                y_pad = None if y_dtype is None else torch.zeros(m, n, dtype=y_dtype)
                groups.append(base | {"w": padded, "y": y_pad})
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
