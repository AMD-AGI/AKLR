# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


def _shuffle(weight: torch.Tensor) -> torch.Tensor:
    groups, n, k = weight.shape
    tiles = weight.view(groups, n // 16, 16, k // 32, 2, 16)
    return tiles.permute(0, 1, 3, 4, 2, 5).reshape(groups, n, k)


def _quantize(
    shape: tuple[int, int, int],
    row_blocks: int,
    col_blocks: int,
    scale_dtype: torch.dtype,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vary the magnitude along K and round each block's scale up to a power of two."""
    batch, rows, cols = shape
    if rows == 0:
        values = torch.empty(shape, dtype=torch.float8_e4m3fn)
        return values, torch.empty((batch, row_blocks, col_blocks), dtype=scale_dtype)
    blocks = torch.randn(
        batch,
        row_blocks,
        rows // row_blocks,
        col_blocks,
        cols // col_blocks,
        dtype=torch.float32,
        generator=generator,
    )
    amplitude = torch.exp2(torch.randint(-4, 4, (col_blocks, 1), generator=generator).float())
    blocks = (blocks * amplitude).bfloat16().float()
    limit = torch.finfo(torch.float8_e4m3fn).max
    scale = blocks.abs().amax(dim=(2, 4), keepdim=True).clamp_min(1e-8) / limit
    exponent = torch.ceil(torch.log2(scale))
    values = (blocks / torch.exp2(exponent)).clamp(-limit, limit).to(torch.float8_e4m3fn)
    codes = (exponent + 127).to(torch.uint8).reshape(batch, row_blocks, col_blocks)
    return values.view(shape), codes.view(scale_dtype)


class BatchedGemmA8W8MxscaleInitializer(Initializer):
    """Generate FP8 activations and weights with separate E8M0 scale grids."""

    preshuffled = False

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{workload.operator} expects fixed workloads without traces")
        sizes = {name: axis.size for name, axis in workload.axes.items() if isinstance(axis, FixedValue)}
        dtypes = {
            name: value.dtype
            for name, value in workload.inputs.items()
            if isinstance(value, TensorValue) and value.dtype is not None
        }
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        m, g, n, k = sizes["m"], sizes["g"], sizes["n"], sizes["k"]
        x, x_scale = _quantize((m, g, k), g, sizes["k_blocks"], dtypes["x_scale"], generator)
        weight, w_scale = _quantize(
            (g, n, k), sizes["n_blocks"], sizes["k_blocks"], dtypes["w_scale"], generator
        )
        if self.preshuffled:
            weight = _shuffle(weight)
        return [{"x": x, "wo_a": weight, "x_scale": x_scale, "w_scale": w_scale, **scalars}]


class BatchedGemmA8W8MxscaleBpreshuffleInitializer(BatchedGemmA8W8MxscaleInitializer):
    """Shuffle each group's FP8 weight, keeping both scale grids in logical order."""

    preshuffled = True
