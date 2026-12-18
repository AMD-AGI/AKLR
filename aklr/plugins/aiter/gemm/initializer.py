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

PADDING = 256  # the bytes vLLM leaves after each row of an fp8 weight on ROCm
# The standard deviation each drawn tensor of the 16-bit GEMM has. Activations N(0, 1) and weights
# N(0, 0.02), as the fp8 GEMMs'.
STDS_16 = {"A": 1.0, "B": 0.02, "bias": 1.0}


def shuffle(w: torch.Tensor) -> torch.Tensor:
    """shuffle_weight(w, layout=(16, 16)) for a one-byte dtype."""
    n, k = w.shape
    return w.view(n // 16, 16, k // 32, 2, 16).permute(0, 2, 3, 1, 4).reshape(n, k)


def spread(t: torch.Tensor, rows: int, generator: torch.Generator) -> torch.Tensor:
    """t with each rows x 128 block times its own factor in [1/4, 4], so blocks' scales differ and a
    kernel reading the wrong block's scale fails.
    """
    r, c = t.shape
    factor = 4 ** (2 * torch.rand(-(-r // rows), -(-c // 128), generator=generator) - 1)
    return t * factor.repeat_interleave(rows, 0).repeat_interleave(128, 1)[:r, :c]


def quantize(
    t: torch.Tensor, rows: int, dtype: torch.dtype, scale_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """t in dtype with one scale per rows x 128 block, the block's largest magnitude made dtype's largest
    value; an e8m0 scale rounded up to a power of two.
    """
    r, c = t.shape
    padded = torch.nn.functional.pad(t, (0, -c % 128, 0, -r % rows))
    blocks = padded.view(padded.shape[0] // rows, rows, padded.shape[1] // 128, 128)
    scale = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12) / torch.finfo(dtype).max
    if scale_dtype == torch.float8_e8m0fnu:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    full = scale.repeat_interleave(rows, 0).repeat_interleave(128, 1)[:r, :c]
    return (t / full).to(dtype), scale.to(scale_dtype)


class GemmA8W8BlockscaleBpreshuffleInitializer(Initializer):
    """Inputs as the engines make them (_quantized), the weights shuffled. x_scale's bytes are column-major
    either way; fp32 ones come in two groups that differ only in their strides: sglang passes a column-major
    view, vLLM a contiguous tensor. e8m0 ones are contiguous only, as aiter wants.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        groups = []
        for inputs in _quantized(workload, seed):
            x_scale = inputs["x_scale"]
            inputs["WQ"] = shuffle(inputs["WQ"])
            column_major = x_scale.t().contiguous()
            groups.append(inputs | {"x_scale": column_major.view(x_scale.shape)})  # vLLM: contiguous
            if x_scale.dtype == torch.float32:
                groups.append(inputs | {"x_scale": column_major.t()})  # sglang: a column-major view
        return groups


class GemmA8W8BlockscaleInitializer(Initializer):
    """Inputs as vLLM makes them (_quantized): the weights as they are, x_scale contiguous. Weights whose
    rows are a multiple of 512 bytes come in two groups that differ only in their strides: contiguous, and
    each row 256 bytes further from the last, as vLLM pads fp8 weights on ROCm (_maybe_pad_fp8_weight,
    VLLM_ROCM_FP8_PADDING, on by default).
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        groups = []
        for inputs in _quantized(workload, seed):
            groups.append(inputs)
            wq = inputs["WQ"]
            if wq.shape[1] * wq.element_size() % 512 == 0:
                padded = torch.nn.functional.pad(wq, (0, PADDING))[:, :-PADDING]  # as vLLM writes it
                groups.append(inputs | {"WQ": padded})
        return groups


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


def _quantized(workload: Workload, seed: int) -> list[dict[str, Any]]:
    """Every input of the workload at each point it is made at (_sizes): activations N(0, 1) and weights
    N(0, 0.02), each block spread in magnitude, quantized with a scale per 1 x 128 and per 128 x 128 block,
    the scales row-major; the scalars as the workload has them.
    """
    dtypes = {  # of the tensors passed
        name: value.dtype
        for name, value in workload.inputs.items()
        if isinstance(value, TensorValue) and value.dtype is not None
    }
    scalars = {name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)}
    generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
    groups = []
    for sizes in _sizes(workload):
        m, n, k = sizes["m"], sizes["n"], sizes["k"]
        x = spread(torch.randn(m, k, generator=generator), 1, generator)
        w = spread(torch.randn(n, k, generator=generator) * 0.02, 128, generator)
        xq, x_scale = quantize(x, 1, dtypes["XQ"], dtypes["x_scale"])
        wq, w_scale = quantize(w, 128, dtypes["WQ"], dtypes["w_scale"])
        groups.append({"XQ": xq, "WQ": wq, "x_scale": x_scale, "w_scale": w_scale} | scalars)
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
