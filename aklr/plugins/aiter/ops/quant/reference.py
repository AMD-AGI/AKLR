# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference, ToleranceCriterion

ONE_STEP = ToleranceCriterion(atol=1, rtol=0)  # a scale rounded another way moves a value across an integer
INT32_STEP = ToleranceCriterion(atol=1, rtol=2**-22)  # where a step of the float32 quotient is up to 128
FP8_STEP = ToleranceCriterion(atol=2**-9, rtol=2**-3)  # and across an fp8 tie: a step of 3 bits of mantissa
FP32_SCALE = ToleranceCriterion(atol=0, rtol=1e-4)  # a scale may be 1e-9: an atol would pass any
BF16_SCALE = ToleranceCriterion(atol=0, rtol=1e-2)  # a step of bf16 is up to 2**-7 of the scale
FP16_SCALE = ToleranceCriterion(atol=2**-24, rtol=1e-2)  # and one of an fp16 subnormal is 2**-24

# the inputs of per_group_quant that say where a scale is stored
SCALE_ORDER = ("quant_dtype", "group_size", "transpose_scale", "scale_type", "scale_layout_m32k4")


def _rows_quantized(rows: int, num_rows: torch.Tensor | None, num_rows_factor: int) -> int:
    """How many of the rows are quantized: all, or the leading ones num_rows counts."""
    return rows if num_rows is None else int(num_rows.reshape(-1)[0]) * num_rows_factor


def _scale_positions(
    rows: int,
    groups: int,
    device: torch.device,
    *,
    quant_dtype: torch.dtype,
    group_size: int,
    transpose_scale: bool,
    scale_type: torch.dtype,
    scale_layout_m32k4: bool,
) -> torch.Tensor:
    """Where the scale of each group of the rows quantized is stored: (rows, groups) indices into the scales
    as one axis. The tiles are aiter's mx_scale_shuffle_idx, the blocks its shuffle_mxfp8fp4_scale.
    """
    row = torch.arange(rows, device=device).unsqueeze(1)
    group = torch.arange(groups, device=device)
    if scale_layout_m32k4:
        return row // 32 * groups * 32 + group // 4 * 128 + row % 32 * 4 + group % 4
    if not transpose_scale or quant_dtype == torch.int8:
        return row * groups + group
    if scale_type != torch.float8_e8m0fnu or group_size != 32:
        return group * rows + row
    tiles = (groups + 7) // 8
    in_tile = group % 4 * 64 + row % 16 * 4 + group % 8 // 4 * 2 + row % 32 // 16
    return (row // 32 * tiles + group // 8) * 256 + in_tile


def _scales_at(scales: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """The scales stored at the positions. e8m0 ones are read as bytes: torch does not index them on a CPU."""
    stored = scales.view(torch.uint8) if scales.dtype == torch.float8_e8m0fnu else scales
    return stored.reshape(-1)[positions].view(scales.dtype)


class PerTokenQuantReference(Reference):
    """Each row over its scale in float32, rounded to an fp8 or cut to an integer."""

    criteria = {
        "quantized": {
            torch.int8: ONE_STEP,
            torch.uint8: ONE_STEP,
            torch.int16: ONE_STEP,
            torch.int32: INT32_STEP,
            torch.float8_e4m3fn: FP8_STEP,
            torch.float8_e4m3fnuz: FP8_STEP,
        },
        "y_scale": {
            torch.float32: FP32_SCALE,
            torch.bfloat16: BF16_SCALE,
            torch.float16: FP16_SCALE,
            torch.float64: FP32_SCALE,
        },
    }

    def run(
        self,
        x: torch.Tensor,
        scale: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
        scale_dtype: torch.dtype = torch.float32,
        quant_dtype: torch.dtype = torch.int8,
        dtypeMax: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if quant_dtype not in self.criteria["quantized"] or scale_dtype not in self.criteria["y_scale"]:
            raise NotImplementedError(
                f"pertoken_quant has no reference with quant_dtype {quant_dtype} and scale_dtype"
                f" {scale_dtype}: a workload writes two that the Definition's outputs may have"
            )
        rows = x.float() if x_scale is None else x.float() * x_scale
        if scale is None:
            info = torch.finfo if quant_dtype.is_floating_point else torch.iinfo
            largest = info(quant_dtype).max if dtypeMax is None else dtypeMax
            scale = rows.abs().amax(dim=-1, keepdim=True) / largest
            scale = scale.where(scale != 0, 1.0)
        return (rows / scale).to(quant_dtype), scale.to(scale_dtype)


class PerGroupQuantReference(Reference):
    """Each group over its scale in float32, rounded to an fp8 or cut to int8. What aiter leaves undefined,
    the rows after those num_rows counts, is zeros here and not compared.
    """

    criteria = {
        "quantized": {
            torch.int8: ONE_STEP,
            torch.float8_e4m3fn: FP8_STEP,
            torch.float8_e4m3fnuz: FP8_STEP,
        },
        "scales": {torch.float32: FP32_SCALE, torch.float8_e8m0fnu: EqualCriterion()},
    }

    def run(
        self,
        x: torch.Tensor,
        scale: torch.Tensor | None = None,
        quant_dtype: torch.dtype = torch.int8,
        group_size: int = 128,
        transpose_scale: bool = False,
        num_rows: torch.Tensor | None = None,
        num_rows_factor: int = 1,
        scale_type: torch.dtype = torch.float32,
        scale_layout_m32k4: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if quant_dtype not in self.criteria["quantized"] or scale_type not in self.criteria["scales"]:
            raise NotImplementedError(
                f"per_group_quant has no reference with quant_dtype {quant_dtype} and scale_type"
                f" {scale_type}: a workload writes two that the Definition's outputs may have"
            )
        rows, groups = x.shape[:-1].numel(), x.shape[-1] // group_size
        leading = _rows_quantized(rows, num_rows, num_rows_factor)
        grouped = x.float().reshape(rows, x.shape[-1])[:leading].reshape(leading, groups, group_size)

        info = torch.finfo if quant_dtype.is_floating_point else torch.iinfo
        largest = info(quant_dtype).max
        scales = grouped.abs().amax(-1).clamp_min(1e-10) * (1.0 / largest)
        e8m0 = scale_type == torch.float8_e8m0fnu
        if e8m0:
            exponent = (scales.view(torch.int32) + 0x7FFFFF) >> 23  # of the power of 2 not below the scale
            scales = (exponent << 23).view(torch.float32)
        # aiter multiplies by the reciprocal, which it rounds first
        values = (grouped * (1.0 / scales).unsqueeze(-1)).clamp(-largest, largest).to(quant_dtype)
        quantized = torch.zeros(rows, x.shape[-1], dtype=quant_dtype, device=x.device)
        quantized[:leading] = values.reshape(leading, x.shape[-1])

        positions = _scale_positions(
            leading,
            groups,
            x.device,
            quant_dtype=quant_dtype,
            group_size=group_size,
            transpose_scale=transpose_scale,
            scale_type=scale_type,
            scale_layout_m32k4=scale_layout_m32k4,
        ).reshape(-1)
        shape = (rows + -rows % 32, groups) if scale_layout_m32k4 else (*x.shape[:-1], groups)
        unset = 0x7F if scale_layout_m32k4 else 0  # the scale of the rows filled up is 1
        dtype = torch.uint8 if e8m0 else torch.float32
        stored = torch.full(shape, unset, dtype=dtype, device=x.device).reshape(-1)
        if positions.numel() > 0 and int(positions.max()) >= stored.numel():
            raise ValueError(
                f"per_group_quant has no reference for {leading} rows of {groups} groups: their scales in"
                f" tiles of 32 rows by 8 groups do not fit in the {tuple(shape)} there are; a workload"
                " writes whole tiles"
            )
        stored[positions] = (exponent.to(torch.uint8) if e8m0 else scales).reshape(-1)
        return quantized.view(x.shape), stored.view(shape).view(scale_type)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference.check, but with num_rows on what belongs to the rows quantized alone."""
        alike = all(
            (actual[name].shape, actual[name].dtype, actual[name].device)
            == (expected[name].shape, expected[name].dtype, expected[name].device)
            for name in self.criteria
        )
        if expected["num_rows"] is None or not alike:
            return super().check(actual, expected)
        rows, groups = expected["scales"].shape
        leading = _rows_quantized(rows, expected["num_rows"], expected["num_rows_factor"])
        order = {name: expected[name] for name in SCALE_ORDER}
        positions = _scale_positions(leading, groups, expected["scales"].device, **order)
        got, want = (
            tensors
            | {
                "quantized": tensors["quantized"][:leading],
                "scales": _scales_at(tensors["scales"], positions),
            }
            for tensors in (actual, expected)
        )
        return super().check(got, want)
