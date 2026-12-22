# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference, ToleranceCriterion
from aklr.core.operator.criteria import FP32_TOLERANCE


def _leading_rows(rows: int, num_rows: torch.Tensor | None, num_rows_factor: int) -> int:
    """How many of the rows are quantized: all, or the leading ones num_rows counts.

    aiter documents num_rows as rows, for every output dtype. Its INT8 kernel counts groups instead and
    leaves the other groups of those rows unwritten, so the baseline fails the check there.
    """
    return rows if num_rows is None else int(num_rows[0]) * num_rows_factor


def _scale_positions(
    rows: int,
    groups: int,
    device: torch.device,
    quant_dtype: torch.dtype | None,
    group_size: int,
    transpose_scale: bool,
    scale_type: torch.dtype | None,
) -> torch.Tensor:
    """Where the scales of the leading rows are stored: (rows, groups) indices into the flat scales.

    With transpose_scale they are group-major, a group's rows next to each other: the leading rows alone,
    not all the rows of x. E8M0 scales of groups of 32 go in MX tiles of 32 rows by 8 groups instead, at
    aiter's mx_scale_shuffle_idx. INT8 scales are row-major either way.
    """
    row = torch.arange(rows, device=device).unsqueeze(1)
    group = torch.arange(groups, device=device)
    if not transpose_scale or quant_dtype == torch.int8:
        return row * groups + group
    if scale_type != torch.float8_e8m0fnu or group_size != 32:
        return group * rows + row
    return (
        row // 32 * groups * 32
        + group // 8 * 256
        + group % 4 * 64
        + row % 16 * 4
        + group % 8 // 4 * 2
        + row % 32 // 16
    )


def _scales_at(scales: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """The scales stored at positions. E8M0 ones are read as bytes: torch does not index them on a CPU."""
    stored = scales.view(torch.uint8) if scales.dtype == torch.float8_e8m0fnu else scales
    return stored.reshape(-1)[positions].view(scales.dtype)


class PerGroupQuantReference(Reference):
    """Compute per-group scales in FP32, round the scaled activations to E4M3FN or truncate them to INT8,
    and order the scales as aiter's transpose_scale does. With num_rows only the leading rows are
    quantized; the rest of both outputs, which aiter leaves uninitialized, is zero here.
    """

    criteria = {
        # Compare the quantized FP8 values themselves, not dequantized activations.
        "quantized": {
            torch.float8_e4m3fn: ToleranceCriterion(atol=0.1, rtol=0.1),
            # One step: a reciprocal computed another way moves values across an integer.
            torch.int8: ToleranceCriterion(atol=1, rtol=0),
        },
        "scales": {torch.float32: FP32_TOLERANCE, torch.float8_e8m0fnu: EqualCriterion()},
    }

    def run(
        self,
        x: torch.Tensor,
        scale: torch.Tensor | None = None,
        quant_dtype: torch.dtype | None = None,
        group_size: int = 128,
        transpose_scale: bool = False,
        num_rows: torch.Tensor | None = None,
        num_rows_factor: int = 1,
        scale_type: torch.dtype | None = None,
        scale_layout_m32k4: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, width = x.shape
        groups = width // group_size
        leading = _leading_rows(rows, num_rows, num_rows_factor)
        grouped = x[:leading].float().reshape(leading, groups, group_size)
        maximum = grouped.abs().amax(-1).clamp_min(1e-10)
        e8m0 = scale_type == torch.float8_e8m0fnu
        if quant_dtype == torch.int8:
            scales = maximum * (1.0 / 127.0)
            # aiter truncates toward zero.
            values = (grouped * (1.0 / scales).unsqueeze(-1)).trunc().to(torch.int8)
        else:
            scales = maximum * (1.0 / 448.0)
            if e8m0:
                bits = scales.view(torch.int32)
                exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
                rounded = (exponent << 23).view(torch.float32)
                scaled = grouped / rounded.unsqueeze(-1)
                scales = exponent.to(torch.uint8)
            else:
                # Rounding the reciprocal separately matters at FP8 ties.
                scaled = grouped * (1.0 / scales).unsqueeze(-1)
            values = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        quantized = torch.zeros(rows, width, dtype=values.dtype, device=x.device)
        quantized[:leading] = values.reshape(leading, width)
        positions = _scale_positions(
            leading, groups, x.device, quant_dtype, group_size, transpose_scale, scale_type
        )
        stored = torch.zeros(rows * groups, dtype=scales.dtype, device=x.device)
        stored[positions.reshape(-1)] = scales.reshape(-1)
        stored = stored.view(rows, groups)
        return quantized, stored.view(torch.float8_e8m0fnu) if e8m0 else stored

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference.check, but with num_rows only what belongs to the leading rows is compared: what
        the rest of the outputs holds is not defined.
        """
        defined = all(
            (actual[name].shape, actual[name].dtype, actual[name].device)
            == (expected[name].shape, expected[name].dtype, expected[name].device)
            for name in self.criteria
        )
        if expected["num_rows"] is None or not defined:
            return super().check(actual, expected)
        rows, groups = expected["scales"].shape
        leading = _leading_rows(rows, expected["num_rows"], expected["num_rows_factor"])
        layout = ("quant_dtype", "group_size", "transpose_scale", "scale_type")
        positions = _scale_positions(
            leading, groups, expected["scales"].device, *(expected[name] for name in layout)
        )
        got, want = (
            tensors
            | {
                "quantized": tensors["quantized"][:leading],
                "scales": _scales_at(tensors["scales"], positions),
            }
            for tensors in (actual, expected)
        )
        return super().check(got, want)
