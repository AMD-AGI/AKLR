# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.quant.baseline import PerGroupQuantBaseline, PerTokenQuantBaseline
from aklr.plugins.aiter.ops.quant.initializer import PerGroupQuantInitializer, PerTokenQuantInitializer
from aklr.plugins.aiter.ops.quant.reference import PerGroupQuantReference, PerTokenQuantReference

FLOATS = (torch.float32, torch.bfloat16, torch.float16, torch.float64)
INTEGERS = (
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.uint16,
    torch.int32,
    torch.uint32,
    torch.int64,
    torch.uint64,
    torch.bool,
)
E4M3 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
FP8 = (*E4M3, torch.float8_e5m2, torch.float8_e5m2fnuz, torch.float8_e8m0fnu)
SCALES_DTYPE = (torch.float32,)  # of the scales given: x is computed with in fp32 too
QUANTIZED_DTYPE = (torch.int8, torch.uint8, torch.int16, torch.int32, *E4M3)
GROUP_SCALES_DTYPE = (torch.float32, torch.float8_e8m0fnu)
M32K4_MAX_ROWS = 65535 * 32

n_rows = Axis(name="n_rows", description="rows of x: those of quantized, or 1 where all share one")
n_columns = Axis(name="n_columns", description="values of a row of x: those of quantized, or 1")
scale_rows = Axis(
    name="scale_rows", description="rows of the scales: those of quantized, or 1 where all share one"
)
scale_columns = Axis(name="scale_columns", description="scales of a row: 1, or one a value")
x_scale_rows = Axis(name="x_scale_rows", description="rows of x_scale: those of quantized, or 1")
x_scale_columns = Axis(name="x_scale_columns", description="columns of x_scale: those of quantized, or 1")
out_rows = Axis(name="out_rows", description="rows of quantized: what x, scale and x_scale broadcast to")
out_columns = Axis(name="out_columns", description="values of a row of quantized: what they broadcast to")

n_tokens = Axis(name="n_tokens", description="rows to quantize")
hidden_size = Axis(name="hidden_size", description="values of a row")
n_groups = Axis(name="n_groups", description="groups of a row: hidden_size / group_size")
stored_rows = Axis(
    name="stored_rows",
    description="rows of the scales: n_tokens, or with scale_layout_m32k4 the next multiple of 32",
)
n_counts = Axis(name="n_counts", description="values of num_rows that are read: 1")


def _as_rows(tensor: torch.Tensor, leading: torch.Size) -> torch.Tensor:
    """The tensor as rows of its last axis: one where it has one, else one for each of quantized's, whose axes
    before the last are leading. Rows no view has are stood for by the first of them, repeated: the shape,
    dtype and device are right, the values are not. That takes a call of three axes or more.
    """
    if len(leading) == 1 and tensor.shape[:-1] == leading:  # rows as they are, as most calls have them
        return tensor
    columns = tensor.shape[-1] if tensor.dim() else 1
    if tensor.shape[:-1].numel() == 1:
        return tensor.reshape(1, columns)
    spread = tensor.expand(*leading, columns)
    try:
        return spread.view(leading.numel(), columns)
    except RuntimeError:  # the rows lie apart in memory
        return spread.as_strided((leading.numel(), columns), (0, spread.stride(-1)))


class _PerTokenQuantDefinition(Definition):
    """Reads each tensor as rows of its last axis: one where all rows of quantized share it, else one for
    each, as broadcasting has it. No data is copied, so the values of what it gives may not be the call's
    (_as_rows): it is for picking a kernel, not for running one. The scalars stay as given.
    """

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        tensors = {
            name: call[name] for name in ("x", "scale", "x_scale") if isinstance(call[name], torch.Tensor)
        }
        if not tensors:
            return call
        try:
            leading = torch.broadcast_tensors(*tensors.values())[0].shape[:-1]
        except RuntimeError:  # they do not broadcast: supports finds it
            return call
        return call | {name: _as_rows(tensor, leading) for name, tensor in tensors.items()}


@aiter_op(target="pertoken_quant", op_version=1, version=">=0.1.30", path="aiter/ops/quant.py")
class PerTokenQuant(Operator):
    """aiter's symmetric quantization of rows, one scale a row."""

    name = "aiter.pertoken_quant@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _PerTokenQuantDefinition(
        description=(
            "h = x * x_scale in float32; the scale of a row, where it is not given, is the largest |h| of the"
            " row / dtypeMax, or 1 for a row of zeros; quantized = h / scale, rounded to the nearest fp8 or"
            " cut toward zero to an integer. The scales are cast to scale_dtype after that. What lies"
            " outside the integer's range is not defined, but uint8 wraps: -1 gives 255. No input is written."
            " The axes here are those of a call read as rows, a row being the last axis. A kernel gets the"
            " tensors as the caller passed them: with any number of axes, their rows maybe apart in memory,"
            " and broadcasting with each other as torch has it. For an x of [b, s, d] a scale may be"
            " [b, 1, 1] or [s, 1], which reads as b * s rows, and an x of one row may come with a scale of"
            " many. quantized has the shape the three broadcast to; y_scale has that of the scale given, or"
            " else quantized's with 1 as its last axis. Evaluation passes two axes only, so it does not show"
            " that a kernel takes the others. A workload writes a quant_dtype and a scale_dtype that the"
            " outputs may have: the reference has no other"
        ),
        inputs={
            "x": Tensor(
                shape=(n_rows, n_columns),
                dtypes=(*FLOATS, *INTEGERS, *FP8),
                description="rows to quantize",
            ),
            "scale": Tensor(
                shape=(scale_rows, scale_columns),
                dtypes=SCALES_DTYPE,
                description="the scales to use, dtypeMax then unused; None makes them from x",
                optional=True,
            ),
            "x_scale": Tensor(
                shape=(x_scale_rows, x_scale_columns),
                dtypes=SCALES_DTYPE,
                description="multiplied into x first",
                optional=True,
            ),
            "scale_dtype": Scalar(
                type=torch.dtype,
                description="dtype of the scales returned; None keeps the one they have",
                optional=True,
                default=torch.float32,
            ),
            "quant_dtype": Scalar(
                type=torch.dtype,
                description="dtype of quantized: an fp8 or an integer",
                optional=True,
                default=torch.int8,
            ),
            "dtypeMax": Scalar(
                type=float,
                description="what the largest value of a row becomes; None is quant_dtype's largest",
                optional=True,
                default=None,
            ),
        },
        outputs={
            "quantized": Tensor(
                shape=(out_rows, out_columns),
                dtypes=QUANTIZED_DTYPE,
                description="the quantized rows",
                mutable=True,
            ),
            "y_scale": Tensor(
                shape=(scale_rows, scale_columns),
                dtypes=FLOATS,
                description="the scales given, or else that of each row of quantized",
                mutable=True,
            ),
        },
    )
    reference = PerTokenQuantReference
    baseline = PerTokenQuantBaseline
    initializer = PerTokenQuantInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: x, scale and x_scale broadcast with each other."""
        if not super().supports(call):
            return False
        shapes = [call[name].shape for name in ("x", "scale", "x_scale") if call[name] is not None]
        return all(len({shape[axis] for shape in shapes} - {1}) <= 1 for axis in (0, 1))

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Of the call read as rows, with two axes. What a call with others returns has the shapes the
        description gives: a scale broadcast over some of the axes is returned as it is, not once a row.
        """
        shape = torch.broadcast_shapes(
            *(call[name].shape for name in ("x", "scale", "x_scale") if call[name] is not None)
        )
        scales = (shape[0], 1) if call["scale"] is None else call["scale"].shape
        return {
            "quantized": torch.empty(shape, dtype=call["quant_dtype"], device="meta"),
            "y_scale": torch.empty(scales, dtype=call["scale_dtype"], device="meta"),
        }


class _PerGroupQuantDefinition(Definition):
    """Reads x as rows of its last axis, and num_rows as its first value. No data is copied, so the values of
    what it gives may not be the call's (_as_rows): it is for picking a kernel, not for running one. The
    scalars stay as given.
    """

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        x, num_rows = call["x"], call["num_rows"]
        if isinstance(x, torch.Tensor):
            call["x"] = _as_rows(x, x.shape[:-1])
        if isinstance(num_rows, torch.Tensor) and num_rows.numel() > 0:
            call["num_rows"] = num_rows.as_strided((1,), (1,))
        return call


@aiter_op(target="per_group_quant", op_version=1, version=">=0.1.30", path="aiter/ops/quant.py")
class PerGroupQuant(Operator):
    """aiter's symmetric quantization of rows in groups along the last axis, one scale a group."""

    name = "aiter.per_group_quant@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _PerGroupQuantDefinition(
        description=(
            "The scale of a group is its largest |x|, at least 1e-10, over the largest value of quant_dtype;"
            " an e8m0 scale is the smallest power of 2 not below that. quantized = x / scale, rounded to the"
            " nearest fp8 or cut toward zero to int8. The scales are stored row by row, or as transpose_scale"
            " or scale_layout_m32k4 has them. With num_rows the first num_rows * num_rows_factor rows are"
            " quantized, and what the outputs hold for the others is not defined. x is finite. No input is"
            " written. The axes here are those of a call read as rows, a row being the last axis. A kernel"
            " gets the tensors as the caller passed them: x with any number of axes, its rows maybe apart in"
            " memory or overlapping, and num_rows with any number of axes, its first value the count."
            " quantized has the shape of x; the scales have it too, with the groups as the last axis, but"
            " with scale_layout_m32k4 always two axes. Evaluation passes two axes only, so it does not show"
            " that a kernel takes others. The reference has the dtypes the outputs may have, whole groups,"
            " and with transpose_scale scales that fit where they are stored: a workload writes no other"
        ),
        inputs={
            "x": Tensor(
                shape=(n_tokens, hidden_size),
                dtypes=(torch.bfloat16, torch.float16),
                description="rows to quantize",
            ),
            "scale": Tensor(
                shape=(stored_rows, n_groups),
                dtypes=GROUP_SCALES_DTYPE,
                description="not taken: the scales are made from x",
                optional=True,
            ),
            "quant_dtype": Scalar(
                type=torch.dtype,
                description="dtype of quantized: an e4m3 or int8",
                optional=True,
                default=torch.int8,
            ),
            "group_size": Scalar(
                type=int, values=(32, 64, 128), description="values of a group", optional=True, default=128
            ),
            "transpose_scale": Scalar(
                type=bool,
                description="store the scales group by group, those of the rows quantized next to each"
                " other; e8m0 ones of groups of 32 in tiles of 32 rows by 8 groups; no change for int8",
                optional=True,
                default=False,
            ),
            "num_rows": Tensor(
                shape=(n_counts,),
                dtypes=INTEGERS,
                description="how many rows to quantize, before num_rows_factor; None is all",
                optional=True,
            ),
            "num_rows_factor": Scalar(
                type=int, description="multiplied into num_rows; unused without it", optional=True, default=1
            ),
            "scale_type": Scalar(
                type=torch.dtype,
                description="dtype of the scales: fp32, or e8m0 for an e4m3",
                optional=True,
                default=torch.float32,
            ),
            "scale_layout_m32k4": Scalar(
                type=bool,
                description="store the scales in blocks of 32 rows by 4 groups, the rows filled up to a"
                " multiple of 32 with scales of 1; transpose_scale is then unused",
                optional=True,
                default=False,
            ),
        },
        outputs={
            "quantized": Tensor(
                shape=(n_tokens, hidden_size),
                dtypes=(torch.int8, *E4M3),
                description="the quantized rows",
                mutable=True,
            ),
            "scales": Tensor(
                shape=(stored_rows, n_groups),
                dtypes=GROUP_SCALES_DTYPE,
                description="the scale of each group, in the byte order asked for",
                mutable=True,
            ),
        },
    )
    reference = PerGroupQuantReference
    baseline = PerGroupQuantBaseline
    initializer = PerGroupQuantInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: no scales are given, e8m0 scales come with whole groups and
        not with int8, fp32 ones with a contiguous x, and scale_layout_m32k4 with the one format it has.
        """
        group_size = call["group_size"]
        if not super().supports(call) or call["scale"] is not None or group_size is None:
            return False
        x, quant_dtype = call["x"], call["quant_dtype"]
        rows, columns = x.shape
        e8m0 = call["scale_type"] == torch.float8_e8m0fnu
        if call["scale_layout_m32k4"]:
            return (
                e8m0
                and quant_dtype in E4M3
                and group_size == 32
                and call["num_rows"] is None
                and columns % 128 == 0
                and x.stride(1) == 1
                and rows <= M32K4_MAX_ROWS
            )
        if e8m0:
            return quant_dtype != torch.int8 and columns % group_size == 0
        return x.is_contiguous() and x.numel() % group_size == 0

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Of the call read as rows, with two axes; the description gives the shapes of a call with others."""
        rows, columns = call["x"].shape
        scales = (rows + -rows % 32 if call["scale_layout_m32k4"] else rows, columns // call["group_size"])
        return {
            "quantized": torch.empty(rows, columns, dtype=call["quant_dtype"], device="meta"),
            "scales": torch.empty(scales, dtype=call["scale_type"], device="meta"),
        }
