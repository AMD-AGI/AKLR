# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.quant.baseline import PerTokenQuantBaseline
from aklr.plugins.aiter.ops.quant.initializer import PerTokenQuantInitializer
from aklr.plugins.aiter.ops.quant.reference import PerTokenQuantReference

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
