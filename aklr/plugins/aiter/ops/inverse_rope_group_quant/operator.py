# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.inverse_rope_group_quant.baseline import InverseRopeGroupQuantBaseline
from aklr.plugins.aiter.ops.inverse_rope_group_quant.initializer import InverseRopeGroupQuantInitializer
from aklr.plugins.aiter.ops.inverse_rope_group_quant.reference import (
    InverseRopeGroupQuantReference,
    scale_shape,
)

F16 = (torch.bfloat16, torch.float16)
TABLE_DTYPE = (torch.bfloat16, torch.float16, torch.float32)

n_rows = Axis(name="n_rows", description="tokens")
heads = Axis(name="heads", description="attention heads")
head_dim = Axis(name="head_dim", description="values of a head, the last of them rotated")
n_positions = Axis(name="n_positions", description="positions given, at least n_rows")
table_rows = Axis(name="table_rows", description="positions the table holds")
rope_pairs = Axis(name="rope_pairs", description="pairs of values rotated in a head")
groups = Axis(name="groups", description="num_groups")
group_columns = Axis(name="group_columns", description="values of a group: heads * head_dim / num_groups")
scale_planes = Axis(name="scale_planes", description="first axis of the scales, as scale_layout has it")
scale_rows = Axis(name="scale_rows", description="their second axis")
scale_columns = Axis(name="scale_columns", description="their third axis")


class _InverseRopeGroupQuantDefinition(Definition):
    """Reads positions with more axes, such as [n, 1], as one axis of the first's size, the first along each
    of the others. No data is copied, so its values may not be those a kernel reads; the scalars stay as
    given.
    """

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        positions = call["positions"]
        if isinstance(positions, torch.Tensor) and 0 not in positions.shape[1:]:
            while positions.dim() > 1:
                positions = positions.select(-1, 0)
            call["positions"] = positions
        return call


@aiter_op(
    target="inverse_rope_group_quant",
    op_version=2,
    version=">=0.1.30",
    path="aiter/ops/inverse_rope_group_quant.py",
)
class InverseRopeGroupQuant(Operator):
    """aiter's inverse RoPE of an attention output, with its quantization to fp8."""

    name = "aiter.inverse_rope_group_quant@2"
    requires = {"aiter": ">=0.1.30"}
    definition = _InverseRopeGroupQuantDefinition(
        description=(
            "The last 2 * rope_pairs values of each head are rotated back, two neighbours (a, b) into"
            " (a * cos + b * sin, b * cos - a * sin) with the table's row at the token's position. A token's"
            " heads, one after another, are then num_groups groups, quantized in blocks of quant_group_size"
            " to fp8, each over the smallest power of 2 that keeps it in range. Returns x_fp8 and the e8m0"
            " scales, both new, the scales in the byte order of scale_layout: row by row, or in tiles of 32"
            " rows by 2 blocks of 128 or 8 smaller ones (mfma_tile). What pads a layout to whole tiles is not"
            " defined. A kernel gets positions with the axes the caller passed it with: token t's is the t-th"
            " value from its first address on, whatever its axes and strides"
        ),
        inputs={
            "o": Tensor(shape=(n_rows, heads, head_dim), dtypes=F16, description="the attention output"),
            "positions": Tensor(
                shape=(n_positions,),
                dtypes=(torch.int64,),
                description="each token's row of the table, one outside it read as the nearest row",
            ),
            "cos_cache": Tensor(shape=(table_rows, rope_pairs), dtypes=TABLE_DTYPE, description="cosines"),
            "sin_cache": Tensor(shape=(table_rows, rope_pairs), dtypes=TABLE_DTYPE, description="sines"),
            "num_groups": Scalar(
                type=int,
                description="groups of a token; there is no reference for a group that ends inside a head, so"
                " a workload writes a divisor of heads",
            ),
            "quant_group_size": Scalar(
                type=int, values=(32, 64, 128), description="values to a scale", optional=True, default=128
            ),
            "scale_layout": Scalar(
                type=str,
                values=("row", "mfma_tile"),
                description="byte order of the scales",
                optional=True,
                default="row",
            ),
        },
        outputs={
            "x_fp8": Tensor(
                shape=(n_rows, groups, group_columns),
                dtypes=(torch.float8_e4m3fn,),
                description="the quantized values",
                mutable=True,
            ),
            "x_scale": Tensor(
                shape=(scale_planes, scale_rows, scale_columns),
                dtypes=(torch.float8_e8m0fnu,),
                description="the scale of each block",
                mutable=True,
            ),
        },
    )
    reference = InverseRopeGroupQuantReference
    baseline = InverseRopeGroupQuantBaseline
    initializer = InverseRopeGroupQuantInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: every token has a position, the table is of one dtype, o's or
        with the row layout fp32, a head holds the values rotated, groups and blocks divide what they are
        parts of, and o and the table are contiguous.
        """
        if not super().supports(call) or call["quant_group_size"] is None or call["scale_layout"] is None:
            return False
        rows, n_heads, columns = call["o"].shape
        cos, sin = call["cos_cache"], call["sin_cache"]
        parts, block, layout = call["num_groups"], call["quant_group_size"], call["scale_layout"]
        if parts <= 0 or n_heads * columns % parts != 0 or n_heads * columns // parts % block != 0:
            return False
        return (
            call["positions"].shape[0] >= rows
            and cos.dtype == sin.dtype
            and (cos.dtype == call["o"].dtype or (cos.dtype == torch.float32 and layout == "row"))
            and columns % block == 0
            and 2 * cos.shape[1] <= columns
            and all(tensor.is_contiguous() for tensor in (call["o"], cos, sin))
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows, n_heads, columns = call["o"].shape
        parts, block = call["num_groups"], call["quant_group_size"]
        width = n_heads * columns // parts
        shape = scale_shape(rows, parts, width // block, block, call["scale_layout"])
        return {
            "x_fp8": torch.empty(rows, parts, width, dtype=torch.float8_e4m3fn, device="meta"),
            "x_scale": torch.empty(shape, dtype=torch.float8_e8m0fnu, device="meta"),
        }
