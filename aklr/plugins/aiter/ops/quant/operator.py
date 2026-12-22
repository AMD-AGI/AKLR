# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.quant.baseline import PerGroupQuantBaseline
from aklr.plugins.aiter.ops.quant.initializer import PerGroupQuantInitializer
from aklr.plugins.aiter.ops.quant.reference import PerGroupQuantReference

n_tokens = Axis(name="n_tokens", description="rows to quantize")
hidden_size = Axis(name="hidden_size", description="elements per row")
n_groups = Axis(name="n_groups", description="hidden_size divided by group_size")
row_count = Axis(name="row_count", description="entries in the device row counter")
_ROWS = (n_tokens, hidden_size)
_ACTIVATIONS = (torch.bfloat16, torch.float16)
_QUANTIZED = (torch.float8_e4m3fn, torch.int8)
_SCALES = (torch.float32, torch.float8_e8m0fnu)


class _QuantDefinition(Definition):
    """Read num_rows_factor as 1 without num_rows: aiter and every kernel use it only to scale num_rows."""

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        if call["num_rows"] is None:
            call["num_rows_factor"] = 1
        return call


@aiter_op(target="per_group_quant", op_version=1, version=">=0.1.30", path="aiter/ops/quant.py")
class PerGroupQuant(Operator):
    """Quantize BF16 or FP16 rows to FP8 or INT8 with one scale per group: FP32, or E8M0 for FP8."""

    name = "aiter.per_group_quant@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _QuantDefinition(
        description="Dynamic FP8, MXFP8 or INT8 quantization along the last axis.",
        inputs={
            "x": Tensor(shape=_ROWS, dtypes=_ACTIVATIONS, description="activations"),
            "scale": Tensor(
                shape=(n_tokens, n_groups), dtypes=_SCALES, description="precomputed scales", optional=True
            ),
            # aiter passes both dtypes explicitly after applying its defaults.
            "quant_dtype": Scalar(
                type=torch.dtype, values=_QUANTIZED, description="output dtype", optional=True
            ),
            "group_size": Scalar(
                type=int, values=(32, 64, 128), description="elements per group", optional=True, default=128
            ),
            "transpose_scale": Scalar(
                type=bool, description="store scale bytes group-major", optional=True, default=False
            ),
            "num_rows": Tensor(
                shape=(row_count,), dtypes=(torch.int32,), description="valid row count", optional=True
            ),
            "num_rows_factor": Scalar(
                type=int, description="multiplier for num_rows", optional=True, default=1
            ),
            "scale_type": Scalar(type=torch.dtype, values=_SCALES, description="scale dtype", optional=True),
            "scale_layout_m32k4": Scalar(
                type=bool,
                values=(False,),
                description="use the M32K4 scale layout",
                optional=True,
                default=False,
            ),
        },
        outputs={
            "quantized": Tensor(
                shape=_ROWS, dtypes=_QUANTIZED, description="quantized activations", mutable=True
            ),
            "scales": Tensor(
                shape=(n_tokens, n_groups),
                dtypes=_SCALES,
                description="dequantization scales, row-major or in aiter's transpose_scale byte order",
                mutable=True,
            ),
        },
    )
    reference = PerGroupQuantReference
    baseline = PerGroupQuantBaseline
    initializer = PerGroupQuantInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        x = call["x"]
        rows, width = x.shape
        group = call["group_size"]
        if (
            call["scale"] is not None
            or call["num_rows"] is not None
            or call["quant_dtype"] not in _QUANTIZED
            or not rows
            or not width
            or group is None
            or width % group
        ):
            return False
        if call["quant_dtype"] == torch.int8:
            # For INT8 aiter aborts on E8M0 scales, and keeps FP32 scales row-major under transpose_scale.
            return call["scale_type"] == torch.float32 and not call["transpose_scale"] and x.is_contiguous()
        if call["scale_type"] == torch.float32:
            return x.is_contiguous()
        # aiter reads E8M0 rows at x.stride(0), so rows may overlap, but assumes x.stride(1) == 1.
        if call["scale_type"] != torch.float8_e8m0fnu or x.stride(1) != 1:
            return False
        if group != 32:
            return True
        if call["transpose_scale"]:
            # aiter writes whole MX tiles of 32 rows by 8 groups, past the end of scales of other sizes.
            return rows % 32 == 0 and width // 32 % 8 == 0
        # 8480caae rejects rows that overlap.
        return x.stride(0) >= width

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows, width = call["x"].shape
        return {
            "quantized": torch.empty(rows, width, dtype=call["quant_dtype"], device="meta"),
            "scales": torch.empty(rows, width // call["group_size"], dtype=call["scale_type"], device="meta"),
        }
