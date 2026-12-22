# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale.baseline import (
    GemmA8W8BlockscaleOutBaseline,
)
from aklr.plugins.aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale.initializer import (
    GemmA8W8BlockscaleOutInitializer,
)
from aklr.plugins.aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale.reference import (
    GemmA8W8BlockscaleOutReference,
)

FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
F16 = (torch.bfloat16, torch.float16)

m = Axis(name="m", description="tokens")
n = Axis(name="n", description="output columns")
k = Axis(name="k", description="reduction length")
n_blocks = Axis(name="n_blocks", description="ceil(n / 128): one scale per 128 rows of w")
k_blocks = Axis(name="k_blocks", description="ceil(k / 128): one scale per 128 values along k")


@aiter_op(
    target="gemm_a8w8_blockscale_out",
    op_version=1,
    version=">=0.1.30",
    path="aiter/ops/triton/gemm/basic/gemm_a8w8_blockscale.py",
)
class GemmA8W8BlockscaleOut(Operator):
    """aiter's triton block-scaled fp8 GEMM, with optional output buffer y."""

    name = "aiter.gemm_a8w8_blockscale_out@1"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(
        description=(
            "y = (x * x_scale) @ (w * w_scale).T, a scale per 1 x 128 block of x and per 128 x 128 block"
            " of w; w row-major, written into y when given"
        ),
        inputs={
            "x": Tensor(shape=(m, k), dtypes=FP8, description="activations"),
            "w": Tensor(shape=(n, k), dtypes=FP8, description="weights, row-major"),
            "x_scale": Tensor(
                shape=(m, k_blocks),
                dtypes=(torch.float32,),
                description="scale per 1 x 128 block of x",
            ),
            "w_scale": Tensor(
                shape=(n_blocks, k_blocks),
                dtypes=(torch.float32,),
                description="scale per 128 x 128 block of w",
            ),
            "dtype": Scalar(
                type=torch.dtype,
                values=F16,
                description="dtype of y when y is None",
                optional=True,
                default=torch.bfloat16,
            ),
            "y": Tensor(
                shape=(m, n),
                dtypes=F16,
                description="where the result is written; None for a new tensor",
                optional=True,
                mutable=True,
            ),
            "config": Scalar(
                type=dict,
                description="kernel tuning parameters; sets the schedule, not the result",
                optional=True,
                default=None,
            ),
            "skip_reduce": Scalar(
                type=bool,
                values=(False,),
                description="return split-K partials; not taken here",
                optional=True,
                default=False,
            ),
            "kernel_type": Scalar(
                type=str,
                description="gluon kernel variant; sets the schedule, not the result",
                optional=True,
                default="bandwidth_bound",
            ),
        },
        outputs={
            "y": Tensor(
                shape=(m, n),
                dtypes=F16,
                description="(x * x_scale) @ (w * w_scale).T: the y given, where one is",
                mutable=True,
            )
        },
    )

    reference = GemmA8W8BlockscaleOutReference
    baseline = GemmA8W8BlockscaleOutBaseline
    initializer = GemmA8W8BlockscaleOutInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        # config is a dict (unhashable) and only sets aiter's schedule when skip_reduce is False
        return super().fingerprint(call | {"config": None})

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        if call["skip_reduce"] or call["x"].dtype != call["w"].dtype:
            return False
        y = call["y"]
        return y is None or y.is_contiguous()

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        x, w = call["x"], call["w"]
        return {"y": torch.empty(x.shape[0], w.shape[0], dtype=_out_dtype(call), device="meta")}


def _out_dtype(call: dict[str, Any]) -> torch.dtype:
    y, dtype = call["y"], call["dtype"]
    return y.dtype if y is not None else (torch.bfloat16 if dtype is None else dtype)
