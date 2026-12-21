# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.gemm_op_a8w8.baseline import (
    GemmA8W8BlockscaleBaseline,
    GemmA8W8BlockscaleBpreshuffleBaseline,
    GemmA8W8BpreshuffleBaseline,
)
from aklr.plugins.aiter.ops.gemm_op_a8w8.initializer import (
    GemmA8W8BlockscaleBpreshuffleInitializer,
    GemmA8W8BlockscaleInitializer,
    GemmA8W8BpreshuffleInitializer,
)
from aklr.plugins.aiter.ops.gemm_op_a8w8.reference import (
    GemmA8W8BlockscaleBpreshuffleReference,
    GemmA8W8BlockscaleReference,
    GemmA8W8BpreshuffleReference,
)

FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
SCALE = (torch.float32, torch.float8_e8m0fnu)
F16 = (torch.bfloat16, torch.float16)

m = Axis(name="m", description="tokens")
n = Axis(name="n", description="output columns")
k = Axis(name="k", description="reduction length")
n_blocks = Axis(name="n_blocks", description="ceil(n / 128): one scale per 128 rows of WQ")
k_blocks = Axis(name="k_blocks", description="ceil(k / 128): one scale per 128 values along k")
one = Axis(name="one", description="1: trailing dimension of per-token and per-channel scales")


@aiter_op(
    target="gemm_a8w8_blockscale_bpreshuffle",
    op_version=2,
    version=">=0.1.30",
    path="aiter/ops/gemm_op_a8w8.py",
)
class GemmA8W8BlockscaleBpreshuffle(Operator):
    """aiter's fp8 GEMM with block scales, on a weight shuffled beforehand."""

    name = "aiter.gemm_a8w8_blockscale_bpreshuffle@2"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(
        description=(
            "out = (XQ * x_scale) @ (WQ * w_scale).T, a scale per 1 x 128 block of XQ and per"
            " 128 x 128 block of WQ; WQ is preshuffled"
        ),
        inputs={
            "XQ": Tensor(shape=(m, k), dtypes=FP8, description="activations"),
            "WQ": Tensor(
                shape=(n, k),
                dtypes=FP8,
                description="weights, shuffled by shuffle_weight(w, layout=(16, 16))",
            ),
            "x_scale": Tensor(
                shape=(m, k_blocks),
                dtypes=SCALE,
                description=(
                    "scale per 1 x 128 block of XQ, the dtype of w_scale. Its bytes are column-major,"
                    " whatever its strides: sglang passes fp32 ones as a column-major view, vLLM as a"
                    " contiguous tensor; e8m0 ones are always contiguous"
                ),
            ),
            "w_scale": Tensor(
                shape=(n_blocks, k_blocks),
                dtypes=SCALE,
                description=(
                    "scale per 128 x 128 block of WQ, the dtype of x_scale; e8m0 ones need n % 128 == 0"
                ),
            ),
            "dtype": Scalar(
                type=torch.dtype,
                values=F16,
                description="dtype of out",
                optional=True,
                default=torch.bfloat16,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, n), dtypes=F16, description="(XQ * x_scale) @ (WQ * w_scale).T", mutable=True
            )
        },
    )

    reference = GemmA8W8BlockscaleBpreshuffleReference
    baseline = GemmA8W8BlockscaleBpreshuffleBaseline
    initializer = GemmA8W8BlockscaleBpreshuffleInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _out(call)


@aiter_op(
    target="gemm_a8w8_blockscale",
    op_version=1,
    version=">=0.1.30",
    path="aiter/ops/gemm_op_a8w8.py",
)
class GemmA8W8Blockscale(Operator):
    """aiter's fp8 GEMM with block scales."""

    name = "aiter.gemm_a8w8_blockscale@1"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(
        description=(
            "out = (XQ * x_scale) @ (WQ * w_scale).T, a scale per 1 x 128 block of XQ and per"
            " 128 x 128 block of WQ; WQ as it is, row-major"
        ),
        inputs={
            "XQ": Tensor(shape=(m, k), dtypes=FP8, description="activations"),
            "WQ": Tensor(
                shape=(n, k),
                dtypes=FP8,
                description=(
                    "weights, read through their strides: vLLM pads each row by 256 bytes, so a row is"
                    " k + 256 from the last"
                ),
            ),
            "x_scale": Tensor(
                shape=(m, k_blocks),
                dtypes=(torch.float32,),
                description="scale per 1 x 128 block of XQ, row-major: vLLM passes a contiguous tensor",
            ),
            "w_scale": Tensor(
                shape=(n_blocks, k_blocks),
                dtypes=(torch.float32,),
                description="scale per 128 x 128 block of WQ",
            ),
            "dtype": Scalar(
                type=torch.dtype,
                values=F16,
                description="dtype of out",
                optional=True,
                default=torch.bfloat16,
            ),
            "isBpreshuffled": Scalar(
                type=bool,
                values=(False,),
                description="WQ shuffled, which aiter runs its asm kernel on; not taken here",
                optional=True,
                default=False,
            ),
            "split_k": Scalar(
                type=int,
                description="how many parts aiter splits k into; None with fp32 scales, which aiter asserts",
                optional=True,
                default=None,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, n), dtypes=F16, description="(XQ * x_scale) @ (WQ * w_scale).T", mutable=True
            )
        },
    )

    reference = GemmA8W8BlockscaleReference
    baseline = GemmA8W8BlockscaleBaseline
    initializer = GemmA8W8BlockscaleInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _out(call)


def _out(call: dict[str, Any]) -> dict[str, torch.Tensor]:
    """out of either fp8 gemm, on the meta device: XQ's rows by WQ's, in dtype."""
    return {"out": torch.empty(call["XQ"].shape[0], call["WQ"].shape[0], dtype=call["dtype"], device="meta")}


@aiter_op(
    target="gemm_a8w8_bpreshuffle",
    op_version=1,
    version=">=0.1.30",
    path="aiter/ops/gemm_op_a8w8.py",
)
class GemmA8W8Bpreshuffle(Operator):
    """aiter's per-token/per-channel fp8 GEMM on preshuffled weights."""

    name = "aiter.gemm_a8w8_bpreshuffle@1"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(
        description=(
            "out = (XQ @ WQ_rowmajor.T) * x_scale * w_scale.T, fp8 operands with per-token [m, 1] and"
            " per-channel [n, 1] fp32 scales; WQ is preshuffled"
        ),
        inputs={
            "XQ": Tensor(shape=(m, k), dtypes=FP8, description="activations"),
            "WQ": Tensor(
                shape=(n, k),
                dtypes=FP8,
                description="weights, shuffled by shuffle_weight(w, layout=(16, 16))",
            ),
            "x_scale": Tensor(
                shape=(m, one),
                dtypes=(torch.float32,),
                description="per-token scale for XQ, shape [m, 1]",
            ),
            "w_scale": Tensor(
                shape=(n, one),
                dtypes=(torch.float32,),
                description="per-channel scale for WQ, shape [n, 1]",
            ),
            "bias": Tensor(
                shape=(n,),
                dtypes=F16,
                description="not supported by aiter's fp8 path; left None",
                optional=True,
            ),
            "dtype": Scalar(
                type=torch.dtype,
                values=F16,
                description="dtype of out",
                optional=True,
                default=torch.bfloat16,
            ),
            "check": Scalar(
                type=bool,
                values=(False,),
                description="aiter's debug flag",
                optional=True,
                default=False,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, n),
                dtypes=F16,
                description="(XQ @ WQ_rowmajor.T) * x_scale * w_scale.T",
                mutable=True,
            )
        },
    )

    reference = GemmA8W8BpreshuffleReference
    baseline = GemmA8W8BpreshuffleBaseline
    initializer = GemmA8W8BpreshuffleInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        if call["bias"] is not None or call["XQ"].dtype != call["WQ"].dtype:
            return False
        if call["x_scale"].shape[1] != 1:
            return False
        return all(call[name].is_contiguous() for name in ("XQ", "WQ", "x_scale", "w_scale"))

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _out(call)
