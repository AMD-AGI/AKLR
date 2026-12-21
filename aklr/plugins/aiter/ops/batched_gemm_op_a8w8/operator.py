# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.batched_gemm_op_a8w8.baseline import (
    BatchedGemmA8W8MxscaleBaseline,
    BatchedGemmA8W8MxscaleBpreshuffleBaseline,
)
from aklr.plugins.aiter.ops.batched_gemm_op_a8w8.initializer import (
    BatchedGemmA8W8MxscaleBpreshuffleInitializer,
    BatchedGemmA8W8MxscaleInitializer,
)
from aklr.plugins.aiter.ops.batched_gemm_op_a8w8.reference import (
    BatchedGemmA8W8MxscaleBpreshuffleReference,
    BatchedGemmA8W8MxscaleReference,
)

_FP8 = (torch.float8_e4m3fn,)
_E8M0 = (torch.uint8, torch.float8_e8m0fnu)
_OUTPUT_DTYPES = (torch.bfloat16, torch.float32)

m = Axis(name="m", description="tokens")
g = Axis(name="g", description="independent groups per token")
n = Axis(name="n", description="output columns per group")
k = Axis(name="k", description="reduction length per group")
n_blocks = Axis(name="n_blocks", description="weight scale rows per group")
k_blocks = Axis(name="k_blocks", description="scale columns along the reduction")


def _definition(weight_layout: str) -> Definition:
    return Definition(
        description="Multiply each group's dequantized activations by its transposed dequantized weight.",
        inputs={
            "x": Tensor(shape=(m, g, k), dtypes=_FP8, description="token-major activations"),
            "wo_a": Tensor(shape=(g, n, k), dtypes=_FP8, description=weight_layout),
            "x_scale": Tensor(
                shape=(m, g, k_blocks), dtypes=_E8M0, description="E8M0 scale per activation row and K block"
            ),
            "w_scale": Tensor(
                shape=(g, n_blocks, k_blocks), dtypes=_E8M0, description="E8M0 scale per weight block"
            ),
            "dtype": Scalar(
                type=torch.dtype,
                values=_OUTPUT_DTYPES,
                description="output dtype",
                optional=True,
                default=torch.bfloat16,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, g, n), dtypes=_OUTPUT_DTYPES, description="token-major group products", mutable=True
            )
        },
    )


def _out(call: dict[str, Any]) -> dict[str, torch.Tensor]:
    shape = (*call["x"].shape[:2], call["wo_a"].shape[1])
    return {"out": torch.empty(shape, dtype=call["dtype"], device="meta")}


@aiter_op(
    target="batched_gemm_a8w8_mxscale",
    op_version=1,
    version=">=0.1.30",
    path="aiter/ops/batched_gemm_op_a8w8.py",
)
class BatchedGemmA8W8Mxscale(Operator):
    """MXFP8 batched GEMM with row-major weights and square weight scale blocks."""

    name = "aiter.batched_gemm_a8w8_mxscale@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _definition("row-major weights with 32x32 or 128x128 scales")
    reference = BatchedGemmA8W8MxscaleReference
    baseline = BatchedGemmA8W8MxscaleBaseline
    initializer = BatchedGemmA8W8MxscaleInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call) or call["dtype"] is None:
            return False
        x, weight = call["x"], call["wo_a"]
        tokens, groups, width = x.shape
        columns = weight.shape[1]
        if min(tokens, groups, columns, width) <= 0:
            return False
        tensors = (x, weight, call["x_scale"], call["w_scale"])
        if any(t.device != x.device or t.stride(-1) != 1 for t in tensors):
            return False
        rows, cols = call["w_scale"].shape[1:]
        return any((rows * block, cols * block) == (columns, width) for block in (32, 128))

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _out(call)


@aiter_op(
    target="batched_gemm_a8w8_mxscale_bpreshuffle",
    op_version=1,
    version=">=0.1.30",
    path="aiter/ops/batched_gemm_op_a8w8.py",
)
class BatchedGemmA8W8MxscaleBpreshuffle(Operator):
    """MXFP8 batched GEMM with a 16x16 preshuffle of each group's weight."""

    name = "aiter.batched_gemm_a8w8_mxscale_bpreshuffle@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _definition("weights shuffled in 16x16 tiles, with 1x32, 32x32 or 128x128 scales")
    reference = BatchedGemmA8W8MxscaleBpreshuffleReference
    baseline = BatchedGemmA8W8MxscaleBpreshuffleBaseline
    initializer = BatchedGemmA8W8MxscaleBpreshuffleInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call) or call["dtype"] is None:
            return False
        x, weight = call["x"], call["wo_a"]
        tokens, groups, width = x.shape
        columns = weight.shape[1]
        if min(tokens, groups, columns, width) <= 0 or columns % 16:
            return False
        tensors = (x, weight, call["x_scale"], call["w_scale"])
        if any(t.device != x.device or t.stride(-1) != 1 for t in tensors):
            return False
        if call["dtype"] == torch.bfloat16 and not all(t.is_contiguous() for t in tensors):
            return False
        rows, cols = call["w_scale"].shape[1:]
        blocks = ((32, 32), (128, 128), (1, 32))
        return any((rows * bn, cols * bk) == (columns, width) for bn, bk in blocks)

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _out(call)
