# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Mapping
from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.triton.gemm.basic.gemm_a16w16.baseline import GemmA16W16ActivationBaseline
from aklr.plugins.aiter.ops.triton.gemm.basic.gemm_a16w16.initializer import GemmA16W16ActivationInitializer
from aklr.plugins.aiter.ops.triton.gemm.basic.gemm_a16w16.reference import GemmA16W16ActivationReference

F16 = (torch.bfloat16, torch.float16)
OUT = (*F16, torch.float32)

m = Axis(name="m", description="tokens")
n = Axis(name="n", description="output columns")
k = Axis(name="k", description="reduction length")


class _GemmDefinition(Definition):
    """dtype is that of the result: y's where a y is given, else x's where the call says none."""

    def bind(self, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
        call = super().bind(args, kwargs)
        call["dtype"] = _out_dtype(call)
        return call


@aiter_op(
    target="gemm_a16w16_activation",
    op_version=1,
    version=">=0.1.30",
    path="aiter/ops/triton/gemm/basic/gemm_a16w16.py",
)
class GemmA16W16Activation(Operator):
    """aiter's triton 16-bit GEMM (gemm_a16w16 / gemm_a16w16_), serving plain GEMM (activation=None,
    skip_reduce=False) on contiguous operands.
    """

    name = "aiter.gemm_a16w16_activation@1"
    requires = {"aiter": ">=0.1.30"}
    definition = _GemmDefinition(
        description=(
            "y = x @ w.T + bias in 16 bits (or float32 out), written into y when given; calls with an"
            " activation or skip_reduce=True are left to aiter (supports)"
        ),
        inputs={
            "x": Tensor(shape=(m, k), dtypes=F16, description="activations"),
            "w": Tensor(shape=(n, k), dtypes=F16, description="weights, row-major"),
            "bias": Tensor(shape=(n,), dtypes=F16, description="added to every row", optional=True),
            "dtype": Scalar(
                type=torch.dtype,
                values=OUT,
                description="dtype of y when y is None",
                optional=True,
                default=torch.bfloat16,
            ),
            "y": Tensor(
                shape=(m, n),
                dtypes=OUT,
                description="where the result is written; None for a new tensor",
                optional=True,
                mutable=True,
            ),
            "config": Scalar(
                type=str,
                description="serialized kernel tuning parameters; sets the schedule, not the result",
                optional=True,
                default=None,
            ),
            "activation": Scalar(
                type=str,
                description="activation after bias; only None is taken here",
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
            "persistent": Scalar(
                type=bool,
                description="persistent kernel flag; sets the schedule, not the result",
                optional=True,
                default=False,
            ),
        },
        outputs={
            "y": Tensor(
                shape=(m, n),
                dtypes=OUT,
                description="x @ w.T + bias: the y given, where one is",
                mutable=True,
            )
        },
    )

    reference = GemmA16W16ActivationReference
    baseline = GemmA16W16ActivationBaseline
    initializer = GemmA16W16ActivationInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        if call["activation"] is not None or call["skip_reduce"]:
            return False
        in_dtype = call["x"].dtype
        out_dtype = _out_dtype(call)
        if out_dtype not in (in_dtype, torch.float32):
            return False
        operands = [call[name] for name in ("x", "w", "bias") if call[name] is not None]
        if not all(t.dtype == in_dtype and t.is_contiguous() for t in operands):
            return False
        y = call["y"]
        return y is None or y.is_contiguous()

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        x, w = call["x"], call["w"]
        return {"y": torch.empty(x.shape[0], w.shape[0], dtype=_out_dtype(call), device="meta")}


def _out_dtype(call: dict[str, Any]) -> torch.dtype:
    y, dtype = call["y"], call["dtype"]
    return y.dtype if y is not None else (call["x"].dtype if dtype is None else dtype)
