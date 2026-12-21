# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.aiter import aiter_op
from aklr.plugins.aiter.ops.rmsnorm.baseline import RmsNormBaseline, RmsNormWithAddBaseline
from aklr.plugins.aiter.ops.rmsnorm.initializer import RmsNormInitializer
from aklr.plugins.aiter.ops.rmsnorm.reference import RmsNormReference, RmsNormWithAddReference

n_tokens = Axis(name="n_tokens", description="rows to normalize")
hidden_size = Axis(name="hidden_size", description="columns per row")
_ROWS = (n_tokens, hidden_size)
_F16 = (torch.bfloat16, torch.float16)


def _supports_rows(call: dict[str, Any]) -> bool:
    """The kernels address whole rows without strides and use one dtype for all tensors."""
    x = call["input"]
    rows, width = x.shape
    return (
        1 <= rows <= 65536
        and 1 <= width <= 8192
        and all(
            t.is_contiguous() and t.dtype == x.dtype for t in call.values() if isinstance(t, torch.Tensor)
        )
    )


@aiter_op(target="rmsnorm", op_version=2, version=">=0.1.30", path="aiter/ops/rmsnorm.py")
class RmsNorm(Operator):
    """The shared dispatch of aiter's rms_norm and rmsnorm2d_fwd, returning a new tensor."""

    name = "aiter.rmsnorm@2"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(
        description="Normalize each row of input by its RMS and scale by weight.",
        inputs={
            "input": Tensor(shape=_ROWS, dtypes=_F16, description="activations"),
            "weight": Tensor(shape=(hidden_size,), dtypes=_F16, description="scale per column"),
            "epsilon": Scalar(
                type=float, description="added to the mean square before taking the reciprocal root"
            ),
            "use_model_sensitive_rmsnorm": Scalar(
                type=int,
                values=(0,),
                description="only plain RMSNorm, not model-sensitive",
                optional=True,
                default=0,
            ),
        },
        outputs={
            "normalized": Tensor(shape=_ROWS, dtypes=_F16, description="scaled normalized rows", mutable=True)
        },
    )
    reference = RmsNormReference
    baseline = RmsNormBaseline
    initializer = RmsNormInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        return super().supports(call) and _supports_rows(call)

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"normalized": torch.empty_like(call["input"], device="meta")}


@aiter_op(target="rmsnorm_with_add", op_version=1, version=">=0.1.30", path="aiter/ops/rmsnorm.py")
class RmsNormWithAdd(Operator):
    """aiter's rmsnorm2d_fwd_with_add writes both results into caller-provided buffers."""

    name = "aiter.rmsnorm_with_add@1"
    requires = {"aiter": ">=0.1.30"}
    definition = Definition(
        description="Add input and residual_in, store the sum and normalize the unrounded sum.",
        inputs={
            "out": Tensor(shape=_ROWS, dtypes=_F16, description="scaled normalized sum", mutable=True),
            "input": Tensor(shape=_ROWS, dtypes=_F16, description="activations"),
            "residual_in": Tensor(shape=_ROWS, dtypes=_F16, description="incoming residual"),
            "residual_out": Tensor(
                shape=_ROWS,
                dtypes=_F16,
                description="input + residual_in; may alias residual_in",
                mutable=True,
            ),
            "weight": Tensor(shape=(hidden_size,), dtypes=_F16, description="scale per column"),
            "epsilon": Scalar(
                type=float, description="added to the mean square before taking the reciprocal root"
            ),
            "gemma_norm": Scalar(
                type=bool,
                values=(False,),
                description="scale by weight, not 1 + weight",
                optional=True,
                default=False,
            ),
            "use_model_sensitive_rmsnorm": Scalar(
                type=int,
                values=(0,),
                description="only plain RMSNorm, not model-sensitive",
                optional=True,
                default=0,
            ),
        },
        outputs={},
    )
    reference = RmsNormWithAddReference
    baseline = RmsNormWithAddBaseline
    initializer = RmsNormInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        return super().supports(call) and _supports_rows(call)
