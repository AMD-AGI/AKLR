# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.input_quant_fp8.baseline import QuantFP8Baseline
from aklr.plugins.vllm.custom_ops.input_quant_fp8.initializer import QuantFP8Initializer
from aklr.plugins.vllm.custom_ops.input_quant_fp8.reference import QuantFP8Reference, fp8_dtype

m = Axis(name="m", description="tokens")
n = Axis(name="n", description="hidden size")
s = Axis(name="s", description="scales a token: 1 per token, n / group_cols per group")


class QuantFP8(Operator):
    """vLLM's QuantFP8 for dynamic per-token and per-group scales."""

    name = "vllm.quant_fp8@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The forward of vLLM's QuantFP8 with dynamic scales of a token (group_cols -1) or of each"
            " group_cols columns of a token, as its forward_native computes them. A group's scale is"
            " max(absmax / FP8_MAX, 1 / (FP8_MAX * 512)) in float32, absmax first capped at scale_ub for a"
            " token's scale; use_ue8m0 rounds a group's scale up to a power of 2. out = x / scale, clamped"
            " to +-FP8_MAX, in vLLM's fp8: e4m3fnuz with FP8_MAX 224 on gfx94x, else e4m3fn with 448."
            " out_scale is column-major when column_major_scales is set, for groups. static calls, whose"
            " out_scale is the scale argument itself, per-tensor scales, padding of a token's output,"
            " hidden sizes groups do not divide, tma_aligned_scales, DeepGEMM's scale format and aiter's"
            " kernels are left to vLLM. x, use_triton, scale and scale_ub are forward's arguments, moved"
            " after the object's settings because scale and scale_ub may be None; the rest are the"
            " object's, group_rows and group_cols the row and col of its group_shape."
        ),
        inputs={
            "x": Tensor(
                shape=(m, n),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="activations, a row a token",
            ),
            "static": Scalar(type=bool, values=(False,), description="the object's static; only dynamic"),
            "group_rows": Scalar(type=int, values=(1,), description="the object's group_shape.row"),
            "group_cols": Scalar(
                type=int, description="the object's group_shape.col: -1 for a token, else a group's columns"
            ),
            "column_major_scales": Scalar(type=bool, description="the object's column_major_scales"),
            "tma_aligned_scales": Scalar(
                type=bool, values=(False,), description="the object's tma_aligned_scales"
            ),
            "use_ue8m0": Scalar(type=bool, description="the object's use_ue8m0: power-of-2 group scales"),
            "use_deep_gemm_supported": Scalar(
                type=bool, values=(False,), description="the object's use_deep_gemm_supported"
            ),
            "use_aiter": Scalar(
                type=bool, values=(False,), description="the object's use_aiter; aiter's quant is aiter's"
            ),
            "num_token_padding": Scalar(
                type=int,
                optional=True,
                description="the object's num_token_padding; ignored for groups, None for a token's scale",
            ),
            "use_triton": Scalar(
                type=bool, optional=True, default=False, description="forward's use_triton, not read on ROCm"
            ),
            "scale": Tensor(
                shape=(),
                dtypes=(torch.float32,),
                optional=True,
                description="forward's scale; None, as for dynamic",
            ),
            "scale_ub": Tensor(
                shape=(),
                dtypes=(torch.float32,),
                optional=True,
                description="forward's upper bound of a token's absmax; ignored for groups",
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, n),
                dtypes=(torch.float8_e4m3fn, torch.float8_e4m3fnuz),
                description="x quantized",
                mutable=True,
            ),
            "out_scale": Tensor(
                shape=(m, s), dtypes=(torch.float32,), description="the scales of out", mutable=True
            ),
        },
    )

    reference = QuantFP8Reference
    baseline = QuantFP8Baseline
    initializer = QuantFP8Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for the calls without scale that vLLM's forward_hip takes."""
        if not super().supports(call) or call["scale"] is not None:
            return False
        group_cols = call["group_cols"]
        if group_cols == -1:
            return call["num_token_padding"] is None
        return group_cols > 0 and call["x"].shape[1] % group_cols == 0

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """out in vLLM's fp8 of x's device, and out_scale in the layout column_major_scales gives."""
        x = call["x"]
        tokens, hidden = x.shape
        groups = 1 if call["group_cols"] == -1 else hidden // call["group_cols"]
        if call["column_major_scales"] and call["group_cols"] != -1:
            out_scale = torch.empty(groups, tokens, dtype=torch.float32, device="meta").t()
        else:
            out_scale = torch.empty(tokens, groups, dtype=torch.float32, device="meta")
        return {
            "out": torch.empty(tokens, hidden, dtype=fp8_dtype(x.device), device="meta"),
            "out_scale": out_scale,
        }
