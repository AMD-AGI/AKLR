# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Created by OpenAI
# Applies to the route's hand-over of sglang's MXFP8 dense linear, adapted from kernels created by OpenAI.

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.mxfp8_bf16_linear.contract import MXFP8_BF16_LINEAR

__all__ = ["mxfp8_bf16_linear"]


@api(MXFP8_BF16_LINEAR)
def mxfp8_bf16_linear(x, weight, weight_scale, out=None): ...


# Fp8LinearMethod binds this function to its w8a8_mxfp8_linear when sglang builds the model, after the
# plugin's hooks are in place: every MXFP8 dense linear on gfx950 calls the route, the fused projections that
# cache the method included.
@sglang_route(
    "sglang.kernels.ops.gemm.mxfp8_amd_gfx95.dot_scaled_mxfp8_blockscaled_linear", versions=("0.5.23",)
)
def _dot_scaled_mxfp8_blockscaled_linear(
    input, weight, weight_scale, input_scale=None, bias=None, output_dtype=None
):
    """A bf16 input quantized here, no bias, a bf16 output: the op takes the input's rows and sglang's weight
    and scale bytes as they are, and its rows return in the input's leading shape. An input sglang quantized
    upstream (input_scale), a bias, another output dtype, and batch-invariant or deterministic inference (the
    kernels split K by the row count) stay sglang's; shapes, dtypes and the row count are the op's to
    judge."""
    if (
        input_scale is not None
        or bias is not None
        or output_dtype not in (None, torch.bfloat16)
        or _invariant()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    out = mxfp8_bf16_linear(input.view(-1, input.shape[-1]), weight, weight_scale)
    if isinstance(out, FallbackReason):
        return out
    return out.view(*input.shape[:-1], weight.shape[0])


def _invariant() -> bool:
    """Whether sglang runs batch-invariant or deterministic inference."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.runtime_context import get_exec

    return is_batch_invariant_mode_enabled() or get_exec().deterministic.enable_deterministic_inference
