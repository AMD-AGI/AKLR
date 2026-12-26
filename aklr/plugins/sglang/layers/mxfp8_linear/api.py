# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.mxfp8_linear.contract import MXFP8_LINEAR
from aklr.plugins.sglang.layers.mxfp8_linear_preshuffled.api import mxfp8_linear_preshuffled

__all__ = ["mxfp8_linear"]


@api(MXFP8_LINEAR)
def mxfp8_linear(x, x_scale, w, w_scale, out=None): ...


@sglang_route(
    "sglang.kernels.ops.gemm.mxfp8_aiter_gfx95.aiter_mxfp8_blockscaled_linear", versions=("0.5.23", "1.0.0")
)
def _aiter_mxfp8_blockscaled_linear(
    input, weight, weight_scale_ue8m0, input_scale=None, bias=None, weight_preshuffled=False
):
    """The dense MXFP8 linear of gfx950's aiter route: sglang's operand (its quantization of a bf16 input,
    or the producer's fp8 rows and scales), then the op in place of aiter's gemm_a8w8_blockscale:
    mxfp8_linear on a plain weight, mxfp8_linear_preshuffled on one in aiter's (16, 16) shuffle. A bias,
    an empty input and deterministic inference stay on sglang."""
    import torch
    from sglang.kernels.ops.gemm import mxfp8_aiter_gfx95 as route
    from sglang.srt.runtime_context import get_exec

    input_2d = input.view(-1, input.shape[-1])
    rows = input_2d.shape[0]
    if bias is not None or rows == 0 or get_exec().deterministic.enable_deterministic_inference:
        return FallbackReason.OUT_OF_CONTRACT
    op = mxfp8_linear_preshuffled if weight_preshuffled else mxfp8_linear
    if weight_preshuffled:
        weight = _shuffled(weight)
    if input_scale is None:
        # ask before sglang's quantization launch, which the fallback would run again
        k = input_2d.shape[1]
        stand_ins = {
            "x": input_2d.new_empty((rows, k), dtype=torch.float8_e4m3fn),
            "x_scale": input_2d.new_empty((rows, k // 32), dtype=torch.uint8),
        }
        reason = op.fallback_reason(**stand_ins, w=weight, w_scale=weight_scale_ue8m0)
        if reason is not None:
            return reason
    xq, xs = route.mxfp8_operand(input_2d, input_scale)
    out = op(xq, xs, weight, weight_scale_ue8m0)
    if isinstance(out, FallbackReason):
        if input_scale is None:
            raise RuntimeError(f"the MXFP8 linear op declined after the operand's quantization: {out}")
        return out
    return out.view(*input.shape[:-1], weight.shape[0])


def _shuffled(weight):
    """``weight`` carrying the ``is_shuffled`` by which mxfp8_linear_preshuffled tells aiter's (16, 16)
    shuffle: sglang's parameter may not carry it after copy_or_rebind_param, so a view of it carries the
    mark and sglang's tensor is left as it was."""
    if getattr(weight, "is_shuffled", False) is True:
        return weight
    marked = weight.view(weight.shape)
    marked.is_shuffled = True
    return marked
