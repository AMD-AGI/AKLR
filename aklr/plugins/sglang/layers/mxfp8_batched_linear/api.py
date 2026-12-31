# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.mxfp8_batched_linear.contract import MXFP8_BATCHED_LINEAR

__all__ = ["mxfp8_batched_linear"]

# DeepSeek-V4.1's wo_a weight block, which sglang keeps in aiter's (16, 16) shuffle (WO_A_MXFP8_BLOCK32)
_SHUFFLED_BLOCK = 32


@api(MXFP8_BATCHED_LINEAR)
def mxfp8_batched_linear(x, x_scale, w, w_scale, out=None): ...


# The image's aiter (sglang 1.0.0's ROCm image) does not route batched_gemm_a8w8_mxscale_bpreshuffle through its
# plugin interface, so the call is taken at sglang's function that picks it.
@sglang_route("sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8._wo_a_bmm", versions=("1.0.0",))
def _wo_a_bmm(o_fp8, weight, o_scale, weight_scale):
    """DeepSeek-V4's wo_a GEMM on ROCm, [T, G, D] fp8 x [G, R, D] fp8 -> bf16 [T, G, R]: with 32 x 32 weight
    blocks (V4.1), whose weight sglang shuffled at load, the op on sglang's operands, their scale bytes read as
    e8m0. A 128 x 128-block weight, row-major on gfx950, stays on sglang."""
    import torch

    if weight.shape[-1] // weight_scale.shape[-1] != _SHUFFLED_BLOCK:
        return FallbackReason.OUT_OF_CONTRACT
    return mxfp8_batched_linear(
        o_fp8,
        o_scale.view(torch.float8_e8m0fnu),
        _shuffled(weight),
        weight_scale.view(torch.float8_e8m0fnu),
    )


def _shuffled(weight):
    """``weight`` carrying the ``is_shuffled`` by which the op tells aiter's (16, 16) shuffle: sglang passes a
    view of its parameter, which carries no mark, so a view of it carries the mark and sglang's tensor is left
    as it was."""
    marked = weight.view(weight.shape)
    marked.is_shuffled = True
    return marked
