# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.baseline import OpBaseline
from aklr.core.contract.semantics import to_float32

__all__ = ["BlockFp8LinearBaseline"]


def _fp32_scale(w_scale):
    """The fp32 scale sglang holds: w_scale itself, or its e8m0 bytes decoded once per tensor (sglang keeps the
    fp32 scale from load, so the decode is not part of a call)."""
    if w_scale.dtype not in (torch.float8_e8m0fnu, torch.uint8):
        return w_scale
    decoded = getattr(w_scale, "_aklr_fp32", None)
    if decoded is None:
        decoded = to_float32(w_scale, "float8_e8m0").contiguous()
        w_scale._aklr_fp32 = decoded
    return decoded


class BlockFp8LinearBaseline(OpBaseline):
    def baseline(self, *, x, w, w_scale, out=None):
        """What sglang 1.0.0's Fp8LinearMethod.apply runs for a bf16 input on a preshuffled 128 x 128 block-fp8
        weight on gfx950 (SGLANG_USE_AITER=1): aiter_w8a8_block_fp8_linear, aiter's per-1 x 128 quantization
        and then its tuned preshuffled block-scale GEMM, on the fp32 block scale."""
        from sglang.srt.layers.quantization import fp8_utils

        if not getattr(w, "is_shuffled", False):
            raise RuntimeError("a row-major weight is not this route's: sglang runs it on another GEMM")
        if not fp8_utils._use_aiter_bpreshuffle_gfx95:
            raise RuntimeError("sglang's aiter path is off: SGLANG_USE_AITER=1 on gfx950 with ROCm >= 7.2")
        return {"out": fp8_utils.aiter_w8a8_block_fp8_linear(x, w, [128, 128], _fp32_scale(w_scale))}
