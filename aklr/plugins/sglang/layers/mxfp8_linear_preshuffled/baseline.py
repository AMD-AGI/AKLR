# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["Mxfp8LinearPreshuffledBaseline"]


class Mxfp8LinearPreshuffledBaseline(OpBaseline):
    def baseline(self, *, x, x_scale, w, w_scale, out=None):
        """What sglang 0.5.23's and 1.0.0's aiter_mxfp8_blockscaled_linear runs for a weight it keeps in aiter's
        (16, 16) shuffle (weight_preshuffled): aiter's gemm_a8w8_blockscale with isBpreshuffled on the fp8
        operands and their ue8m0 scale bytes, bf16 out. aiter sends it to its e8m0 bpreshuffle GEMM: on
        gfx950 a FlyDSL kernel, its tuned mxfp8 one (run_gemm_a8w8_mxfp8_gfx950) where aiter's table has the
        shape, else its batched one. A plain weight (the row_major variant, which the route sends to
        mxfp8_linear) is aiter's gemm_a8w8_blockscale without it, as mxfp8_linear's baseline."""
        from aiter import gemm_a8w8_blockscale

        result = gemm_a8w8_blockscale(
            x,
            w,
            x_scale.view(torch.uint8),
            w_scale.view(torch.uint8),
            dtype=torch.bfloat16,
            isBpreshuffled=getattr(w, "is_shuffled", False),
        )
        return {"out": result}
