# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["Mxfp8LinearBaseline"]


class Mxfp8LinearBaseline(OpBaseline):
    def baseline(self, *, x, x_scale, w, w_scale, out=None):
        """What sglang 0.5.23's and 1.0.0's aiter_mxfp8_blockscaled_linear runs for a plain (not preshuffled) [n, k]
        weight: aiter's gemm_a8w8_blockscale on the fp8 operands and their ue8m0 scale bytes, bf16 out
        (aiter sends 1 x 32 / 32 x 32 e8m0 scales to its group32 MXFP8 GEMM)."""
        from aiter import gemm_a8w8_blockscale

        result = gemm_a8w8_blockscale(
            x,
            w,
            x_scale.view(torch.uint8),
            w_scale.view(torch.uint8),
            dtype=torch.bfloat16,
            isBpreshuffled=False,
        )
        return {"out": result}
