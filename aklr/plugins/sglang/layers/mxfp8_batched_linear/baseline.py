# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["Mxfp8BatchedLinearBaseline"]


class Mxfp8BatchedLinearBaseline(OpBaseline):
    def baseline(self, *, x, x_scale, w, w_scale, out=None):
        """What sglang 1.0.0's _wo_a_bmm runs for DeepSeek-V4.1's 32 x 32-block wo_a weight, which it keeps in
        aiter's (16, 16) shuffle: aiter's batched_gemm_a8w8_mxscale_bpreshuffle on the fp8 operands, the
        activation's e8m0 scale and the weight's ue8m0 bytes, bf16 out (on gfx950 aiter's FlyDSL batched mxfp8
        GEMM). A plain weight (the row_major variant) is aiter's row-major batched_gemm_a8w8_mxscale, which
        sglang runs for a 128 x 128-block one."""
        from aiter.ops.batched_gemm_op_a8w8 import (
            batched_gemm_a8w8_mxscale,
            batched_gemm_a8w8_mxscale_bpreshuffle,
        )

        gemm = (
            batched_gemm_a8w8_mxscale_bpreshuffle
            if getattr(w, "is_shuffled", False)
            else batched_gemm_a8w8_mxscale
        )
        return {"out": gemm(x, w, x_scale, w_scale.view(torch.uint8), dtype=torch.bfloat16)}
