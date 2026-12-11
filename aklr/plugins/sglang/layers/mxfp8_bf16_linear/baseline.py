# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang runs for an MXFP8 dense linear on gfx950 today."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["Mxfp8Bf16LinearBaseline"]


class Mxfp8Bf16LinearBaseline(OpBaseline):
    def baseline(self, *, x, weight, weight_scale, out=None):
        """sglang 0.5.23's dot_scaled_mxfp8_blockscaled_linear (kernels/ops/gemm/mxfp8_amd_gfx95.py), what
        Fp8LinearMethod.apply calls for a bf16 input on gfx950: its Triton MXFP8 quantization of x, then its
        Triton tl.dot_scaled GEMM in 64 x 64 (or 128) x 128 tiles. sglang holds the scales as uint8 bytes."""
        from sglang.kernels.ops.gemm.mxfp8_amd_gfx95 import dot_scaled_mxfp8_blockscaled_linear

        return {"out": dot_scaled_mxfp8_blockscaled_linear(x, weight, weight_scale.view(torch.uint8))}
