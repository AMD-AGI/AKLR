# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Baseline


class BatchedGemmA8W8MxscaleBaseline(Baseline):
    """Run aiter's batched MXFP8 GEMM on row-major weights."""

    def run(
        self,
        x: torch.Tensor,
        wo_a: torch.Tensor,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        from aiter.ops.batched_gemm_op_a8w8 import batched_gemm_a8w8_mxscale

        return batched_gemm_a8w8_mxscale(x, wo_a, x_scale, w_scale, dtype=dtype)


class BatchedGemmA8W8MxscaleBpreshuffleBaseline(Baseline):
    """Run aiter's batched MXFP8 GEMM on preshuffled weights."""

    def run(
        self,
        x: torch.Tensor,
        wo_a: torch.Tensor,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        from aiter.ops.batched_gemm_op_a8w8 import batched_gemm_a8w8_mxscale_bpreshuffle

        return batched_gemm_a8w8_mxscale_bpreshuffle(x, wo_a, x_scale, w_scale, dtype=dtype)
