# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.layers.mxfp8_gemm.contract import MXFP8_GEMM

__all__ = ["mxfp8_gemm"]


@api(MXFP8_GEMM)
def mxfp8_gemm(a, a_scale, b, b_scale, out_dtype=None, out=None): ...


@vllm_route(
    "vllm.model_executor.kernels.linear.mxfp8.rocm_native.RocmDotScaledMxfp8LinearKernel.apply_weights",
    "vllm.model_executor.kernels.linear.mxfp8.rocm_native._mxfp8_dot_scaled_gemm",
    versions=("0.34.0", "0.35.0"),
)
def _mxfp8_dot_scaled_gemm(x_q, x_scale, w, w_scale, out_dtype):
    """An MXFP8 linear's GEMM: on the activation the step quantized ahead (``apply_weights``), or that
    ``_mxfp8_dot_scaled_linear`` quantized for it (a bf16 activation past the fused-quant rows). vLLM's e8m0 scales
    are bytes, which the contract's e8m0 reads as they are."""
    if x_scale.dtype != torch.uint8 or w_scale.dtype != torch.uint8:
        return FallbackReason.OUT_OF_CONTRACT
    return mxfp8_gemm(x_q, x_scale, w, w_scale, out_dtype=out_dtype)
