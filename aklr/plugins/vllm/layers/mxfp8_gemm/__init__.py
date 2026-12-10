# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The MXFP8 linear's GEMM on pre-quantized activations (vLLM's ``kernels/linear/mxfp8/rocm_native.py``)."""

from aklr.plugins.vllm.layers.mxfp8_gemm.api import mxfp8_gemm

__all__ = ["mxfp8_gemm"]
