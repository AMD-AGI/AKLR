# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The fp32 MoE gate's GEMM on gfx950 with the weight split in three bf16 terms (vLLM's ``model_executor/layers/
fused_moe/router/bf16x3_router_gemm_rocm.py``)."""

from aklr.plugins.vllm.layers.router_gemm.api import bf16x3_router_gemm

__all__ = ["bf16x3_router_gemm"]
