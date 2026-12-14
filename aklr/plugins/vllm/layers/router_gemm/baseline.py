# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What vLLM 0.34.0 and 0.35.0 run on gfx950 (``bf16x3_router_gemm``, ``model_executor/layers/fused_moe/router/
bf16x3_router_gemm_rocm.py``): one hipBLASLt GEMM of the rows against the terms stacked along the experts, then a
Triton launch that sums each expert's terms (copied in ``_triton``, so the baseline runs without vLLM)."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["Bf16x3RouterGemmBaseline"]


class Bf16x3RouterGemmBaseline(OpBaseline):
    def baseline(self, *, x, weight_split, out=None):
        from aklr.plugins.vllm.layers.router_gemm._triton import bf16x3_router_gemm

        return {"out": bf16x3_router_gemm(x, weight_split, out)}
