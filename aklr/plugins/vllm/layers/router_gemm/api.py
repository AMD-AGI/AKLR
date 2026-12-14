# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.layers.router_gemm.contract import BF16X3_ROUTER_GEMM

__all__ = ["bf16x3_router_gemm"]

_ROUTER = "vllm.model_executor.layers.fused_moe.router"


@api(BF16X3_ROUTER_GEMM)
def bf16x3_router_gemm(x, weight_split, out=None): ...


@vllm_route(
    f"{_ROUTER}.gate_linear.rocm_bf16x3_router_gemm_dispatch_impl",
    f"{_ROUTER}.bf16x3_router_gemm_rocm.bf16x3_router_gemm",
    versions=("0.34.0", "0.35.0"),
)
def _bf16x3_router_gemm(x, weight_split, out=None):
    """The gate's logits where vLLM's dispatch takes its bf16x3 GEMM (from 2048 rows, K-contiguous rows)."""
    if x.dim() != 2 or x.stride(1) != 1 or weight_split.shape[0] != 3 or not weight_split.is_contiguous():
        return FallbackReason.OUT_OF_CONTRACT
    if out is not None and not out.is_contiguous():
        return FallbackReason.OUT_OF_CONTRACT
    return bf16x3_router_gemm(x, weight_split, out=out)
