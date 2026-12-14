# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Routes from vLLM's layers to aiter's functions; mirrors vLLM's
``model_executor/layers`` and ``v1/attention``."""

from aklr.plugins.vllm.layers import (
    aiter_fa_metadata,
    dcp,
    fused_moe_router,
    mla_query_heads,
    moe_shared_add,
    mxfp8_gemm,
    router_gemm,
    utils,
)

__all__ = [
    "aiter_fa_metadata",
    "dcp",
    "fused_moe_router",
    "mla_query_heads",
    "moe_shared_add",
    "mxfp8_gemm",
    "router_gemm",
    "utils",
]
