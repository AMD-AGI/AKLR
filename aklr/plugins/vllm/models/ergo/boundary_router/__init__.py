# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's attention boundary and MoE router after the all-reduce (vLLM's ``residual_norm``, gate
GEMM and biased top-k) as one call, with the MXFP8 rows the routed experts take."""

from aklr.plugins.vllm.models.ergo.boundary_router.api import ergo_boundary_router

__all__ = ["ergo_boundary_router"]
