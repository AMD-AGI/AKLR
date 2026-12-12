# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.plugins.vllm.hook import vllm_route

__all__: list[str] = []


@vllm_route(
    "vllm.model_executor.layers.utils.rocm_unquantized_gemm_impl",
    "vllm._custom_ops.wvSplitKrc",
    versions=(
        "0.32.1rc1.dev276",
        "0.33.0rc1.dev910",
        "0.33.0",
        "0.34.0",
        "0.35.0",
        "0.0.0+kk31.020490a.rocm100.rocm100",
    ),
)
def _wv_split_krc(a, b, cu_count, bias=None):
    """vLLM's skinny GEMM on gfx950 for 10 to 128 tokens as aiter's GEMM, which AKLR's aiter provider answers."""
    from aiter.tuned_gemm import gemm_a16w16

    return gemm_a16w16(a, b, bias)


@vllm_route(
    "vllm.model_executor.layers.utils.rocm_unquantized_gemm_impl",
    "vllm._custom_ops.wvSplitK",
    versions=("0.34.0", "0.35.0", "0.0.0+kk31.020490a.rocm100.rocm100"),
)
def _wv_split_k(a, b, cu_count, bias=None):
    """vLLM's skinny GEMM on gfx9 for at most 5 tokens (a the weight, b the token rows) as aiter's GEMM, which
    AKLR's aiter provider answers: the rows vLLM never hands to aiter's GEMM. On vLLM's Kimi-K3.1 image these are
    every dense GEMM of a one-request decode step (5 rows: one request's token and its 4 draft tokens)."""
    from aiter.tuned_gemm import gemm_a16w16

    return gemm_a16w16(b, a, bias)
