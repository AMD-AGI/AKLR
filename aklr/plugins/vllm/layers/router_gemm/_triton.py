###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright contributors to the vLLM project
#
# Adapted from vLLM (https://github.com/vllm-project/vllm)
# Source: vllm/model_executor/layers/fused_moe/router/bf16x3_router_gemm_rocm.py, vLLM 0.34.0
# Modified by Advanced Micro Devices, Inc. for the AKLR project.
# Modified for aklr/plugins/vllm/layers/router_gemm: the GEMM and its term reduction as is; the weight split and the
# eligibility checks left out
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of AKLR (see LICENSE).
###############################################################################

"""vLLM's bf16x3 router GEMM for gfx950, for the baseline to run without vLLM."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["bf16x3_router_gemm"]


@triton.jit
def _reduce_terms_kernel(
    y_ptr,
    out_ptr,
    M,
    stride_ym,
    stride_om,
    N: tl.constexpr,
    TERMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask = (offs_m < M)[:, None] & (offs_n < N)[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for t in tl.static_range(TERMS):
        acc += tl.load(
            y_ptr + offs_m[:, None] * stride_ym + t * N + offs_n[None, :],
            mask=mask,
            other=0.0,
        )
    tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], acc, mask=mask)


def bf16x3_router_gemm(
    x: torch.Tensor, weight_split: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Router logits in fp32 from bf16 activations and a bf16x3 split weight."""
    m, k = x.shape
    terms, n, _ = weight_split.shape
    if out is None:
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    # Rows [t*E, (t+1)*E) of the (TERMS * E, K) view hold term t, so the GEMM
    # emits one column block per term and the reduction sums them.
    y = torch.empty((m, terms * n), dtype=torch.float32, device=x.device)
    torch.mm(x, weight_split.view(terms * n, k).T, out_dtype=torch.float32, out=y)
    block_m = 64
    _reduce_terms_kernel[(triton.cdiv(m, block_m),)](
        y,
        out,
        m,
        y.stride(0),
        out.stride(0),
        N=n,
        TERMS=terms,
        BLOCK_M=block_m,
        BLOCK_N=triton.next_power_of_2(n),
        num_warps=4,
    )
    return out
