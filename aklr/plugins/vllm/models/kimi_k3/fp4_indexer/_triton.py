###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright contributors to the vLLM project
#
# Adapted from vLLM (https://github.com/vllm-project/vllm)
# Source: vllm/models/kimi_k3/amd/ops/fp4_indexer.py in vLLM's Kimi-K3.1-Pro image
# (vllm/vllm-openai-rocm:kimi-k31-020490a, vllm 0.0.0+kk31.020490a; not in a vLLM release)
# Modified by Advanced Micro Devices, Inc. for the AKLR project.
# Modified for aklr/plugins/vllm/models/kimi_k3/fp4_indexer: the query quantization kernel and its
# launcher as they are, without the key store and the decode scorer
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of AKLR (see LICENSE).
###############################################################################

"""vLLM's MXFP4 query quantization for Kimi-K3.1's indexer, for the baseline to run without that image."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["quantize_queries"]


@triton.jit
def _quantize(values, GROUPS: tl.constexpr):
    # GROUPS 32-element groups; heads are four consecutive groups.
    values = tl.reshape(values, (GROUPS, 32))
    scale = tl.maximum(tl.max(tl.abs(values), 1) / 6.0, 1.0e-4)
    bits = scale.to(tl.int32, bitcast=True)
    exponent = tl.minimum(((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0), 254)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    x = values / scale[:, None]
    a = tl.abs(x)
    # E2M1 levels: 0, .5, 1, 1.5, 2, 3, 4, 6. Ties choose even codes.
    code = (a > 0.25).to(tl.uint8)
    code += (a >= 0.75).to(tl.uint8)
    code += (a > 1.25).to(tl.uint8)
    code += (a >= 1.75).to(tl.uint8)
    code += (a > 2.5).to(tl.uint8)
    code += (a >= 3.5).to(tl.uint8)
    code += (a > 5.0).to(tl.uint8)
    code |= ((x < 0) & (code != 0)).to(tl.uint8) << 3
    low, high = tl.split(tl.reshape(code, (GROUPS * 16, 2)))
    return low | (high << 4), exponent.to(tl.uint8)


@triton.jit
def _quantize_query(
    Q,
    Payload,
    Scales,
    QS: tl.constexpr,
    QH: tl.constexpr,
    H: tl.constexpr,
    HB: tl.constexpr,
):
    # HB heads of a row a program (one head a program left prefill launch-bound).
    # The 64 head slots of a row's scales are all written: zero past H.
    row, block = tl.program_id(0), tl.program_id(1)
    head = block * HB + tl.arange(0, HB)
    valid = head < H
    values = tl.load(
        Q + row * QS + head[:, None] * QH + tl.arange(0, 128)[None, :],
        valid[:, None],
        0.0,
    ).to(tl.float32)
    packed, scales = _quantize(tl.reshape(values, (HB * 128,)), HB * 4)
    byte = (row * H + block * HB) * 64 + tl.arange(0, HB * 64)
    tl.store(Payload + byte, packed, tl.arange(0, HB * 64) < (H - block * HB) * 64)
    group = tl.arange(0, 4)[None, :]
    scale_offsets = row * 256 + group * 64 + (head[:, None] % 16) * 4
    scale_offsets += head[:, None] // 16
    scales = tl.where(valid[:, None], tl.reshape(scales, (HB, 4)), 0)
    tl.store(Scales + scale_offsets, scales.to(tl.uint8))


def _query_buffers(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if q.ndim != 3 or q.shape[2] != 128 or q.stride(2) != 1:
        raise ValueError("FP4 index queries require contiguous 128-element heads")
    rows, heads, _ = q.shape
    if heads not in (16, 32, 64):
        raise ValueError("FP4 row-group queries support 16, 32 or 64 heads")
    payload = torch.empty((rows, heads, 64), device=q.device, dtype=torch.uint8)
    scales = torch.empty((rows, 1, 4, 16, 4), device=q.device, dtype=torch.uint8)
    return payload, scales


def quantize_queries(q: torch.Tensor, heads_per_program: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [rows, heads, 128] without folding scales into head weights."""
    payload, scales = _query_buffers(q)
    rows, heads, _ = q.shape
    if rows:
        _quantize_query[(rows, 64 // heads_per_program)](
            q, payload, scales, q.stride(0), q.stride(1), heads, heads_per_program
        )
    return payload, scales
