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
# Modified for aklr/plugins/vllm/models/kimi_k3/fp4_indexer_decode_prep: the key store, the decode
# tile's query and weight quantization and their launchers as they are, and the scorer's launcher
# for prepared queries, without the prefill's quantizer and the fused key insert
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of AKLR (see LICENSE).
###############################################################################

"""vLLM's MXFP4 key store, decode query quantization and scorer launch for Kimi-K3.1's indexer, for the baselines to
run where vLLM is not that image's."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["quantize_queries_and_weights", "score_paged", "store_keys"]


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
def _quantize_query_weights(
    Q,
    Payload,
    Scales,
    Weights,
    Scaled,
    Starts,
    RelStarts,
    weight_scale,
    num_rows,
    num_starts,
    offset,
    limit,
    QS: tl.constexpr,
    QH: tl.constexpr,
    WS: tl.constexpr,
    H: tl.constexpr,
    HB: tl.constexpr,
):
    # One program quantizes HB heads of a row (the per-head kernel's layout).
    row, block = tl.program_id(0), tl.program_id(1)
    if row < num_rows:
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
        # Same FP32 product as weights.float() * weight_scale.
        weight = tl.load(Weights + row * WS + head, valid, 0.0).to(tl.float32)
        tl.store(Scaled + row * H + head, weight * weight_scale, valid)
    # Tile-relative request starts, clamped to the tile's rows.
    index = row * tl.num_programs(1) + block
    if index < num_starts:
        start = tl.load(Starts + index) - offset
        tl.store(RelStarts + index, tl.minimum(tl.maximum(start, 0), limit))


@triton.jit
def _store_key(values, Cache, slot, CS: tl.constexpr):
    packed, scales = _quantize(values, 4)
    page, offset = slot // 64, slot % 64
    byte = tl.arange(0, 64)
    tl.store(Cache + page * CS + (byte // 16) * 1024 + offset * 16 + byte % 16, packed)
    # AITER's 64-slot scale axis is a transposed 16 x 4 tile.
    shuffled = (offset % 16) * 4 + offset // 16
    tl.store(Cache + page * CS + 4096 + tl.arange(0, 4) * 64 + shuffled, scales)


@triton.jit
def _quantize_key(K, Cache, Slots, KS: tl.constexpr, CS: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    if slot >= 0:
        values = tl.load(K + row * KS + tl.arange(0, 128)).to(tl.float32)
        _store_key(values, Cache, slot, CS)


def _query_buffers(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if q.ndim != 3 or q.shape[2] != 128 or q.stride(2) != 1:
        raise ValueError("FP4 index queries require contiguous 128-element heads")
    rows, heads, _ = q.shape
    if heads not in (16, 32, 64):
        raise ValueError("FP4 row-group queries support 16, 32 or 64 heads")
    payload = torch.empty((rows, heads, 64), device=q.device, dtype=torch.uint8)
    scales = torch.empty((rows, 1, 4, 16, 4), device=q.device, dtype=torch.uint8)
    return payload, scales


def cache_views(cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """View index sections as payload/scales without copying across MLA pages."""
    if (
        cache.dtype != torch.uint8
        or cache.ndim != 3
        or cache.shape[1:] != (64, 68)
        or cache.stride(2) != 1
        or cache.stride(1) != 68
        or cache.stride(0) < 4352
    ):
        raise ValueError("FP4 index cache requires uint8 [pages, 64, 68] sections")
    pages, stride, start = cache.shape[0], cache.stride(0), cache.storage_offset()
    payload = cache.as_strided((pages, 1, 4, 64, 16), (stride, 4096, 1024, 16, 1), start)
    scales = cache.as_strided((pages, 1, 4, 64), (stride, 256, 64, 1), start + 4096)
    return payload, scales


def store_keys(keys: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor) -> None:
    """Quantize normalized keys into merged cache pages; negative slots are padding."""
    cache_views(cache)
    if keys.ndim != 2 or keys.shape[1] != 128 or keys.stride(1) != 1:
        raise ValueError("FP4 index keys require contiguous 128-element rows")
    if slots.ndim != 1 or slots.numel() != keys.shape[0] or slots.stride(0) != 1:
        raise ValueError("Each key requires one contiguous slot entry")
    if keys.shape[0]:
        _quantize_key[(keys.shape[0],)](keys, cache, slots, keys.stride(0), cache.stride(0))


def quantize_queries_and_weights(
    q: torch.Tensor,
    weights: torch.Tensor,
    weight_scale: float,
    starts: torch.Tensor,
    offset: int,
    limit: int,
    heads_per_program: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """quantize_queries plus the decode tile's FP32 weights and starts, one launch.

    Returns (payload, scales, weights.float() * weight_scale,
    (starts - offset).clamp(0, limit)).
    """
    payload, scales = _query_buffers(q)
    rows, heads, _ = q.shape
    if weights.shape != (rows, heads) or weights.stride(1) != 1:
        raise ValueError("Head weights require contiguous [rows, heads] entries")
    if starts.ndim != 1 or starts.stride(0) != 1:
        raise ValueError("Request starts must be one contiguous dimension")
    scaled = torch.empty((rows, heads), device=q.device, dtype=torch.float32)
    rel_starts = torch.empty_like(starts)
    blocks = 64 // heads_per_program
    grid = max(rows, triton.cdiv(starts.numel(), blocks))
    if grid:
        _quantize_query_weights[(grid, blocks)](
            q,
            payload,
            scales,
            weights,
            scaled,
            starts,
            rel_starts,
            weight_scale,
            rows,
            starts.numel(),
            offset,
            limit,
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            heads,
            heads_per_program,
        )
    return payload, scales, scaled, rel_starts


def score_paged(
    query: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    block_table: torch.Tensor,
    query_starts: torch.Tensor,
    row_ends: torch.Tensor,
    max_query_len: int,
    quantized: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Score one bounded query tile using shared-key row-group FP4 MLA logits.

    Weights include the model's head/softmax factors, but not FP4 group scales.
    The AITER reader must support physical page strides for merged caches.
    quantized passes the query's (payload, scales) already computed.
    """
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup import (
        flydsl_pa_mqa_logits_fp4_rowgroup,
        make_fp4_mqa_plan,
    )

    width = block_table.shape[1] * 64
    output = torch.empty((query.shape[0], width), dtype=torch.float32, device=query.device)
    if not output.numel() or query_starts.numel() <= 1:
        return output
    payload, scales = cache_views(cache)
    q_payload, q_scales = quantized
    plan = make_fp4_mqa_plan(
        num_seqs=query_starts.numel() - 1,
        max_qlen=max_query_len,
        num_rows=query.shape[0],
        heads=query.shape[1],
        page_size=64,
        max_seq_len=width,
    )
    return flydsl_pa_mqa_logits_fp4_rowgroup(
        plan,
        q_payload,
        q_scales,
        payload,
        scales,
        block_table,
        weights,
        query_starts,
        row_ends,
        out=output,
    )
