###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright contributors to the vLLM project
#
# Adapted from vLLM (https://github.com/vllm-project/vllm)
# Source: vllm/model_executor/kernels/linear/mxfp8/rocm_native.py, vLLM 0.35.0
# Modified by Advanced Micro Devices, Inc. for the AKLR project.
# Modified for aklr/plugins/vllm/layers/mxfp8_gemm: the GEMM kernel, its launcher and its tile selection as is,
# with gfx950's (CDNA4) branches fixed; the layer class and the fused-quant path left out
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of AKLR (see LICENSE).
###############################################################################

"""vLLM's MXFP8 ``tl.dot_scaled`` GEMM for gfx950, for the baseline to run without vLLM."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

__all__ = ["mxfp8_dot_scaled_gemm"]

_FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
_TINY = float(torch.finfo(torch.float32).tiny)


@triton.jit
def _quant_mxfp8_tile(x, FP8_MAX: tl.constexpr, TINY: tl.constexpr):
    """MXFP8-quantize a [BLOCK_M, BLOCK_K] tile: bit-exact with
    ``mxfp8_e4m3_quantize`` (see ``_mxfp8_quant_triton_kernel`` for why the
    scale is applied as a reciprocal)."""
    BM: tl.constexpr = x.shape[0]
    BK: tl.constexpr = x.shape[1]
    xb = tl.reshape(x.to(tl.float32), (BM, BK // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(xb), axis=2), TINY)
    sb = tl.ceil(tl.log2(amax / FP8_MAX)) + 127.0
    sb = tl.minimum(tl.maximum(sb, 0.0), 254.0)
    rescale = tl.exp2(127.0 - sb)
    xq = tl.reshape((xb * rescale[:, :, None]).to(tl.float8e4nv), (BM, BK))
    return xq, sb.to(tl.uint8)


@triton.jit
def _mxfp8_linear_kernel(
    x_ptr,
    xs_ptr,
    w_ptr,
    ws_ptr,
    out_ptr,
    M,
    N,
    K: tl.constexpr,
    stride_xm,
    stride_xk,
    stride_xsm,
    stride_xsk,
    stride_wn,
    stride_wk,
    stride_wsn,
    stride_wsk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    QUANT_X: tl.constexpr,
    QUANT_ROWS: tl.constexpr,
    FP8_MAX: tl.constexpr,
    TINY: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    # Rows of x that are loaded: all BLOCK_M, or with QUANT_X the first
    # QUANT_ROWS (a power of 2 >= the rows this tile stores).
    offs_xm = pid_m * BLOCK_M + tl.arange(0, QUANT_ROWS)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_sk = tl.arange(0, BLOCK_K // 32)
    m_mask = offs_m < M
    xm_mask = offs_xm < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + offs_xm[:, None] * stride_xm + offs_k[None, :] * stride_xk
    xs_ptrs = xs_ptr + offs_m[:, None] * stride_xsm + offs_sk[None, :] * stride_xsk
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
    ws_ptrs = ws_ptr + offs_n[:, None] * stride_wsn + offs_sk[None, :] * stride_wsk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        if QUANT_X:
            # x is the unquantized activation; every N-tile quantizes its own
            # copy, which is cheaper than a separate quant launch at small M.
            xf = tl.load(x_ptrs, mask=xm_mask[:, None], other=0.0)
            w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
            ws = tl.load(ws_ptrs, mask=n_mask[:, None], other=0)
            x, xs = _quant_mxfp8_tile(xf, FP8_MAX, TINY)
            if QUANT_ROWS < BLOCK_M:
                # BLOCK_M is the smallest MFMA tile; repeating the quantized
                # rows fills it, and rows >= M are never stored.
                REPS: tl.constexpr = BLOCK_M // QUANT_ROWS
                x = tl.reshape(
                    tl.broadcast_to(x[None, :, :], (REPS, QUANT_ROWS, BLOCK_K)),
                    (BLOCK_M, BLOCK_K),
                )
                xs = tl.reshape(
                    tl.broadcast_to(xs[None, :, :], (REPS, QUANT_ROWS, BLOCK_K // 32)),
                    (BLOCK_M, BLOCK_K // 32),
                )
        else:
            x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
            w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
            xs = tl.load(xs_ptrs, mask=m_mask[:, None], other=0)
            ws = tl.load(ws_ptrs, mask=n_mask[:, None], other=0)
            xs_ptrs += (BLOCK_K // 32) * stride_xsk
        acc += tl.dot_scaled(x, xs, "e4m3", w.T, ws, "e4m3")
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk
        ws_ptrs += (BLOCK_K // 32) * stride_wsk

    o_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


def _launch(
    x: torch.Tensor,
    x_scale: torch.Tensor | None,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor,
    block_m: int,
    block_n: int,
    block_k: int,
    num_warps: int,
    num_stages: int,
) -> None:
    """``out = x @ w.T``. ``x_scale`` None means ``x`` is the unquantized
    activation and is MXFP8-quantized inside the kernel."""
    M, K = x.shape
    N = w.shape[0]
    quant_x = x_scale is None
    xs = x if x_scale is None else x_scale  # Unused by the kernel if quant_x.
    # Quantizing only the rows that can be stored keeps the fused quant's cost
    # (serial per N-tile) from scaling with BLOCK_M at M < BLOCK_M. At
    # BLOCK_K=128 that cost is small and repeating the rows costs more.
    if quant_x and block_k >= 256:
        quant_rows = min(block_m, triton.next_power_of_2(M))
    else:
        quant_rows = block_m
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    _mxfp8_linear_kernel[grid](
        x,
        xs,
        w,
        w_scale,
        out,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        xs.stride(0),
        xs.stride(1),
        w.stride(0),
        w.stride(1),
        w_scale.stride(0),
        w_scale.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        QUANT_X=quant_x,
        QUANT_ROWS=quant_rows,
        FP8_MAX=_FP8_MAX,
        TINY=_TINY,
        num_warps=num_warps,
        num_stages=num_stages,
    )


# gfx950's: _ON_GFX950 and _ON_CDNA4 hold
_BK256_STAGES = 2
_ON_CDNA4 = True


# gfx950 tiles for the MiniMax-M3.1 MXFP8 linears (TP4, and TP2 qkv / dense gate_up),
# keyed by the local (N, K).
# Each row is (largest M it covers, tile); None, or an M past the last row, uses
# the generic selection below. Tuned by CUDA-graph replay over rotating weights.
_M31_TILES = {
    (2560, 6144): (
        (16, (16, 16, 1024, 2, 3)),
        (32, (32, 16, 1024, 2, 3)),
        (48, (16, 16, 1024, 2, 2)),
        (96, (32, 32, 512, 2, 3)),
        (192, (64, 32, 512, 2, 3)),
        (256, (64, 64, 512, 4, 2)),
    ),
    (2304, 6144): (
        (16, (16, 16, 1024, 2, 3)),
        (32, (32, 16, 1024, 2, 3)),
        (48, (16, 16, 1024, 2, 2)),
        (96, (32, 32, 512, 2, 3)),
        (192, (64, 32, 512, 2, 3)),
        (256, (64, 64, 512, 4, 2)),
    ),
    (6144, 2048): (
        (16, (16, 32, 512, 2, 3)),
        (32, (32, 32, 512, 2, 3)),
        (64, (64, 32, 512, 2, 3)),
        (128, (64, 64, 512, 4, 2)),
        (256, (128, 64, 256, 8, 3)),
    ),
    (1536, 6144): (
        (32, (16, 16, 1024, 2, 3)),
        (64, (32, 16, 1024, 2, 3)),
        (80, (16, 16, 1024, 2, 2)),
        (160, (32, 32, 512, 2, 3)),
        (256, (64, 32, 512, 2, 3)),
    ),
    (6144, 768): (
        (16, (16, 16, 256, 2, 3)),
        (32, (32, 16, 256, 2, 3)),
        (64, (64, 32, 256, 4, 3)),
        (128, (64, 64, 256, 4, 3)),
        (256, (128, 64, 256, 8, 3)),
    ),
    (6144, 6144): (
        (16, None),
        (32, (32, 32, 512, 2, 3)),
        (64, (64, 32, 512, 2, 3)),
        (128, (64, 64, 512, 4, 2)),
        (256, (128, 64, 256, 8, 2)),
    ),
    (6144, 3072): (
        (16, (16, 32, 1024, 2, 3)),
        (32, (32, 32, 512, 2, 3)),
        (64, (64, 32, 512, 2, 3)),
        (128, (64, 64, 512, 4, 2)),
        (256, (128, 64, 256, 8, 2)),
    ),
    (4992, 6144): (
        (16, None),
        (32, (32, 32, 512, 2, 3)),
        (64, (64, 32, 512, 2, 3)),
        (128, (64, 64, 512, 4, 2)),
        (192, None),
        (256, (64, 64, 256, 4, 2)),
    ),
    (12288, 6144): (
        (16, None),
        (32, (32, 16, 512, 2, 2)),
        (64, (64, 64, 512, 4, 2)),
        (192, (64, 64, 256, 4, 2)),
        (256, (64, 64, 512, 4, 2)),
    ),
}


@functools.cache
def _num_compute_units():
    return torch.cuda.get_device_properties(0).multi_processor_count


def _wide_prefill_tile_pays(M, N):
    """Whether the 256x256x128 large-prefill tile beats the 128x128 one."""
    cus = _num_compute_units()
    waves_128 = triton.cdiv(triton.cdiv(M, 128) * triton.cdiv(N, 128), cus)
    waves_256 = triton.cdiv(triton.cdiv(M, 256) * triton.cdiv(N, 256), cus)
    return 3 * waves_128 >= 10 * waves_256


def _select_m31_cfg(M, N, K):
    for max_m, cfg in _M31_TILES.get((N, K), ()):
        if max_m >= M:
            return cfg
    return None


def _select_cfg(M, N, K):
    """(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) — graph-tuned on gfx950.

    The M-bucketed, shape-adaptive tile selection here is the speedup over the
    upstream 2-bucket launcher. Tiles are pipelined (num_stages>=2, larger BLOCK_K)
    and occupancy- and shape-aware: keyed on the LOCAL (M, N, K), so it adapts to the
    TP-sharded shapes (e.g. MiniMax-M3 TP=4 vs TP=8, where local N and K differ) —
    large-K prefill uses BLOCK_K=256; short-K (K=768) widens N. BLOCK_K must divide K
    (the K-loop is unmasked), so every BLOCK_K below is guarded to be K-divisible
    (served K: 384/768/1024/2048/6144).
    """
    if _ON_CDNA4:
        cfg = _select_m31_cfg(M, N, K)
        if cfg is not None:
            return cfg
    if M <= 64:
        # decode (M in {1,32,64}): tiny-M GEMV is weight-BW + GPU-OCCUPANCY bound. The
        # lever is NARROW BLOCK_N=16 (maximize N-tiles so more CUs stream the weight in
        # parallel) + LARGE BLOCK_K (fewer K-iters, bigger coalesced weight loads).
        # Tuned by CUDA-graph replay latency. Optimal at both TP=4 and TP=8.
        if K % 1024 == 0:  # K=2048, 6144 -> graph-best 16x16x1024 (all M)
            return 16, 16, 1024, 2, 2
        if K % 512 == 0:
            return 16, 16, 512, 2, 3
        if K % 256 == 0:  # K=768 (shared_down) -> graph-best 16x32x256
            return 16, 32, 256, 4, 3
        return 16, 32, 128, 4, 3
    # mid-M (65..256) on SMALL local-N: still occupancy-bound (a 64x64 tile makes too
    # few N-tiles), so the narrow-BLOCK_N decode-style tile fills the CUs better.
    # N<=1536 covers the real fused-qkv local N at TP=8: q heads shard but the GQA KV
    # (4) + sparse-indexer (4) heads are < TP=8, so vLLM replicates them to 1/rank ->
    # N = 1024 + 4*128 = 1536 (not 2560/2=1280). For the wider 1280<N<=1536 band the
    # narrow tile only wins up to M=128 (at M=256 the 64x64 tile is better), so cap it
    # there; N<=1280 keeps the narrow tile through M=256. TP=4 qkv N=2560 is unchanged.
    if (M <= 256 and N <= 1280) or (M <= 128 and N <= 1536):
        if K % 1024 == 0:
            return 16, 16, 1024, 2, 2
        if K % 512 == 0:
            return 16, 16, 512, 2, 3
        if K % 256 == 0:
            return 16, 16, 256, 2, 3
        return 16, 16, 128, 2, 3
    # right-sized launch grid (host-side), used to gate the tall 256-BLOCK_M tile.
    occ = triton.cdiv(M, 256) * triton.cdiv(N, 128)
    if K <= 1024:  # short-K (shared_down K=384/768; TP=8 o_proj K=1024)
        if M <= 256:
            return (64, 64, 256, 8, 2) if K % 256 == 0 else (64, 64, 128, 8, 2)
        # large prefill. (The former 256x128x256 tall tile was faster only on triton
        # 3.6; on triton 3.7 its large BLOCK_M register/LDS footprint spills or hits
        # "out of resources", so use 128x128x256 -- within the known-good footprint.)
        if M >= 4096 and K >= 1024 and K % 256 == 0 and occ >= 256:
            return 128, 128, 256, 8, _BK256_STAGES
        return 128, 128, 128, 8, 3
    # large-K (K >= 2048). BLOCK_K is K-divisibility-guarded (the K-loop is unmasked):
    # served large-K is 2048/6144 (%256==0), but fall back to 128 (always divides, since
    # the entry requires K%128==0) for any other K to stay correct.
    if M <= 256:  # conc~128 decode + small prefill chunk: occupancy tile
        if K % 512 == 0:
            return 64, 64, 512, 8, 2
        return (64, 64, 256, 8, 2) if K % 256 == 0 else (64, 64, 128, 8, 2)
    if M <= 1024:  # medium prefill chunk: BN=64 keeps small-N occupied
        return (128, 64, 256, 8, 3) if K % 256 == 0 else (128, 64, 128, 8, 3)
    # BLOCK_K=128 keeps the 256x256 tile within the LDS footprint of 128x128x256.
    if N > 1024 and _wide_prefill_tile_pays(M, N):
        return 256, 256, 128, 4, 2
    # large prefill (M > 1024). The previously graph-tuned tall 256x128x256 and deep
    # 128x128x512 tiles won only on triton 3.6; on triton 3.7 their larger BLOCK_M /
    # BLOCK_K register+LDS footprint spills (or hits "out of resources" on stricter
    # ROCm/triton builds). The 128x128x256 tile is equal-or-faster on triton 3.7 (the
    # M=4096,N=2048,K=6144 shape: ~104us vs the 256x128x256 tile's ~184us), within ~5%
    # on 3.6, and inside the footprint of the tiles used elsewhere in this selector.
    # Covers the qkv-class local N=1536 (TP=8 qkv / TP=4 shared_gate_up) and the deep-K
    # / very-large-M shapes.
    if K % 256 == 0 and (1280 < N <= 1536 or (occ >= 128 and (K >= 4096 or M >= 4096))):
        return 128, 128, 256, 8, _BK256_STAGES
    # small local-N (e.g. TP=8 shared_gate_up N=768): a 64-wide BLOCK_N doubles the
    # N-tile count -> better CU fill than 128x128 at this mid-large M (~1.4x there).
    if N <= 1024 and K % 256 == 0:
        return 128, 64, 256, 8, 3
    return (128, 128, 256, 8, 2) if K % 256 == 0 else (128, 256, 128, 8, 3)


def mxfp8_dot_scaled_gemm(x_q, x_scale, w, w_scale, out):
    """``out = x_q @ w.T`` as vLLM's ``_mxfp8_dot_scaled_gemm`` runs it, into ``out``; the e8m0 scales as bytes."""
    M, K = x_q.shape
    N = w.shape[0]
    _launch(x_q, x_scale.view(torch.uint8), w, w_scale.view(torch.uint8), out, *_select_cfg(M, N, K))
    return out
