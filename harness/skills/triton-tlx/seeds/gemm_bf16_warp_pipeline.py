# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""bf16 GEMM out = a @ b.T in TLX for every M: A and B tiles go into an LDS ring by async copies, and the K loop
runs as an "mfma" and a "mem" warp-pipeline stage. A forge_task starting kernel for a plain gemm schema whose N is a
multiple of 64 and whose K is a multiple of 64 and at least 192 (for example gemm_n256_k4096). Rows past M are
masked, so small M runs the same TLX kernel with a smaller tile."""

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx


@triton.jit(do_not_specialize=["M"])
def _gemm(
    a_ptr,
    b_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_BUFFERS: tl.constexpr,
):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_a = (offs_m < M)[:, None]
    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b_ptr + offs_n[:, None] * K + offs_k[None, :]
    a_bufs = tlx.local_alloc((BLOCK_M, BLOCK_K), tlx.dtype_of(a_ptr), NUM_BUFFERS)
    b_bufs = tlx.local_alloc((BLOCK_N, BLOCK_K), tlx.dtype_of(b_ptr), NUM_BUFFERS)
    k_iters: tl.constexpr = K // BLOCK_K

    # Fill every slot, one commit group per K tile, and load tile 0 into registers.
    for i in tl.static_range(NUM_BUFFERS):
        tok_a = tlx.async_load(a_ptrs + i * BLOCK_K, tlx.local_view(a_bufs, i), mask=mask_a)
        tok_b = tlx.async_load(b_ptrs + i * BLOCK_K, tlx.local_view(b_bufs, i))
        tlx.async_load_commit_group([tok_a, tok_b])
    tlx.async_load_wait_group(NUM_BUFFERS - 2)
    a = tlx.local_load(tlx.local_view(a_bufs, 0))
    b = tlx.local_load(tlx.local_trans(tlx.local_view(b_bufs, 0)))

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(k_iters - NUM_BUFFERS):
        refill = (k % NUM_BUFFERS).to(tl.int32)
        nxt = ((k + 1) % NUM_BUFFERS).to(tl.int32)
        # The wait stays outside the stages: tile k + 1 is in LDS before the mem stage reads it.
        tlx.async_load_wait_group(NUM_BUFFERS - 2)
        with tlx.warp_pipeline_stage("mfma", priority=0):
            acc = tl.dot(a, b, acc)
        with tlx.warp_pipeline_stage("mem", priority=1):
            k_refill = (k + NUM_BUFFERS) * BLOCK_K
            tok_a = tlx.async_load(a_ptrs + k_refill, tlx.local_view(a_bufs, refill), mask=mask_a)
            tok_b = tlx.async_load(b_ptrs + k_refill, tlx.local_view(b_bufs, refill))
            tlx.async_load_commit_group([tok_a, tok_b])
            a = tlx.local_load(tlx.local_view(a_bufs, nxt))
            b = tlx.local_load(tlx.local_trans(tlx.local_view(b_bufs, nxt)))

    acc = tl.dot(a, b, acc)
    tlx.async_load_wait_group(0)
    for k in range(k_iters - NUM_BUFFERS + 1, k_iters):
        slot = (k % NUM_BUFFERS).to(tl.int32)
        a = tlx.local_load(tlx.local_view(a_bufs, slot))
        b = tlx.local_load(tlx.local_trans(tlx.local_view(b_bufs, slot)))
        acc = tl.dot(a, b, acc)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_a)


def run(*, a, b, trans_b, bias, out_dtype, out):
    m, k = a.shape
    n = b.shape[0]
    num_buffers = 3
    # The prologue fills every slot with its own K tile.
    assert k % 64 == 0 and k // 64 >= num_buffers, (
        f"K={k}: this kernel needs K a multiple of 64 and at least {64 * num_buffers}"
    )
    block_m = 16 if m <= 16 else 64 if m <= 64 else 128
    # num_stages=1 keeps Triton's own pipeliner off: the explicit stages pipeline the loop. Eight warps form the two
    # wave groups that the warp-pipeline pass staggers.
    _gemm[(triton.cdiv(m, block_m), n // 64)](
        a,
        b,
        out,
        m,
        N=n,
        K=k,
        BLOCK_M=block_m,
        BLOCK_N=64,
        BLOCK_K=64,
        NUM_BUFFERS=num_buffers,
        num_warps=8,
        num_stages=1,
    )
