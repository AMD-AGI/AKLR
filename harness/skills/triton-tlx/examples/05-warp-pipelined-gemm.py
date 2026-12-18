# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Split the loop of an LDS-ring GEMM into an "mfma" and a "mem" warp-pipeline stage.

The prologue fills all slots and loads the first operands into registers. Iteration k waits outside the stages,
multiplies tile k from registers, refills slot k % S with tile k + S and reads tile k + 1. The layout follows the
uTLX plugin's gfx950 addmm warp-pipeline core (triton-lang/triton-ext, utlx_plugin/inductor).
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx


@triton.jit
def warp_pipelined_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_BUFFERS: tl.constexpr,
):
    # c = a @ b.T with a (M, K) and b (N, K), both row-major.
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b_ptr + offs_n[:, None] * K + offs_k[None, :]
    a_bufs = tlx.local_alloc((BLOCK_M, BLOCK_K), tlx.dtype_of(a_ptr), NUM_BUFFERS)
    b_bufs = tlx.local_alloc((BLOCK_N, BLOCK_K), tlx.dtype_of(b_ptr), NUM_BUFFERS)
    k_iters = K // BLOCK_K

    # Fill every slot. One group per tile keeps wait counts in tiles.
    for i in tl.static_range(NUM_BUFFERS):
        tok_a = tlx.async_load(a_ptrs + i * BLOCK_K, tlx.local_view(a_bufs, i))
        tok_b = tlx.async_load(b_ptrs + i * BLOCK_K, tlx.local_view(b_bufs, i))
        tlx.async_load_commit_group([tok_a, tok_b])
    tlx.async_load_wait_group(NUM_BUFFERS - 2)
    a = tlx.local_load(tlx.local_view(a_bufs, 0))
    b = tlx.local_load(tlx.local_trans(tlx.local_view(b_bufs, 0)))

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(k_iters - NUM_BUFFERS):
        refill = (k % NUM_BUFFERS).to(tl.int32)
        nxt = ((k + 1) % NUM_BUFFERS).to(tl.int32)
        # Keep the wait outside the stages: tile k + 1 must be in LDS before the mem stage reads it.
        tlx.async_load_wait_group(NUM_BUFFERS - 2)
        with tlx.warp_pipeline_stage("mfma", priority=0):
            acc = tl.dot(a, b, acc)
        with tlx.warp_pipeline_stage("mem", priority=1):
            k_refill = (k + NUM_BUFFERS) * BLOCK_K
            tok_a = tlx.async_load(a_ptrs + k_refill, tlx.local_view(a_bufs, refill))
            tok_b = tlx.async_load(b_ptrs + k_refill, tlx.local_view(b_bufs, refill))
            tlx.async_load_commit_group([tok_a, tok_b])
            a = tlx.local_load(tlx.local_view(a_bufs, nxt))
            b = tlx.local_load(tlx.local_trans(tlx.local_view(b_bufs, nxt)))

    # Multiply the operands in registers before the drain reads the last slots.
    acc = tl.dot(a, b, acc)
    tlx.async_load_wait_group(0)
    for k in range(k_iters - NUM_BUFFERS + 1, k_iters):
        slot = (k % NUM_BUFFERS).to(tl.int32)
        a = tlx.local_load(tlx.local_view(a_bufs, slot))
        b = tlx.local_load(tlx.local_trans(tlx.local_view(b_bufs, slot)))
        acc = tl.dot(a, b, acc)

    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc)


if __name__ == "__main__":
    M, N, K = 256, 256, 1024
    BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS = 128, 128, 64, 3
    assert K % BLOCK_K == 0 and K // BLOCK_K > NUM_BUFFERS
    a = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
    c = torch.empty(M, N, dtype=torch.float32, device="cuda")

    # The explicit stages do the pipelining: num_stages=1 keeps Triton's own pipeliner off. Two groups of four
    # warps let the pass run one group a stage ahead of the other.
    warp_pipelined_gemm_kernel[(M // BLOCK_M, N // BLOCK_N)](
        a,
        b,
        c,
        N,
        K,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        NUM_BUFFERS=NUM_BUFFERS,
        num_warps=8,
        num_stages=1,
    )
    torch.cuda.synchronize()

    ref = a.float() @ b.float().T
    if torch.allclose(c, ref, atol=1e-2, rtol=1e-2):
        print("PASS")
    else:
        print("FAIL", (c - ref).abs().max().item())
        raise SystemExit(1)
