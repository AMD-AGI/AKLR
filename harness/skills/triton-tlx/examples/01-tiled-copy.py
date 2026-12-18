# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Copy full tiles through LDS with one async group."""

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx


@triton.jit
def tiled_copy_kernel(src_ptr, dst_ptr, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs = offs_m[:, None] * N + offs_n[None, :]

    bufs = tlx.local_alloc((BLOCK_M, BLOCK_N), tlx.dtype_of(src_ptr), 1)
    tile = tlx.local_view(bufs, 0)
    token = tlx.async_load(src_ptr + offs, tile)
    tlx.async_load_commit_group([token])
    tlx.async_load_wait_group(0)
    tl.store(dst_ptr + offs, tlx.local_load(tile))


if __name__ == "__main__":
    M, N = 256, 512
    BLOCK_M, BLOCK_N = 64, 64
    src = torch.randn(M, N, dtype=torch.float16, device="cuda")
    dst = torch.empty_like(src)

    tiled_copy_kernel[(M // BLOCK_M, N // BLOCK_N)](
        src, dst, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4
    )
    torch.cuda.synchronize()

    if torch.equal(dst, src):
        print("PASS")
    else:
        print("FAIL", (dst.float() - src.float()).abs().max().item())
        raise SystemExit(1)
