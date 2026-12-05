# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's MoE sort and stage-1 mxfp8 activation quant in one launch.

aiter's fused_moe runs, for DeepSeek-V4.1's A8W4 experts (hidden 5120, 384 + 1 fused shared experts,
top 6 + 1), a sort (sglang's small-sort patch or aiter's own) and then aiter's
fused_dynamic_mxfp8_quant_moe_sort: two launches. sglang's patch fuses the two only where hidden is a
multiple of 2048 and the pairs are few. Here pid 0 sorts (every block's expert, then every expert's
padding tail in one masked store), the next CTAs zero moe_buf, and one CTA per token recomputes the expert
histogram and its own pairs' sorted rows (no grid-wide barrier), quantizes its row and writes the e8m0
scale bytes of every one of its pairs at aiter's swizzled address.

Output layouts are aiter's (as sglang's moe_sorting_small writes them):
  sorted_ids[i]        = (topk_slot << 24) | token   (padding: (topk << 24) | M)
  sorted_weights       = pair weight                 (padding: 0)
  sorted_expert_ids[b] = expert of block b
  num_valid_ids        = [num_blocks * block_size, M]
  qout                 = per-token fp8 rows; e8m0 RoundUp scale byte per (sorted_row, group)
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M", "moe_buf_numel", "num_buf"])
def _dsv4_sort_quant_kernel(
    topk_ids_ptr,  # [M, TOPK] i32
    topk_weights_ptr,  # [M, TOPK] fp32
    sorted_ids_ptr,
    sorted_weights_ptr,
    sorted_expert_ids_ptr,
    num_valid_ids_ptr,
    moe_buf_ptr,
    moe_buf_numel,
    x_ptr,  # [M, N_COLS] bf16
    qout_ptr,  # [M, N_COLS] fp8
    qscale_ptr,  # swizzled e8m0 bytes, one per (sorted_row, group)
    scratch_ptr,  # [E_POW2] i32, pid 0's copy of the histogram
    M,
    TOPK: tl.constexpr,
    K_POW2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    P_POW2: tl.constexpr,
    E_POW2: tl.constexpr,
    BUF_BLOCK: tl.constexpr,
    num_buf,
    N_COLS: tl.constexpr,
    QCHUNK: tl.constexpr,
    SCALEN_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    P = M * TOPK
    offs_p = tl.arange(0, P_POW2)
    valid = offs_p < P
    offs_e = tl.arange(0, E_POW2)

    if pid == 0:
        e = tl.load(topk_ids_ptr + offs_p, mask=valid, other=E_POW2 - 1)
        cnt = tl.where(offs_e < E_POW2 - 1, tl.histogram(e, E_POW2), 0)
        # the expert of every block and the padding tail of every expert's region; the real pairs are
        # written by the token CTAs, which know their own sorted rows
        # on gfx950 masks and compares on tl.histogram's result come out wrong; a round trip through
        # memory gives it an ordinary layout
        tl.store(scratch_ptr + offs_e, cnt)
        tl.debug_barrier()
        cnt = tl.load(scratch_ptr + offs_e)
        blocks = (cnt + BLOCK_SIZE - 1) // BLOCK_SIZE
        start_e = (tl.cumsum(blocks, 0) - blocks) * BLOCK_SIZE
        num_valid = tl.sum(blocks, 0) * BLOCK_SIZE
        start_block = start_e // BLOCK_SIZE
        for j in range(0, tl.max(blocks, 0)):
            tl.store(sorted_expert_ids_ptr + start_block + j, offs_e, mask=j < blocks)
        # every expert's padding tail [start + cnt, start + blocks * BLOCK_SIZE) in one masked store
        pad_val = (TOPK << 24) | M
        offs_j = tl.arange(0, BLOCK_SIZE)
        pad_pos = (start_e + cnt)[:, None] + offs_j[None, :]
        pad_m = (offs_j[None, :] < (blocks * BLOCK_SIZE - cnt)[:, None]) & (offs_e < E_POW2 - 1)[:, None]
        tl.store(sorted_ids_ptr + pad_pos, tl.full((E_POW2, BLOCK_SIZE), 0, tl.int32) + pad_val, mask=pad_m)
        tl.store(sorted_weights_ptr + pad_pos, tl.zeros((E_POW2, BLOCK_SIZE), tl.float32), mask=pad_m)
        tl.store(num_valid_ids_ptr + tl.arange(0, 2), tl.where(tl.arange(0, 2) == 0, num_valid, M))
    elif pid <= num_buf:
        offs = (pid - 1) * BUF_BLOCK + tl.arange(0, BUF_BLOCK)
        tl.store(
            moe_buf_ptr + offs,
            tl.zeros((BUF_BLOCK,), moe_buf_ptr.dtype.element_ty),
            mask=offs < moe_buf_numel,
        )
    elif pid - num_buf - 1 < M:
        # each token CTA recomputes the histogram: the moe_buf CTAs skip it
        e = tl.load(topk_ids_ptr + offs_p, mask=valid, other=E_POW2 - 1)
        cnt = tl.where(offs_e < E_POW2 - 1, tl.histogram(e, E_POW2), 0)
        blocks = (cnt + BLOCK_SIZE - 1) // BLOCK_SIZE
        start_e = (tl.cumsum(blocks, 0) - blocks) * BLOCK_SIZE
        t = pid - num_buf - 1
        offs_k = tl.arange(0, K_POW2)
        mk = offs_k < TOPK
        pk = t * TOPK + offs_k
        ek = tl.load(topk_ids_ptr + pk, mask=mk, other=0)
        before = (e[None, :] == ek[:, None]) & (offs_p[None, :] < pk[:, None])
        rank = tl.sum(before.to(tl.int32), axis=1)
        dest = tl.gather(start_e, ek, 0) + rank
        wk = tl.load(topk_weights_ptr + pk, mask=mk, other=0.0)
        tl.store(sorted_ids_ptr + dest, (offs_k << 24) | t, mask=mk)
        tl.store(sorted_weights_ptr + dest, wk, mask=mk)
        # as aiter's quant does: a pair of weight zero (a row sglang masked out) gets scale byte 0, and
        # a token none of whose pairs carries weight gets a zero row
        live_k = wk != 0.0
        live = tl.max(live_k.to(tl.int32), axis=0) > 0
        base_sw = (dest // 32) * (SCALEN_PAD * 32) + (dest % 16) * 4 + (dest % 32) // 16
        offs_q = tl.arange(0, QCHUNK)
        offs_g = tl.arange(0, QCHUNK // 32)
        for c in tl.static_range(N_COLS // QCHUNK):
            c0 = c * QCHUNK
            x = tl.load(x_ptr + t * N_COLS + c0 + offs_q).to(tl.float32)
            x2 = tl.reshape(x, (QCHUNK // 32, 32))
            amax = tl.maximum(tl.max(tl.abs(x2), axis=1), 1e-10)
            sf = amax * (1.0 / 448.0)
            bits = sf.to(tl.int32, bitcast=True)
            exp = (bits >> 23) & 0xFF
            exp = tl.where((bits & 0x7FFFFF) != 0, exp + 1, exp)
            scale = (exp << 23).to(tl.float32, bitcast=True)
            q = tl.where(live, tl.clamp(x2 / scale[:, None], -448.0, 448.0), 0.0)
            tl.store(
                qout_ptr + t * N_COLS + c0 + offs_q, tl.reshape(q, (QCHUNK,)).to(qout_ptr.dtype.element_ty)
            )
            y = c0 // 32 + offs_g
            sw = base_sw[:, None] + ((y // 8) * 256 + (y % 4) * 64 + ((y % 8) // 4) * 2)[None, :]
            scale_bytes = tl.where(live_k[:, None], exp[None, :], 0).to(tl.uint8)
            tl.store(qscale_ptr + sw, scale_bytes, mask=mk[:, None])


def sort_quant(
    topk_ids,
    topk_weights,
    x,
    sorted_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    moe_buf,
    block_size,
    num_experts,
    qout,
    qscale,
):
    import torch

    m, topk = topk_ids.shape
    p = m * topk
    n_cols = x.shape[-1]
    buf_block = 16384
    num_buf = triton.cdiv(max(moe_buf.numel(), 1), buf_block)
    grid = (1 + num_buf + m,)
    _dsv4_sort_quant_kernel[grid](
        topk_ids,
        topk_weights,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        moe_buf,
        moe_buf.numel(),
        x,
        qout,
        qscale,
        torch.empty(triton.next_power_of_2(num_experts + 1), dtype=torch.int32, device=x.device),
        m,
        TOPK=topk,
        K_POW2=triton.next_power_of_2(topk),
        BLOCK_SIZE=block_size,
        P_POW2=max(triton.next_power_of_2(p), 16),
        E_POW2=triton.next_power_of_2(num_experts + 1),
        BUF_BLOCK=buf_block,
        num_buf=num_buf,
        N_COLS=n_cols,
        QCHUNK=1024,
        SCALEN_PAD=((n_cols // 32 + 7) // 8) * 8,
        num_warps=4,
    )
