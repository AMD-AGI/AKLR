# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A DSpark verify step's head in one launch: the tokens'
embeddings broadcast to the mHC streams (``embed`` then ``hc_broadcast``) and every Engram layer's rows of
this rank's shard (``EngramHasher``'s MODE_VERIFY hash ids, then ``engram_rows``), each value as those
kernels write it. The hash ids themselves are not kept: with the rows staged nothing reads them.

A program a (Engram layer, token, hash column) hashes its column's n-gram the way ``_engram_hash_kernel``
does and gathers its row; a program a (token, block of the hidden width) copies the embedding row four
times. On MI355X a graph's kernel node costs ~4.3 us whatever it does: four become one."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.embeddings.engram_gather import _E8M0_ZERO

from aklr.plugins.sglang.models.deepseek_v41.engram_rows import MAX_LAYERS, _dequant_rows
from aklr.plugins.sglang.models.deepseek_v41.glue.metadata import _verify_meta

# by file under sglang/ (test_contract.py pins them)
SGLANG_READS = {
    "kernels/ops/embeddings/engram_gather.py": ("_E8M0_ZERO",),
    "kernels/ops/embeddings/engram_hash.py": ("_engram_hash_kernel",),
    "kernels/ops/layernorm/mhc.py": ("_hc_broadcast_kernel",),
    "srt/layers/engram.py": ("MM_PAD_SHIFT_VALUE", "EngramHasher"),
}

_EMBED_BLOCK = 1024


@triton.jit
def _hash_col(ids_ptr, pos_ptr, slots_ptr, hist_ptr, token_map_ptr, mult_ptr, primes_ptr, offsets_ptr, t, c, j,
              pad_id, image_token_id, mm_pad_shift, BLOCK: tl.constexpr, HAS_IMAGE: tl.constexpr, N: tl.constexpr,
              H: tl.constexpr):  # fmt: skip
    """``_engram_hash_kernel``'s MODE_VERIFY hash id of token ``t``, hash layer ``c``, column ``j``."""
    COLS: tl.constexpr = (N - 1) * H
    r = (t // BLOCK).to(tl.int64)
    off = t - (t // BLOCK) * BLOCK
    hrow = tl.load(slots_ptr + r).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int32)
    s = tl.arange(0, N)
    from_batch = tl.load(ids_ptr + tl.maximum(t - s, 0)).to(tl.int64)
    hcol = tl.minimum(tl.maximum(N - 2 - (s - off - 1), 0), N - 2)
    from_hist = tl.load(hist_ptr + hrow * (N - 1) + hcol).to(tl.int64)
    tok = tl.where(s <= off, from_batch, from_hist)
    blk = pos < s
    if HAS_IMAGE:
        tok = tl.where(tok >= mm_pad_shift, image_token_id, tok)
        blk = blk | (tok == image_token_id)
    blocked = tl.cumsum(blk.to(tl.int32), axis=0) > 0
    mapped = tl.load(token_map_ptr + tok).to(tl.int64)
    comp = tl.where(blocked, pad_id, mapped)
    i = j // H + 1
    prod = comp * tl.load(mult_ptr + c * N + s)
    rolling = tl.xor_sum(tl.where(s <= i, prod, 0), axis=0)
    return rolling % tl.load(primes_ptr + c * COLS + j) + tl.load(offsets_ptr + c * COLS + j)


@triton.jit
def _row(ids_ptr, pos_ptr, slots_ptr, hist_ptr, token_map_ptr, mult_ptr, primes_ptr, offsets_ptr, t, j, pad_id,
         image_token_id, mm_pad_shift, c, W, S, LO, HI, ROWS, row, BLOCK: tl.constexpr, HAS_IMAGE: tl.constexpr,
         N: tl.constexpr, H: tl.constexpr, DIM: tl.constexpr, BLK: tl.constexpr, E8M0_ZERO: tl.constexpr):  # fmt: skip
    """``_engram_rows_kernel``'s row of hash column ``j`` of token ``t``, hash layer ``c``."""
    idx = _hash_col(ids_ptr, pos_ptr, slots_ptr, hist_ptr, token_map_ptr, mult_ptr, primes_ptr, offsets_ptr, t, c, j,
                    pad_id, image_token_id, mm_pad_shift, BLOCK, HAS_IMAGE, N, H)  # fmt: skip
    owned = (idx >= LO) & (idx < HI)
    local = tl.where(owned, idx - LO, 0)
    offs = tl.arange(0, DIM)
    vals = _dequant_rows(W.to(tl.int64), S.to(tl.int64), local, offs, owned, DIM, BLK, E8M0_ZERO, False)
    tl.store(ROWS + row * DIM + offs, tl.where(owned, vals, 0.0).to(tl.bfloat16))


@triton.jit
def _verify_head_kernel(
    ids_ptr, pos_ptr, slots_ptr, hist_ptr, token_map_ptr, mult_ptr, primes_ptr, offsets_ptr,
    pad_id, image_token_id, mm_pad_shift, T,
    W0, S0, LO0, HI0, C0, W1, S1, LO1, HI1, C1, ROWS,
    EMB, Y, hidden, n_rows,
    BLOCK: tl.constexpr, HAS_IMAGE: tl.constexpr, N: tl.constexpr, H: tl.constexpr,
    DIM: tl.constexpr, BLK: tl.constexpr, E8M0_ZERO: tl.constexpr,
    HC: tl.constexpr, BLOCK_E: tl.constexpr, NB_E: tl.constexpr,
):  # fmt: skip
    _head(tl.program_id(0).to(tl.int64), ids_ptr, pos_ptr, slots_ptr, hist_ptr, token_map_ptr, mult_ptr,
          primes_ptr, offsets_ptr, pad_id, image_token_id, mm_pad_shift, T, W0, S0, LO0, HI0, C0, W1, S1, LO1, HI1,
          C1, ROWS, EMB, Y, hidden, n_rows, BLOCK, HAS_IMAGE, N, H, DIM, BLK, E8M0_ZERO, HC, BLOCK_E, NB_E)  # fmt: skip


@triton.jit
def _verify_head_meta_kernel(
    ids_ptr, pos_ptr, slots_ptr, hist_ptr, token_map_ptr, mult_ptr, primes_ptr, offsets_ptr,
    pad_id, image_token_id, mm_pad_shift, T,
    W0, S0, LO0, HI0, C0, W1, S1, LO1, HI1, C1, ROWS,
    EMB, Y, hidden, n_rows, n_head,
    SEQ, REQ, LOC, R2T, MAP, L32, L64, NEG, SWA, PT, PT1, PT2, C128_PI, rows, r2t_stride, map_n, num_cols, topk,
    BLOCK: tl.constexpr, HAS_IMAGE: tl.constexpr, N: tl.constexpr, H: tl.constexpr,
    DIM: tl.constexpr, BLK: tl.constexpr, E8M0_ZERO: tl.constexpr,
    HC: tl.constexpr, BLOCK_E: tl.constexpr, NB_E: tl.constexpr,
    QO: tl.constexpr, W: tl.constexpr, PAGE: tl.constexpr, C128P: tl.constexpr, W128: tl.constexpr,
    BPP1: tl.constexpr, BPP2: tl.constexpr, NEG_W: tl.constexpr, BLOCK_M: tl.constexpr, NB_M: tl.constexpr,
):  # fmt: skip
    """The head's programs, then ``metadata._verify_meta_kernel``'s (row, block) programs: the verify
    metadata and the head in one launch (aklr)."""
    pid = tl.program_id(0)
    if pid < n_head:
        _head(pid.to(tl.int64), ids_ptr, pos_ptr, slots_ptr, hist_ptr, token_map_ptr, mult_ptr, primes_ptr,
              offsets_ptr, pad_id, image_token_id, mm_pad_shift, T, W0, S0, LO0, HI0, C0, W1, S1, LO1, HI1, C1,
              ROWS, EMB, Y, hidden, n_rows, BLOCK, HAS_IMAGE, N, H, DIM, BLK, E8M0_ZERO, HC, BLOCK_E, NB_E)  # fmt: skip
    else:
        e = pid - n_head
        _verify_meta(e // NB_M, e % NB_M, SEQ, REQ, LOC, R2T, MAP, L32, L64, NEG, SWA, PT, PT1, PT2, C128_PI, rows,
                     r2t_stride, map_n, num_cols, topk, QO, W, PAGE, C128P, W128, BPP1, BPP2, NEG_W, BLOCK_M)  # fmt: skip


@triton.jit
def _head(
    pid, ids_ptr, pos_ptr, slots_ptr, hist_ptr, token_map_ptr, mult_ptr, primes_ptr, offsets_ptr,
    pad_id, image_token_id, mm_pad_shift, T,
    W0, S0, LO0, HI0, C0, W1, S1, LO1, HI1, C1, ROWS,
    EMB, Y, hidden, n_rows,
    BLOCK: tl.constexpr, HAS_IMAGE: tl.constexpr, N: tl.constexpr, H: tl.constexpr,
    DIM: tl.constexpr, BLK: tl.constexpr, E8M0_ZERO: tl.constexpr,
    HC: tl.constexpr, BLOCK_E: tl.constexpr, NB_E: tl.constexpr,
):  # fmt: skip
    COLS: tl.constexpr = (N - 1) * H
    if pid < n_rows:
        per = T * COLS
        k = pid // per
        rem = pid % per
        t = (rem // COLS).to(tl.int32)
        j = (rem % COLS).to(tl.int32)
        if k == 0:
            _row(ids_ptr, pos_ptr, slots_ptr, hist_ptr, token_map_ptr, mult_ptr, primes_ptr, offsets_ptr, t, j,
                 pad_id, image_token_id, mm_pad_shift, C0, W0, S0, LO0, HI0, ROWS, pid, BLOCK, HAS_IMAGE, N, H, DIM,
                 BLK, E8M0_ZERO)  # fmt: skip
        else:
            _row(ids_ptr, pos_ptr, slots_ptr, hist_ptr, token_map_ptr, mult_ptr, primes_ptr, offsets_ptr, t, j,
                 pad_id, image_token_id, mm_pad_shift, C1, W1, S1, LO1, HI1, ROWS, pid, BLOCK, HAS_IMAGE, N, H, DIM,
                 BLK, E8M0_ZERO)  # fmt: skip
    else:
        e = pid - n_rows
        te = e // NB_E
        offs = (e % NB_E) * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < hidden
        tok = tl.load(ids_ptr + te).to(tl.int64)
        x = tl.load(EMB + tok * hidden + offs, mask=mask)
        for h in tl.static_range(HC):
            tl.store(Y + (te * HC + h) * hidden + offs, x, mask=mask)


def verify_head(input_ids, positions, req_slots, hasher, block: int, full_embedding, hc_mult: int, layers: list,
                block_size: int, mm_pad_shift: int, meta=None):  # fmt: skip
    """``(y, rows)`` or None where this does not serve: ``y`` [T, hc_mult, hidden] the broadcast embeddings,
    ``rows`` [layers, T, heads, dim] bf16 this rank's shard rows (zeros elsewhere). ``layers``: (hash index,
    embed) per Engram layer. ``meta`` (aklr): ``metadata._verify_meta_kernel``'s (args, constexprs, rows,
    blocks a row) to run in the same launch."""
    T = input_ids.shape[0]
    hist = hasher.history
    L, N = hasher.multipliers.shape
    H = hasher.primes.shape[-1]
    if (
        T == 0
        or not 1 <= len(layers) <= MAX_LAYERS
        or T != req_slots.shape[0] * block
        or not input_ids.is_cuda
        or input_ids.dim() != 1
        or not input_ids.is_contiguous()
        or positions.shape != (T,)
        or not positions.is_contiguous()
        or not req_slots.is_contiguous()
        or hist is None
        or not hist.is_contiguous()
        or hist.shape[1] != N - 1
        or N & (N - 1)
        or H & (H - 1)
        or tuple(hasher.primes.shape) != (L, N - 1, H)
        or tuple(hasher.offsets.shape) != (L, (N - 1) * H)
        or not all(t.is_contiguous() for t in (hasher.multipliers, hasher.primes, hasher.offsets, hasher.token_map))
        or full_embedding.dim() != 2
        or not full_embedding.is_contiguous()
    ):
        return None
    hidden = full_embedding.shape[1]
    dim = layers[0][1].dim
    cols = (N - 1) * H
    y = full_embedding.new_empty(T, hc_mult, hidden)
    rows = torch.empty((len(layers), T, cols, dim), dtype=torch.bfloat16, device=input_ids.device)
    args = []
    for c, embed in layers + layers[-1:] * (MAX_LAYERS - len(layers)):
        w, s = embed._table_ptrs()
        args += [w, s, embed.row_start, embed.row_start + embed.rows, c]
    n_rows = len(layers) * T * cols
    nb = triton.cdiv(hidden, _EMBED_BLOCK)
    image = hasher.image_token_id
    head = (
        input_ids, positions, req_slots, hist, hasher.token_map, hasher.multipliers, hasher.primes, hasher.offsets,
        hasher.pad_id, image if image is not None else -1, mm_pad_shift, T,
        *args, rows, full_embedding, y, hidden, n_rows,
    )  # fmt: skip
    const = dict(
        BLOCK=block, HAS_IMAGE=image is not None, N=N, H=H, DIM=dim, BLK=block_size, E8M0_ZERO=_E8M0_ZERO,
        HC=hc_mult, BLOCK_E=_EMBED_BLOCK, NB_E=nb, num_warps=4,
    )  # fmt: skip
    n_head = n_rows + T * nb
    if meta is None:
        _verify_head_kernel[(n_head,)](*head, **const)
    else:
        margs, mconst, mrows, nbm = meta
        mconst = dict(mconst)
        mconst["BLOCK_M"] = mconst.pop("BLOCK")
        _verify_head_meta_kernel[(n_head + mrows * nbm,)](*head, n_head, *margs, **const, **mconst, NB_M=nbm)
    return y, rows
