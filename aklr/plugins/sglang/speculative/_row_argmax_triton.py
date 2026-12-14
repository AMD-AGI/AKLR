# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The two launches of ``dspark_verify_logits.shard_argmax``: a shard's best ``(value, index)`` per block of
its columns, and the best of every rank's. A pair is two float32 words, the index's bits in the second."""

import triton
import triton.language as tl


@triton.jit
def _pair(av, ai, bv, bi):
    # torch.argmax's order, as SGLang's row_argmax keeps it: a NaN first, then the greater value, then the
    # lower index
    an, bn = av != av, bv != bv
    take_a = (an & ~bn) | ((an == bn) & ((av > bv) | (((av == bv) | an) & (ai < bi))))
    return tl.where(take_a, av, bv), tl.where(take_a, ai, bi)


@triton.jit
def partial(
    X,
    P,
    N: tl.constexpr,
    SX: tl.constexpr,
    START: tl.constexpr,
    BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Program (row, block): the best of ``X[row, block * BLOCK ...]`` inside the shard's N columns, its
    index counted from START, to ``P[row, 2 * block]``."""
    row, block = tl.program_id(0), tl.program_id(1)
    ix = block * BLOCK + tl.arange(0, BLOCK)
    inside = ix < N
    v = tl.load(X + row * SX + ix, inside, float("-inf")).to(tl.float32)
    i = tl.where(inside, ix + START, 0x7FFFFFFF)
    best_v, best_i = tl.reduce((v, i), 0, _pair)
    at = (row * BLOCKS + block) * 2
    tl.store(P + at, best_v)
    tl.store(P + at + 1, best_i.to(tl.float32, bitcast=True))


@triton.jit
def finish(G, OUT, ROWS, BLOCKS: tl.constexpr, COUNT: tl.constexpr, LANES: tl.constexpr):
    """Program row: the best of the COUNT pairs the ranks hold for it in ``G`` (``[ranks * ROWS, 2 * BLOCKS]``,
    rank-major), its index to ``OUT[row]``."""
    row = tl.program_id(0)
    lane = tl.arange(0, LANES)
    inside = lane < COUNT
    at = (((lane // BLOCKS) * ROWS + row) * BLOCKS + lane % BLOCKS) * 2
    v = tl.load(G + at, inside, float("-inf"))
    i = tl.where(inside, tl.load(G + at + 1, inside, 0.0).to(tl.int32, bitcast=True), 0x7FFFFFFF)
    _, index = tl.reduce((v, i), 0, _pair)
    tl.store(OUT + row, index.to(tl.int64))
