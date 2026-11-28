# Created by OpenAI
"""Gluon MiniMax-M2 MoE for gfx950 on one rank at 8192 tokens: an fp32 sigmoid router with
correction bias and renormalized top-8 over 256 experts; gate-up and down projections of
the 64 experts this rank holds from expert_offset on (intermediate 1536), MXFP4 experts
(e2m1 values at an e8m0 scale per 32: the weights in sglang's 16 x 16 shuffled layout,
the scales e8m0-shuffled as aiter holds them); each projection takes its input quantized
to MXFP4 per 32, the block scale rounded up from its maximum / 6, silu(gate) * up
between them; the routes to the experts held, weighed by their renormalized scores,
summed into out.
"""

from typing import NamedTuple
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

WAVES = gl.constexpr(4)


@triton.constexpr_function
def _compat_next_power_of_2(value):
    assert value > 0
    return 1 << (value - 1).bit_length()


@gluon.jit
def _sigmoid(x):
    return 1.0 / (1.0 + gl.exp(-x))


@gluon.jit
def _add(a, b):
    return a + b


@gluon.jit
def _weight_offset_8(n, k, KB: gl.constexpr):
    return n // 16 * KB * 16 + k // 16 * 256 + n % 16 * 16 + k % 16


@gluon.jit
def _quantize_groups_3(x):
    peak = gl.max(gl.abs(x), 1)
    bits = gl.div_rn(peak, 6.0).to(gl.uint32, bitcast=True)
    exponent = (bits >> 23 & 255).to(gl.int32) - 127
    exponent += bits & 8388607 != 0
    exponent = gl.minimum(127, gl.maximum(-127, exponent))
    scale = gl.exp2(exponent.to(gl.float32))
    normalized = x * gl.div_rn(1.0, scale)[:, None]
    normalized = gl.where(
        (normalized == 0) | (normalized != normalized), 0.0, normalized
    )
    even, odd = gl.split(gl.reshape(normalized, (normalized.shape[0], 16, 2)))
    q = gl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_fp4_f32 $0, $1, $2, 1.0",
        constraints="=v,v,v",
        args=[even, odd],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    ).to(gl.uint8)
    return (q, (exponent + 127).to(gl.uint8))


@gluon.jit
def _wave_ballot_2(value):
    return gl.inline_asm_elementwise(
        "v_cmp_ne_u32_e64 $0, 0, $1",
        constraints="=s,v",
        args=[value.to(gl.int32)],
        dtype=gl.uint64,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _argmax_left_6(v1, i1, v2, i2):
    choose_first = (v1 > v2) | (v1 == v2) & (i1 < i2)
    return (gl.where(choose_first, v1, v2), gl.where(choose_first, i1, i2))


@gluon.jit
def _valid(index, SIZE: gl.constexpr, TILE: gl.constexpr):
    if SIZE % TILE == 0:
        return gl.full(index.shape, True, gl.int1, index.type.layout)
    return index < SIZE


@gluon.jit
def _combine_15(
    Y,
    Weights,
    Out,
    Ids,
    Inverse,
    M: gl.constexpr,
    H: gl.constexpr,
    TOPK: gl.constexpr,
    E: gl.constexpr,
    OFFSET: gl.constexpr,
    B: gl.constexpr,
    VEC: gl.constexpr,
    COMPACT: gl.constexpr,
):
    ROWS: gl.constexpr = 4
    layout: gl.constexpr = gl.BlockedLayout([1, VEC], [1, 64], [4, 1], [1, 0])
    row = gl.program_id(0) * ROWS + gl.arange(0, ROWS, gl.SliceLayout(1, layout))
    h = gl.program_id(1) * B + gl.arange(0, B, gl.SliceLayout(0, layout))
    slots = gl.arange(0, TOPK, gl.SliceLayout(0, layout))
    all_weights = gl.load(
        Weights + row[:, None] * TOPK + slots[None, :], _valid(row, M, ROWS)[:, None], 0
    )
    if COMPACT:
        all_routes = gl.load(
            Inverse + row[:, None] * TOPK + slots[None, :],
            _valid(row, M, ROWS)[:, None],
            -1,
        )
    else:
        all_experts = gl.load(
            Ids + row[:, None] * TOPK + slots[None, :], _valid(row, M, ROWS)[:, None], 0
        )
    acc = gl.full((ROWS, B), 0, gl.float32, layout)
    for slot in gl.static_range(TOPK):
        route = row * TOPK + slot
        index = gl.full((ROWS, 1), slot, gl.int32, layout)
        if COMPACT:
            route = gl.sum(gl.gather(all_routes, index, 1), 1)
            owned = _valid(row, M, ROWS) & (route >= 0)
            route = gl.where(owned, route, 0)
        else:
            expert = gl.sum(gl.gather(all_experts, index, 1), 1) - OFFSET
            owned = _valid(row, M, ROWS) & (expert >= 0) & (expert < E)
        value = gl.load(
            Y + route[:, None] * H + h[None, :],
            _valid(h, H, B)[None, :] & owned[:, None],
            0,
        ).to(gl.float32)
        weight = gl.sum(gl.gather(all_weights, index, 1), 1)
        acc = gl.fma(value, weight[:, None], acc)
    gl.store(
        Out + row[:, None] * H + h[None, :],
        acc,
        _valid(row, M, ROWS)[:, None] & _valid(h, H, B)[None, :],
    )


@gluon.jit
def _truncate_bf16(x):
    return x.to(gl.bfloat16, fp_downcast_rounding="rtz")


@gluon.jit
def _popcount64_3(value):
    return gl.inline_asm_elementwise(
        "v_bcnt_u32_b32 $0, $1, 0\nv_bcnt_u32_b32 $0, $2, $0",
        constraints="=&v,v,v",
        args=[value.to(gl.uint32), (value >> 32).to(gl.uint32)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _wave_gather_route_2(mask, pos, end, index):
    lo, hi, start, finish = gl.inline_asm_elementwise(
        "ds_bpermute_b32 $0, $4, $5\nds_bpermute_b32 $1, $4, $6\nds_bpermute_b32 $2, $4, $7\nds_bpermute_b32 $3, $4, $8\ns_waitcnt lgkmcnt(0)",
        constraints="=&v,=&v,=&v,=&v,v,v,v,v,v",
        args=[index * 4, mask.to(gl.uint32), (mask >> 32).to(gl.uint32), pos, end],
        dtype=(gl.uint32, gl.uint32, gl.int32, gl.int32),
        is_pure=True,
        pack=1,
    )
    return (lo.to(gl.uint64) | hi.to(gl.uint64) << 32, start, finish)


@gluon.jit
def _wave_prefix(mask):
    return gl.inline_asm_elementwise(
        "v_mbcnt_lo_u32_b32 $0, $1, 0\nv_mbcnt_hi_u32_b32 $0, $2, $0",
        constraints="=&v,v,v",
        args=[mask.to(gl.uint32), (mask >> 32).to(gl.uint32)],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _finish_routes_2(
    Ids,
    Histogram,
    Masks,
    Sorted,
    Descriptors,
    Inverse,
    R: gl.constexpr,
    CHUNKS: gl.constexpr,
    B: gl.constexpr,
    BC: gl.constexpr,
    OFFSET: gl.constexpr,
    COMPACT: gl.constexpr,
):
    chunk = gl.program_id(0)
    hl: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [4, 1], [1, 0])
    e = gl.arange(0, 64, gl.SliceLayout(1, hl))
    c = gl.arange(0, BC, gl.SliceLayout(0, hl))
    counts = gl.load(
        Histogram + e[:, None] * CHUNKS + c[None, :], _valid(c, CHUNKS, BC)[None, :], 0
    )
    totals = gl.sum(counts, 1)
    padded = gl.cdiv(totals, 64) * 64
    flat = gl.convert_layout(padded, gl.BlockedLayout([1], [64], [4], [0]))
    base = gl.convert_layout(
        gl.associative_scan(flat, 0, _add) - flat, padded.type.layout
    )
    start = base + gl.sum(gl.where(c[None, :] < chunk, counts, 0), 1)
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [4, 1], [1, 0])
    stripe = gl.arange(0, B // 64, gl.SliceLayout(1, layout))
    expert = gl.arange(0, 64, gl.SliceLayout(0, layout))
    mask = gl.load(Masks + chunk * B + stripe[:, None] * 64 + expert[None, :])
    count = _popcount64_3(mask)
    pos = (
        gl.convert_layout(start, gl.SliceLayout(0, layout))[None, :]
        + gl.associative_scan(count, 0, _add)
        - count
    )
    route = chunk * B + stripe[:, None] * 64 + expert[None, :]
    ids = gl.load(Ids + route, _valid(route, R, B), -1) - OFFSET
    owned = _valid(route, R, B) & (ids >= 0) & (ids < 64)
    end = gl.convert_layout(base + totals, gl.SliceLayout(0, layout))[None, :]
    end = end + gl.full((B // 64, 64), 0, gl.int32, layout)
    selected_mask, selected_start, selected_end = _wave_gather_route_2(
        mask, pos, end, gl.where(owned, ids, 0)
    )
    outpos = selected_start.to(gl.uint32) + _wave_prefix(selected_mask)
    gl.store(Sorted + outpos, route, owned)
    live = gl.minimum(64, selected_end.to(gl.uint32) - outpos)
    descriptor = live << 6 | ids.to(gl.uint32)
    gl.store(Descriptors + outpos // 64, descriptor, owned & (outpos % 64 == 0))
    if COMPACT:
        gl.store(
            Inverse + route,
            gl.where(owned, outpos.to(gl.int32), -1),
            _valid(route, R, B),
        )


@gluon.jit
def _route_masks_2(
    Ids,
    Histogram,
    Masks,
    Descriptors,
    R: gl.constexpr,
    TILES: gl.constexpr,
    CHUNKS: gl.constexpr,
    OFFSET: gl.constexpr,
    B: gl.constexpr,
):
    chunk = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [4, 1], [1, 0])
    stripe = gl.arange(0, B // 64, gl.SliceLayout(1, layout))
    expert = gl.arange(0, 64, gl.SliceLayout(0, layout))
    r = chunk * B + stripe[:, None] * 64 + expert[None, :]
    ids = gl.load(Ids + r, _valid(r, R, B), -1) - OFFSET
    mask = _wave_ballot_2(_valid(r, R, B) & (ids >= 0) & (ids < 64))
    for bit in gl.static_range(6):
        bits = _wave_ballot_2(ids & 1 << bit != 0)
        mask &= gl.where(expert[None, :] & 1 << bit != 0, bits, ~bits)
    gl.store(Masks + r, mask)
    count = gl.sum(_popcount64_3(mask), 0)
    gl.store(Histogram + expert * CHUNKS + chunk, count)
    gl.store(Descriptors + r, 0, r < TILES)


@gluon.jit
def _broadcast_chunk_pair(value, index, lane):
    return gl.inline_asm_elementwise(
        "ds_bpermute_b32 $0, $2, $3\nds_bpermute_b32 $1, $2, $4\ns_waitcnt lgkmcnt(0)",
        constraints="=&v,=&v,v,v,v",
        args=[lane * 4, value, index],
        dtype=(gl.float32, gl.int32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _select_wave_rows(
    Logits,
    Bias,
    Ids,
    Weights,
    M: gl.constexpr,
    TOPK: gl.constexpr,
    SPLIT_K: gl.constexpr,
):
    rows: gl.constexpr = 4
    layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [4, 1], [1, 0])
    row = gl.program_id(0) * rows + gl.arange(0, rows, gl.SliceLayout(1, layout))
    lane = gl.arange(0, 64, gl.SliceLayout(0, layout))
    e0 = lane % 16 + lane // 16 * 64
    e1, e2, e3 = (e0 + 16, e0 + 32, e0 + 48)
    l0 = gl.load(
        Logits + row[:, None] * 256 + e0[None, :], _valid(row, M, rows)[:, None], 0
    )
    l1 = gl.load(
        Logits + row[:, None] * 256 + e1[None, :], _valid(row, M, rows)[:, None], 0
    )
    l2 = gl.load(
        Logits + row[:, None] * 256 + e2[None, :], _valid(row, M, rows)[:, None], 0
    )
    l3 = gl.load(
        Logits + row[:, None] * 256 + e3[None, :], _valid(row, M, rows)[:, None], 0
    )
    for split in gl.static_range(1, SPLIT_K):
        l0 += gl.load(
            Logits + (split * M + row[:, None]) * 256 + e0[None, :],
            _valid(row, M, rows)[:, None],
            0,
        )
        l1 += gl.load(
            Logits + (split * M + row[:, None]) * 256 + e1[None, :],
            _valid(row, M, rows)[:, None],
            0,
        )
        l2 += gl.load(
            Logits + (split * M + row[:, None]) * 256 + e2[None, :],
            _valid(row, M, rows)[:, None],
            0,
        )
        l3 += gl.load(
            Logits + (split * M + row[:, None]) * 256 + e3[None, :],
            _valid(row, M, rows)[:, None],
            0,
        )
    p0, p1, p2, p3 = (_sigmoid(l0), _sigmoid(l1), _sigmoid(l2), _sigmoid(l3))
    s0 = p0 + gl.load(Bias + e0)[None, :]
    s1 = p1 + gl.load(Bias + e1)[None, :]
    s2 = p2 + gl.load(Bias + e2)[None, :]
    s3 = p3 + gl.load(Bias + e3)[None, :]
    slot = gl.arange(0, TOPK, gl.SliceLayout(0, layout))
    ids = gl.full((rows, TOPK), 0, gl.int32, layout)
    weight = gl.full((rows, TOPK), 0, gl.float32, layout)
    for i in gl.static_range(TOPK):
        v02, i02 = _argmax_left_6(s2, e2[None, :], s0, e0[None, :])
        v13, i13 = _argmax_left_6(s3, e3[None, :], s1, e1[None, :])
        v, index = _argmax_left_6(v13, i13, v02, i02)
        cv, ci = gl.reduce(
            (gl.reshape(v, (rows, 4, 16)), gl.reshape(index, (rows, 4, 16))),
            2,
            _argmax_left_6,
        )
        chunk = gl.arange(0, 4, gl.SliceLayout(0, cv.type.layout))
        cv, ci = _broadcast_chunk_pair(cv, ci, (chunk * 16 + 15)[None, :])
        cv = gl.convert_layout(cv, layout)
        ci = gl.convert_layout(ci, layout)
        _, winner = gl.reduce((cv, ci), 1, _argmax_left_6)
        winner = gl.convert_layout(winner, gl.SliceLayout(1, layout))
        t0 = gl.where(e0[None, :] == winner[:, None], p0, 0.0)
        t1 = gl.where(e1[None, :] == winner[:, None], p1, 0.0)
        t2 = gl.where(e2[None, :] == winner[:, None], p2, 0.0)
        t3 = gl.where(e3[None, :] == winner[:, None], p3, 0.0)
        prob = gl.sum(t0 + t2 + (t1 + t3), 1)
        ids = gl.where(slot[None, :] == i, winner[:, None], ids)
        weight = gl.where(slot[None, :] == i, prob[:, None], weight)
        s0 = gl.where(e0[None, :] == winner[:, None], -float("inf"), s0)
        s1 = gl.where(e1[None, :] == winner[:, None], -float("inf"), s1)
        s2 = gl.where(e2[None, :] == winner[:, None], -float("inf"), s2)
        s3 = gl.where(e3[None, :] == winner[:, None], -float("inf"), s3)
    gl.store(
        Ids + row[:, None] * TOPK + slot[None, :], ids, _valid(row, M, rows)[:, None]
    )
    gl.store(
        Weights + row[:, None] * TOPK + slot[None, :],
        weight / gl.sum(weight, 1)[:, None],
        _valid(row, M, rows)[:, None],
    )


@gluon.jit
def _correct_router_residual(
    X,
    Residual,
    Flags,
    Y,
    M: gl.constexpr,
    H: gl.constexpr,
    E: gl.constexpr,
    SPLIT_K: gl.constexpr,
    BN: gl.constexpr,
    BC: gl.constexpr,
    ROWS: gl.constexpr,
):
    split = gl.program_id(2)
    steps: gl.constexpr = H // 128 // SPLIT_K
    flag_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, 4], [1, 0])
    fn = gl.program_id(1) * (BN // 16) + gl.arange(
        0, BN // 16, gl.SliceLayout(1, flag_layout)
    )
    fk = gl.arange(0, BC, gl.SliceLayout(0, flag_layout))
    flags = gl.load(
        Flags + fn[:, None] * (H // 128) + split * steps + fk[None, :],
        fk[None, :] < steps,
        0,
    )
    if gl.max(gl.max(flags, 1), 0) != 0:
        gl.barrier()
        layout: gl.constexpr = gl.BlockedLayout([1, 2], [4, 16], [4, 1], [1, 0])
        flag_1d: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
        kk = gl.arange(0, 128, gl.SliceLayout(0, layout))
        nn = gl.arange(0, 16, gl.SliceLayout(1, layout))
        fk1 = gl.arange(0, BC, flag_1d)
        for block in range(BN // 16):
            nbase = gl.program_id(1) * BN + block * 16
            block_flags = gl.load(
                Flags + nbase // 16 * (H // 128) + split * steps + fk1, fk1 < steps, 0
            )
            if gl.max(block_flags, 0) != 0:
                col = nbase + nn
                for local_row in range(ROWS):
                    row = gl.program_id(0) * ROWS + local_row
                    if row < M:
                        correction = gl.zeros((16, 128), gl.float32, layout)
                        for step in range(steps):
                            active = gl.load(
                                Flags + nbase // 16 * (H // 128) + split * steps + step
                            )
                            if active:
                                inner = (split * steps + step) * 128 + kk
                                x = (
                                    gl.load(X + row * H + inner)
                                    .to(gl.float32)
                                    .to(gl.float32)
                                )
                                residual = gl.load(
                                    Residual + col[:, None] * H + inner[None, :]
                                )
                                correction = gl.fma(x[None, :], residual, correction)
                        value = gl.sum(correction, 1)
                        offsets = (split * M + row) * E + col
                        original = gl.load(Y + offsets)
                        gl.store(
                            Y + offsets,
                            (original.to(gl.float32) + value).to(gl.float32),
                        )


@gluon.jit
def _unpack_router_term(packed, BK: gl.constexpr, BN: gl.constexpr):
    panels = gl.reshape(packed, (BK // 32, BN // 16, 4, 16, 8))
    return gl.reshape(gl.permute(panels, (0, 2, 4, 1, 3)), (BK, BN))


@gluon.jit
def _bf16_router_projection_2(
    X,
    B0,
    B1,
    B2,
    Residual,
    Flags,
    Y,
    M: gl.constexpr,
    H: gl.constexpr,
    E: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    SPLIT_K: gl.constexpr,
    BM: gl.constexpr,
):
    gl.static_assert(H % (BK * SPLIT_K) == 0 and E % BN == 0)
    gl.static_assert(BM % 16 == 0 and BN % 16 == 0 and (BK % 32 == 0))
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, 4]
    )
    al: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])
    ad: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    bd: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    row = gl.program_id(0) * BM + gl.arange(0, BM, gl.SliceLayout(1, al))
    ka = gl.arange(0, BK, gl.SliceLayout(0, al))
    split = gl.program_id(2)
    steps: gl.constexpr = H // BK // SPLIT_K
    raw_layout: gl.constexpr = gl.BlockedLayout([8], [64], [4], [0])
    raw_index = gl.arange(0, BN * BK, raw_layout)
    n_chunk = gl.program_id(1) * (BN // 16) + raw_index // 512 % (BN // 16)
    shared_layout: gl.constexpr = gl.amd.cdna4.compute_efficient_padded_shared_layout(
        ad, [BM, BK], gl.bfloat16
    )
    shared_a = gl.allocate_shared_memory(gl.bfloat16, [BM, BK], shared_layout)
    acc0 = gl.zeros((BM, BN), gl.float32, mma)
    acc1 = gl.zeros((BM, BN), gl.float32, mma)
    acc2 = gl.zeros((BM, BN), gl.float32, mma)
    for step in range(steps):
        a = gl.amd.cdna4.buffer_load(
            X,
            row[:, None] * H + (split * steps + step) * BK + ka[None, :],
            _valid(row, M, BM)[:, None],
            0,
        )
        k_chunk = (split * steps + step) * (BK // 32) + raw_index // (BN * 32)
        offset = n_chunk * (H * 16) + k_chunk * 512 + raw_index % 512
        p0 = gl.amd.cdna4.buffer_load(B0, offset)
        p1 = gl.amd.cdna4.buffer_load(B1, offset)
        p2 = gl.amd.cdna4.buffer_load(B2, offset)
        b0 = _unpack_router_term(p0, BK, BN)
        b1 = _unpack_router_term(p1, BK, BN)
        b2 = _unpack_router_term(p2, BK, BN)
        shared_a.store(a)
        a_dot = shared_a.load(ad)
        acc0 = gl.amd.cdna3.mfma(a_dot, gl.convert_layout(b0, bd), acc0)
        acc1 = gl.amd.cdna3.mfma(a_dot, gl.convert_layout(b1, bd), acc1)
        acc2 = gl.amd.cdna3.mfma(a_dot, gl.convert_layout(b2, bd), acc2)
    ol: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [4, 1], [1, 0])
    r = gl.program_id(0) * BM + gl.arange(0, BM, gl.SliceLayout(1, ol))
    c = gl.program_id(1) * BN + gl.arange(0, BN, gl.SliceLayout(0, ol))
    result = acc0 + (acc1 + acc2)
    gl.store(
        Y + (split * M + r[:, None]) * E + c[None, :],
        gl.convert_layout(result, ol),
        _valid(r, M, BM)[:, None],
    )
    _correct_router_residual(
        X,
        Residual,
        Flags,
        Y,
        M,
        H,
        E,
        SPLIT_K,
        BN,
        _compat_next_power_of_2(H // 128 // SPLIT_K),
        BM,
    )


@gluon.jit
def _store_swiglu_quantized(
    acc, Y, YS, tile, nt, live, F: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr
):
    if BN == 256:
        layout: gl.constexpr = gl.BlockedLayout([1, 32], [64, 1], [WAVES, 1], [0, 1])
    else:
        layout: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [WAVES, 1], [1, 0])
    rounded = acc.to(gl.bfloat16).to(gl.float32)
    pairs = gl.permute(gl.reshape(rounded, (BM, 2, BN // 2)), (0, 2, 1))
    gate, up = gl.split(pairs)
    value = (gate * _sigmoid(gate) * up).to(gl.bfloat16)
    groups: gl.constexpr = BM * BN // 64
    grouped = gl.convert_layout(gl.reshape(value, (groups, 32)), layout).to(gl.float32)
    q, scale = _quantize_groups_3(grouped)
    g = gl.arange(0, groups, gl.SliceLayout(1, q.type.layout))
    qr = tile * BM + g // (BN // 64)
    qg = nt * (BN // 64) + g % (BN // 64)
    pc = gl.arange(0, 16, gl.SliceLayout(0, q.type.layout))
    valid_route = qr % BM < live
    gl.store(
        Y + qr[:, None] * (F // 2) + qg[:, None] * 16 + pc[None, :],
        q,
        valid_route[:, None],
    )
    sr_out = gl.convert_layout(qr, scale.type.layout)
    sg_out = gl.convert_layout(qg, scale.type.layout)
    valid_scale = gl.convert_layout(valid_route, scale.type.layout)
    gl.store(YS + sr_out * (F // 32) + sg_out, scale, valid_scale)


@gluon.jit
def _expert_tile_5(
    X,
    XS,
    W,
    WS,
    Sorted,
    Y,
    YS,
    tile,
    nt,
    live,
    expert,
    N: gl.constexpr,
    K: gl.constexpr,
    WN: gl.constexpr,
    WK: gl.constexpr,
    F: gl.constexpr,
    TOPK: gl.constexpr,
    FIRST: gl.constexpr,
    BN: gl.constexpr,
    AVEC: gl.constexpr,
    ALANES: gl.constexpr,
    N_TILES: gl.constexpr,
    COMPACT: gl.constexpr,
    BK: gl.constexpr,
    FULL: gl.constexpr,
):
    BM: gl.constexpr = 64
    gl.static_assert(K % BK == 0 and N % BN == 0 and (BK % 256 == 0))
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[WAVES // 4, 4],
        tiles_per_warp=[1, N_TILES],
    )
    al: gl.constexpr = gl.BlockedLayout(
        [1, AVEC], [64 // ALANES, ALANES], [WAVES, 1], [1, 0]
    )
    ad: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    bd: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    asl: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(ad, (BM, BK // 32))
    bsl: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(bd, (BN, BK // 32))
    sal: gl.constexpr = gl.BlockedLayout([1, 4], [16, 4], [WAVES, 1], [0, 1])
    rr = tile * BM + gl.arange(0, BM, gl.SliceLayout(1, al))
    if FIRST:
        route = (
            gl.load(Sorted + rr) if FULL else gl.load(Sorted + rr, rr % BM < live, 0)
        ).to(gl.uint32)
        source = route // TOPK
    else:
        source = rr
    nn = nt * BN + gl.arange(0, BN, gl.SliceLayout(0, bd))
    if FIRST:
        wn = nn // BN * (BN // 2) + nn % (BN // 2)
        wn += gl.where(nn % BN < BN // 2, 0, WN // 2)
    else:
        wn = nn
    weight_base = W + expert * WN * (WK // 2)
    scale_base = WS + expert * WN * gl.cdiv(WK // 32, 8) * 8
    ka = gl.arange(0, BK // 2, gl.SliceLayout(0, al))
    kb = gl.arange(0, BK // 2, gl.SliceLayout(1, bd))
    sr = tile * BM + gl.arange(0, BM, gl.SliceLayout(1, sal))
    if FIRST:
        sroute = (
            gl.load(Sorted + sr) if FULL else gl.load(Sorted + sr, sr % BM < live, 0)
        ).to(gl.uint32)
        ssource = sroute // TOPK
    else:
        ssource = sr
    sga = gl.arange(0, BK // 32, gl.SliceLayout(0, sal))
    pl: gl.constexpr = gl.BlockedLayout([4], [64], [WAVES], [0])
    physical = gl.arange(0, BN * (BK // 32), pl)
    n_tile = nt * (BN // 32) + physical // 256 % (BN // 32)
    scale_k_tile = physical // (BN * 8)
    if FIRST:
        wn_tile = n_tile // (BN // 32) * (BN // 64) + n_tile % (BN // 64)
        wn_tile += gl.where(n_tile % (BN // 32) < BN // 64, 0, WN // 64)
    else:
        wn_tile = n_tile
    shared_layout: gl.constexpr = gl.amd.cdna4.compute_efficient_padded_shared_layout(
        ad, [BM, BK // 2], gl.uint8
    )
    shared_a = gl.allocate_shared_memory(gl.uint8, [BM, BK // 2], shared_layout)
    acc = gl.zeros((BM, BN), gl.float32, mma)
    for step in range(gl.cdiv(K, BK)):
        a = gl.amd.cdna4.buffer_load(
            X,
            source[:, None] * (K // 2) + step * (BK // 2) + ka[None, :],
            None if FULL else rr[:, None] % BM < live,
            None if FULL else 0,
        )
        b = gl.amd.cdna4.buffer_load(
            weight_base,
            _weight_offset_8(wn[None, :], step * (BK // 2) + kb[:, None], WK // 2),
            None,
            None,
            cache=".cg" if not FIRST and BN == 128 else None,
        )
        sa = gl.amd.cdna4.buffer_load(
            XS,
            ssource[:, None] * (K // 32) + step * (BK // 32) + sga[None, :],
            None if FULL else sr[:, None] % BM < live,
            None if FULL else 127,
        )
        scale_offset = (
            wn_tile * gl.cdiv(WK // 32, 8) + step * (BK // 256) + scale_k_tile
        ) * 256 + physical % 256
        raw = gl.amd.cdna4.buffer_load(scale_base, scale_offset)
        physical_tile = gl.reshape(raw, (BK // 256, BN // 32, 4, 16, 2, 2))
        logical_tile = gl.reshape(
            gl.permute(physical_tile, (1, 5, 3, 0, 4, 2)), (BN, BK // 32)
        )
        sb = gl.convert_layout(logical_tile, bsl)
        shared_a.store(a)
        a_dot = shared_a.load(ad)
        acc = gl.amd.cdna4.mfma_scaled(
            a_dot, gl.convert_layout(sa, asl), "e2m1", b, sb, "e2m1", acc
        )
    if FIRST:
        _store_swiglu_quantized(acc, Y, YS, tile, nt, live, F, BM, BN)
    else:
        ol: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [WAVES, 1], [1, 0])
        outrow = tile * BM + gl.arange(0, BM, gl.SliceLayout(1, ol))
        if not COMPACT:
            outroute = gl.load(Sorted + outrow, outrow % BM < live, 0)
        outcol = nt * BN + gl.arange(0, BN, gl.SliceLayout(0, ol))
        output = gl.convert_layout(acc.to(gl.bfloat16), ol)
        destination = outrow if COMPACT else outroute
        gl.amd.cdna4.buffer_store(
            output,
            Y,
            destination[:, None] * N + outcol[None, :],
            outrow[:, None] % BM < live,
        )


@gluon.jit
def _grouped_tile(TILES_N: gl.constexpr, ROW_GROUP: gl.constexpr):
    pid = gl.program_id(0)
    row = pid // (TILES_N * ROW_GROUP) * ROW_GROUP + pid % ROW_GROUP
    col = pid % (TILES_N * ROW_GROUP) // ROW_GROUP
    return (row, col)


@gluon.jit
def _expert_gemm_3(
    X,
    XS,
    W,
    WS,
    Sorted,
    Descriptors,
    Y,
    YS,
    N: gl.constexpr,
    K: gl.constexpr,
    WN: gl.constexpr,
    WK: gl.constexpr,
    F: gl.constexpr,
    TOPK: gl.constexpr,
    FIRST: gl.constexpr,
    BN: gl.constexpr,
    ROW_GROUP: gl.constexpr,
    AVEC: gl.constexpr,
    ALANES: gl.constexpr,
    N_TILES: gl.constexpr,
    COMPACT: gl.constexpr = False,
    BK: gl.constexpr = 256,
):
    tile, nt = _grouped_tile(gl.cdiv(N, BN), ROW_GROUP)
    descriptor = gl.load(Descriptors + tile).to(gl.uint32)
    if descriptor == 0:
        return
    live = descriptor >> 6
    expert = descriptor & 63
    if FIRST and BN == 256:
        if live == 64:
            _expert_tile_5(
                X,
                XS,
                W,
                WS,
                Sorted,
                Y,
                YS,
                tile,
                nt,
                64,
                expert,
                N,
                K,
                WN,
                WK,
                F,
                TOPK,
                FIRST,
                BN,
                AVEC,
                ALANES,
                N_TILES,
                COMPACT,
                BK,
                True,
            )
        else:
            _expert_tile_5(
                X,
                XS,
                W,
                WS,
                Sorted,
                Y,
                YS,
                tile,
                nt,
                live,
                expert,
                N,
                K,
                WN,
                WK,
                F,
                TOPK,
                FIRST,
                BN,
                AVEC,
                ALANES,
                N_TILES,
                COMPACT,
                BK,
                False,
            )
    else:
        _expert_tile_5(
            X,
            XS,
            W,
            WS,
            Sorted,
            Y,
            YS,
            tile,
            nt,
            live,
            expert,
            N,
            K,
            WN,
            WK,
            F,
            TOPK,
            FIRST,
            BN,
            AVEC,
            ALANES,
            N_TILES,
            COMPACT,
            BK,
            False,
        )


class _ExpertSchedule_2(NamedTuple):
    block_n: int
    row_group: int
    block_k: int
    vector: int
    k_lanes: int
    n_tiles: int


def _expert_schedules(m: int, h: int, f: int):
    if m <= 1024:
        block_n, row_group = (128, 1)
        first_vector, first_lanes, down_n_tiles = (16, 8, 2)
    elif m <= 2048:
        block_n, row_group = (128, 1)
        first_vector, first_lanes, down_n_tiles = (16, 8, 1)
    else:
        block_n, row_group = (256, 2)
        first_vector, first_lanes, down_n_tiles = (32, 4, 2)
    first = _ExpertSchedule_2(
        block_n,
        row_group,
        512 if m <= 2048 and h % 512 == 0 else 256,
        first_vector,
        first_lanes,
        1 if block_n == 128 else 2,
    )
    down = _ExpertSchedule_2(
        block_n,
        row_group,
        512 if m <= 2048 and f % 512 == 0 else 256,
        32 if m > 6144 else 16,
        16 if m <= 2048 else 4,
        down_n_tiles,
    )
    return (first, down)


@gluon.jit
def _decompose_router_2(
    W, B0, B1, B2, Residual, Flags, H: gl.constexpr, E: gl.constexpr, nt, kt
):
    gl.static_assert(H % 128 == 0 and E % 16 == 0)
    load_layout: gl.constexpr = gl.BlockedLayout([1, 4], [8, 8], [1, 4], [1, 0])
    pack_layout: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [1, 4], [0, 1])
    n = nt * 16 + gl.arange(0, 16, gl.SliceLayout(1, load_layout))
    k = kt * 128 + gl.arange(0, 128, gl.SliceLayout(0, load_layout))
    w = gl.load(W + n[:, None] * H + k[None, :])
    finite = gl.abs(w) < float("inf")
    b0 = _truncate_bf16(w)
    b0 = gl.where(finite, b0, w.to(gl.bfloat16))
    r1 = gl.where(finite, w.to(gl.float32) - b0.to(gl.float32), 0.0)
    b1 = _truncate_bf16(r1.to(gl.float32))
    r2 = r1 - b1.to(gl.float32)
    b2 = _truncate_bf16(r2.to(gl.float32))
    residual = r2 - b2.to(gl.float32)
    flag = gl.max(gl.max((residual != 0).to(gl.int32), 1), 0)
    gl.store(Residual + n[:, None] * H + k[None, :], residual, flag != 0)
    gl.store(Flags + nt * (H // 128) + kt, flag)
    pn = nt * 16 + gl.arange(0, 16, gl.SliceLayout(1, pack_layout))
    pk = kt * 128 + gl.arange(0, 128, gl.SliceLayout(0, pack_layout))
    offset = pn[:, None] // 16 * (H * 16) + pk[None, :] // 32 * 512
    offset += pk[None, :] // 8 % 4 * 128 + pn[:, None] % 16 * 8 + pk[None, :] % 8
    gl.store(B0 + offset, gl.convert_layout(b0, pack_layout))
    gl.store(B1 + offset, gl.convert_layout(b1, pack_layout))
    gl.store(B2 + offset, gl.convert_layout(b2, pack_layout))


@gluon.jit
def _quantize_hidden_5(
    X, Q, S, GROUPS: gl.constexpr, BG: gl.constexpr, PROGRAM_BASE: gl.constexpr
):
    layout: gl.constexpr = gl.BlockedLayout([1, 32], [64, 1], [4, 1], [0, 1])
    group = (gl.program_id(0) - PROGRAM_BASE) * BG + gl.arange(
        0, BG, gl.SliceLayout(1, layout)
    )
    col = gl.arange(0, 32, gl.SliceLayout(0, layout))
    x = gl.load(
        X + group[:, None] * 32 + col[None, :], _valid(group, GROUPS, BG)[:, None], 0
    ).to(gl.float32)
    q, s = _quantize_groups_3(x)
    packed_col = gl.arange(0, 16, gl.SliceLayout(0, q.type.layout))
    qgroup = gl.convert_layout(group, gl.SliceLayout(1, q.type.layout))
    gl.store(
        Q + qgroup[:, None] * 16 + packed_col[None, :],
        q,
        _valid(qgroup, GROUPS, BG)[:, None],
    )
    gl.store(S + group, s, _valid(group, GROUPS, BG))


@gluon.jit
def _prepare_router_hidden(
    X,
    W,
    B0,
    B1,
    B2,
    Residual,
    Flags,
    Q,
    S,
    M: gl.constexpr,
    H: gl.constexpr,
    E: gl.constexpr,
    BG: gl.constexpr,
):
    router_ctas: gl.constexpr = E // 16 * (H // 128)
    pid = gl.program_id(0)
    if pid < router_ctas:
        _decompose_router_2(
            W, B0, B1, B2, Residual, Flags, H, E, pid // (H // 128), pid % (H // 128)
        )
    else:
        _quantize_hidden_5(X, Q, S, M * (H // 32), BG, router_ctas)


def _router_schedule_3(m: int, h: int):
    if m <= 2048:
        bm, bn, bk, split = (64, 64, 128, 4)
    elif m <= 4096:
        bm, bn, bk, split = (128, 64, 128, 4)
    else:
        bm, bn, bk, split = (128, 64, 128, 2)
    return (bm, bn, bk, split if h % (bk * split) == 0 else 1)


def sigmoid_router_quantized_moe(
    hidden: torch.Tensor,
    router: torch.Tensor,
    correction_bias: torch.Tensor,
    w13: torch.Tensor,
    w13_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    *,
    out: torch.Tensor,
    precision: str = "fp8",
    topk: int = 8,
    mx_scale_mode: str = "ceil",
    intermediate_dim: int | None = None,
    expert_offset: int = 0,
) -> None:
    assert precision == "mxfp4" and mx_scale_mode == "ceil"
    m, h = hidden.shape
    e, f2, _ = w13.shape
    assert e == 64
    global_e = router.shape[0]
    assert global_e == 256
    f = f2 // 2 if intermediate_dim is None else intermediate_dim
    assert h % 256 == 0 and f % 256 == 0 and (0 < f <= f2 // 2)
    assert 0 < topk <= global_e and topk & topk - 1 == 0
    assert 0 <= expert_offset <= global_e - e
    device = hidden.device
    first, down_config = _expert_schedules(m, h, f)
    router_bm, router_bn, router_bk, router_split = _router_schedule_3(m, h)
    bm = 64
    routes = m * topk
    capacity = triton.cdiv(min(routes * bm, routes + e * (bm - 1)), bm) * bm
    grouped_tiles = triton.cdiv(capacity // bm, first.row_group) * first.row_group
    compact_down = m >= 2048
    down_rows = capacity if compact_down else routes
    chunk_size = 256 if m <= 6144 else 512
    chunks = triton.cdiv(routes, chunk_size)
    histogram_bytes = e * chunks * 2
    routing_bytes = histogram_bytes + chunks * chunk_size * 8
    logits_bytes = router_split * m * global_e * 4
    terms_bytes = 3 * global_e * h * 2
    residual_bytes = global_e * h * 4
    flags_bytes = global_e // 16 * (h // 128) * 4
    router_bytes = logits_bytes + terms_bytes + residual_bytes + flags_bytes
    hidden_quant_bytes = m * (h // 2 + h // 32)
    workspace_bytes = max(
        down_rows * h * 2, router_bytes + hidden_quant_bytes, routing_bytes
    )
    activation_bytes = capacity * (f // 2 + f // 32)
    activation_storage_bytes = activation_bytes
    metadata_base = workspace_bytes + activation_storage_bytes
    short_routes = m >= 6144 and routes <= 65536
    sorted_bytes = capacity * (2 if short_routes else 4)
    weights_base = metadata_base + routes * 4
    sorted_base = weights_base + routes * 4
    descriptors_base = sorted_base + sorted_bytes
    arena_bytes = descriptors_base + grouped_tiles * 4
    workspace = torch.empty((arena_bytes,), dtype=torch.uint8, device=device)
    logits = (
        workspace[:logits_bytes].view(torch.float32).view(router_split, m, global_e)
    )
    terms_end = logits_bytes + terms_bytes
    router_terms = (
        workspace[logits_bytes:terms_end].view(torch.bfloat16).view(3, global_e * h)
    )
    residual_end = terms_end + residual_bytes
    residual = workspace[terms_end:residual_end].view(torch.float32).view(global_e, h)
    residual_flags = (
        workspace[residual_end:router_bytes]
        .view(torch.int32)
        .view(global_e // 16, h // 128)
    )
    down = workspace[: down_rows * h * 2].view(torch.bfloat16).view(down_rows, h)
    ids = workspace[metadata_base:weights_base].view(torch.int32).view(m, topk)
    weights = workspace[weights_base:sorted_base].view(torch.float32).view(m, topk)
    b0, b1, b2 = (router_terms[0], router_terms[1], router_terms[2])
    groups = m * (h // 32)
    quant_groups = 256
    quant_end = router_bytes + m * (h // 2)
    xq = workspace[router_bytes:quant_end].view(m, h // 2)
    xs = workspace[quant_end : router_bytes + hidden_quant_bytes].view(m, h // 32)
    prepare_ctas = global_e // 16 * (h // 128) + triton.cdiv(groups, quant_groups)
    _prepare_router_hidden[prepare_ctas,](
        hidden,
        router,
        b0,
        b1,
        b2,
        residual,
        residual_flags,
        xq,
        xs,
        m,
        h,
        global_e,
        quant_groups,
    )
    router_grid = (triton.cdiv(m, router_bm), global_e // router_bn, router_split)
    _bf16_router_projection_2[router_grid](
        hidden,
        b0,
        b1,
        b2,
        residual,
        residual_flags,
        logits,
        m,
        h,
        global_e,
        router_bn,
        router_bk,
        router_split,
        router_bm,
    )
    _select_wave_rows[triton.cdiv(m, 4),](
        logits, correction_bias, ids, weights, m, topk, router_split
    )
    sorted_dtype = torch.uint16 if short_routes else torch.int32
    sorted_routes = workspace[sorted_base:descriptors_base].view(sorted_dtype)
    descriptors = workspace[descriptors_base:].view(torch.int32)
    inverse = ids
    histogram = workspace[:histogram_bytes].view(torch.uint16).view(e, chunks)
    masks = (
        workspace[histogram_bytes:routing_bytes]
        .view(torch.uint64)
        .view(chunks, chunk_size)
    )
    _route_masks_2[chunks,](
        ids,
        histogram,
        masks,
        descriptors,
        routes,
        grouped_tiles,
        chunks,
        expert_offset,
        chunk_size,
    )
    _finish_routes_2[chunks,](
        ids,
        histogram,
        masks,
        sorted_routes,
        descriptors,
        inverse,
        routes,
        chunks,
        chunk_size,
        triton.next_power_of_2(chunks),
        expert_offset,
        compact_down,
    )
    activation_end = workspace_bytes + capacity * (f // 2)
    aq = workspace[workspace_bytes:activation_end].view(capacity, f // 2)
    activation_data_end = workspace_bytes + activation_bytes
    ascales = workspace[activation_end:activation_data_end].view(capacity, f // 32)
    _expert_gemm_3[grouped_tiles * triton.cdiv(2 * f, first.block_n),](
        xq,
        xs,
        w13,
        w13_scales,
        sorted_routes,
        descriptors,
        aq,
        ascales,
        2 * f,
        h,
        f2,
        w13.shape[2] * 2,
        f,
        topk,
        True,
        first.block_n,
        first.row_group,
        first.vector,
        first.k_lanes,
        first.n_tiles,
        False,
        first.block_k,
        num_warps=WAVES,
    )
    _expert_gemm_3[grouped_tiles * triton.cdiv(h, down_config.block_n),](
        aq,
        ascales,
        w2,
        w2_scales,
        sorted_routes,
        descriptors,
        down,
        ascales,
        h,
        f,
        h,
        w2.shape[2] * 2,
        0,
        1,
        False,
        down_config.block_n,
        down_config.row_group,
        down_config.vector,
        down_config.k_lanes,
        down_config.n_tiles,
        compact_down,
        down_config.block_k,
        num_warps=WAVES,
    )
    combine_width = 512
    combine_vector = 8
    _combine_15[triton.cdiv(m, 4), triton.cdiv(h, combine_width)](
        down,
        weights,
        out,
        ids,
        inverse,
        m,
        h,
        topk,
        e,
        expert_offset,
        combine_width,
        combine_vector,
        compact_down,
    )


def run(
    *,
    hidden_states,
    router_weight,
    correction_bias,
    w1,
    w1_scale,
    w2,
    w2_scale,
    topk,
    expert_offset,
    out_dtype,
    out,
):
    sigmoid_router_quantized_moe(
        hidden_states,
        router_weight,
        correction_bias,
        w1.view(torch.uint8),
        w1_scale.view(torch.uint8),
        w2.view(torch.uint8),
        w2_scale.view(torch.uint8),
        precision="mxfp4",
        topk=topk,
        mx_scale_mode="ceil",
        intermediate_dim=w1.shape[1] // 2,
        expert_offset=expert_offset,
        out=out,
    )
