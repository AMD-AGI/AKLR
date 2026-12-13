# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/models/deepseek_v41/mono/kernels/attn_pre.py (slice, gate, norm) and
# atom/models/deepseek_v41/mono/kernels/attn_post.py (the attention's TP reduce).
"""The mHC seam stages (slice, gate, norm, reduce, push), handing off through the tagged mailbox."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.math import fma
from flydsl.expr.typing import T

from aklr.plugins.sglang.monokernels.common.ops import (
    batched_rounds,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    first_rounds,
    hw_exp2,
    hw_rcp,
    hw_rsq,
    rsrc,
    sum_partials,
)
from aklr.plugins.sglang.monokernels.common.stamps import stamp, stamp_w01  # TMP-TL
from aklr.plugins.sglang.monokernels.common.plan import (
    THREADS,
    WAVES,
    pair_layout,
)
from aklr.plugins.sglang.monokernels.common.sync import (
    MASK_OOB,
    load_sent,
    preg,
    put_sent,
    rearm_sent,
    sent_word,
    sum_sent,
)
from aklr.plugins.sglang.monokernels.deepseek_v41.gfx950.stages.gemv import (
    ld_bf,
    ld_f32,
    plus,
    token_tiles,
)

HC = 4
HIDDEN = 5120
K_MIX = HC * HIDDEN
MIX = HC * (HC + 2)  # 24 projections: pre 4 | post 4 | comb 16
EPS = 1e-20
HC_EPS = 1e-6
SINKHORN = 20
POST_MULT = 2.0
LOG2E = 1.0 / math.log(2.0)

COLS = 32  # hidden columns a slice task
SLICES = HIDDEN // COLS
KT = HC * COLS  # projection columns a slice task
PART = MIX + 1  # a slice's partials a token: the mixes, then the sum of squares
GATE_BLOCK = 8  # slices a gate thread sums


def scratch_layout(tokens: int) -> dict[str, tuple[int, int]]:
    """Mailbox region -> (byte offset, bytes) of a seam; 8 B a pair."""
    pairs = {
        "lin": tokens * HIDDEN // 2,  # bf16 pairs
        "pmix": SLICES * tokens * PART,
        "lssq": tokens * SLICES,  # LIN's sums of squares, a slice task's columns (``lin_rstd``)
    }
    return pair_layout(pairs.items())


def attn_peer_bytes(tokens: int, tp: int) -> int:
    """ATTN: ``[source rank][token][hidden / 2]`` bf16 pairs."""
    return tp * tokens * HIDDEN // 2 * 8


def attn_region_pair(src, t, s, col):
    return (src * s + t) * (HIDDEN // 2) + col // 2


def sigmoid(z):
    """Triton's ``tl.sigmoid``: 1 / (1 + exp2(-z log2(e)))."""
    return fx.Float32(1.0) / (fx.Float32(1.0) + hw_exp2(z * fx.Float32(-LOG2E)))


def pend_value(c, t, col, cc):
    """Return the owed post's sublayer output at (token t, column col)."""
    if const_expr(c.get("pend_lds") is None):
        return ld_bf(c["args"]["pend"], t * HIDDEN + col)
    return fx.ptr_load(c["pend_lds"] + (t * COLS + cc))


# ---------------------------------------------------------------- slice
def sx8_weights(c, task):
    """``MonoBuild.sx8``: this thread's pair of norm weights at slice ``task``'s columns
    (a bf16 pair a word, ``slice_input``'s), None without sx8."""
    if const_expr(c.get("sx8_put") is None):
        return None
    col = task * COLS + 2 * (c["tid"] % (COLS // 2))
    return fx.Int32(
        bo.buffer_load(rsrc(c["args"]["norm_w"]), col // 2, vec_width=1, dtype=T.i32)
    )


@flyc.jit
def slice_input(c, task, idx, nw=None):
    """Write thread ``idx``'s pair of the layer input to LIN and the token's LSSQ partial
    over the task's columns (``lin_rstd``); with ``aux_on``, also store the pair's mean
    over the R_new streams, as DSpark captures a target layer. ``nw``
    (``sx8_weights``): instead hand the pair times the norm weights, no rstd, to
    ``sx8_put`` (wqkv_a's MXFP8 input; q_norm and kv_norm cancel the rstd)."""
    s, rl = c["S"], c["rl"]
    a = c["args"]
    # read before the dynamic branch: a method call on c inside one carries c
    aux_on = c.get("aux_on")
    # the fused layer's pre mix: this launch's gate put it, the FFN seam polled it to LDS
    pre_lds = (c.get("spre") or {}).get("pre")
    # aklr: the fused index layer's sx8 slices put LIN / LSSQ too (its head weights' norm)
    sx8_lin = c.get("sx8_lin", False)
    c0 = task * COLS
    if idx < s * COLS // 2:
        t = idx // (COLS // 2)
        cc = 2 * (idx % (COLS // 2))
        outs, means = [], []
        for d in range_constexpr(2):
            acc = fx.Float32(0.0)
            total = fx.Float32(0.0)
            for h in range_constexpr(HC):
                rb = fx.ptr_load(rl + (t * KT + h * COLS + cc + d))
                if const_expr(pre_lds is None):
                    pw = ld_f32(a["pre_in"], t * HC + h)
                else:
                    pw = fx.ptr_load(pre_lds + (t * HC + h))
                acc = acc + pw * rb
                # torch's mean over the streams: summed in order, then times 1/HC
                total = rb if h == 0 else total + rb
            outs.append(acc)
            means.append(total * fx.Float32(1.0 / HC))
        if const_expr(nw is None or sx8_lin):
            c["put_bf"](c["lin"], t * HIDDEN + c0 + cc, outs)
            # the squares of the bf16 values put, summed over the token's 16 lanes
            ys = [bf16_round(v) for v in outs]
            sq = butterfly(ys[0] * ys[0] + ys[1] * ys[1], (1, 2, 4, 8))
            if idx % (COLS // 2) == 0:
                c["put"](c["lssq"], t * SLICES + task, sq)
        if const_expr(nw is not None):
            # stage_norm's bf16(x w) of the bf16 input, without its rstd
            ws = [bf_lo(nw), bf_hi(nw)]
            ys = [bf16_round(bf16_round(outs[k]) * ws[k]) for k in range(2)]
            c["sx8_put"](t, task, idx % (COLS // 2), ys)
        if const_expr(aux_on is not None):
            if aux_on:
                for k in range_constexpr(2):
                    bo.buffer_store(
                        means[k].to(fx.BFloat16),
                        rsrc(a["aux_out"]),
                        t * a["aux_stride"] + c0 + cc + k,
                    )


def slice_at(c0, e):
    """Element e of a slice task at column c0: (token, stream, hidden column)."""
    return e // KT, (e % KT) // COLS, c0 + e % COLS


def slice_loads(c, c0, e):
    """Element e's loads of ``stage_slice`` (e clamped into the step's)."""
    a = c["args"]
    t, o, col = slice_at(c0, e)
    if const_expr(not c.get("fold", True)):
        return (ld_bf(a["res_in"], (t * HC + o) * HIDDEN + col),)
    if const_expr(c.get("spre") is not None):
        # ``slice_early``'s copies in LDS
        p, cl = c["spre"], e % COLS
        r = [fx.ptr_load(p["res"] + ((t * HC + h) * COLS + cl)) for h in range(HC)]
        cm = [fx.ptr_load(p["comb"] + ((t * HC + h) * HC + o)) for h in range(HC)]
        return r, cm, fx.ptr_load(p["post"] + (t * HC + o))
    if const_expr(c.get("res_lds") is not None):
        # aklr SHARD 3: the rows gathered from their owners into LDS ([t][h][col] f32)
        p, cl = c["res_lds"], e % COLS
        r = [fx.ptr_load(p + ((t * HC + h) * COLS + cl)) for h in range(HC)]
    else:
        r = [ld_bf(a["res_in"], (t * HC + h) * HIDDEN + col) for h in range(HC)]
    cm = [ld_f32(a["comb_in"], (t * HC + h) * HC + o) for h in range(HC)]
    return r, cm, ld_f32(a["post_in"], t * HC + o)


def slice_row(c, c0, e, got):
    """Element e of ``stage_slice``'s R_new from ``slice_loads``' values."""
    a = c["args"]
    t, o, col = slice_at(c0, e)
    if const_expr(not c.get("fold", True)):
        # no post owed (first layer, after Engram): stream o as is, as SGLang's x-less boundary
        v = got[0]
    else:
        r, cm, post = got
        # aiter's mhc_fused_post_pre_delayed_rmsnorm order: ((post x + c0 r0) + c1 r1) + c2 r2, then fma(c3, r3, ..)
        v = post * pend_value(c, t, col, e % COLS) + (r[0] * cm[0])
        for h in range_constexpr(1, HC - 1):
            v = v + cm[h] * r[h]
        # bf16 R_new feeds the collapse, the sums of squares and the mix projection (no fma, as Triton)
        if const_expr(c.get("sgl", False)):
            v = bf16_round(v + cm[HC - 1] * r[HC - 1])
        else:
            v = bf16_round(fma(cm[HC - 1], r[HC - 1], v))
    bo.buffer_store(v.to(fx.BFloat16), rsrc(a["res_out"]), (t * HC + o) * HIDDEN + col)
    fx.ptr_store(v, c["rl"] + (t * KT + o * COLS + e % COLS))


def slice_fn_loads(c, task):
    """Slice ``task``'s f32 mix weights (they wait on nothing), fn in full fp32 as
    SGLang's boundary kernel (an IEEE fp32 dot) applies it."""
    tid, a, c0 = c["tid"], c["args"], task * COLS
    out = []
    for i in range_constexpr((MIX * KT + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, MIX * KT - 1)
        j = e // KT
        o = (e % KT) // COLS
        out.append(ld_f32(a["hc_fn"], j * K_MIX + o * HIDDEN + c0 + e % COLS))
    return out


def slice_prefetch(c, task):
    """Issue slice ``task``'s first loads, its rows' first batch and its mix weights,
    ahead of a wait they do not depend on (the FFN seam's attention partials)."""
    c0 = task * COLS
    first = first_rounds(c["tid"], c["S"] * KT, lambda e: slice_loads(c, c0, e))
    return first, slice_fn_loads(c, task), sx8_weights(c, task)


EARLY_ROW = COLS // 8  # 16-byte vectors of a slice row (a token's stream, bf16)
FN4 = MIX * KT // 4  # 16-byte vectors of a slice task's mix weights


def early_fits(s):
    """Whether ``slice_early`` covers a width: one row vector per thread."""
    return s * HC * EARLY_ROW <= THREADS


def slice_early(c, task, live):
    """Issue slice ``task``'s inputs (rows, comb, post, mix weights) at a kernel's start
    as deduplicated 16-byte loads, unconverted so nothing waits on them before
    ``slice_early_store``; a CTA with no task (``live`` false) loads nothing."""
    tid, a, s = c["tid"], c["args"], c["S"]
    c0 = task * COLS
    oob = fx.Int32(MASK_OOB // 4)

    def ld(ptr, off, dt, on=live):
        return fx.Vector(
            bo.buffer_load(
                rsrc(ptr, MASK_OOB), on.select(off, oob), vec_width=4, dtype=dt
            )
        )

    r = fx.min(tid, s * HC * EARLY_ROW - 1)
    res = ld(
        a["res_in"], ((r // EARLY_ROW) * HIDDEN + c0) // 2 + (r % EARLY_ROW) * 4, T.i32
    )
    comb = ld(a["comb_in"], fx.min(tid, s * HC * HC // 4 - 1) * 4, T.f32)
    post = ld(a["post_in"], fx.min(tid, s * HC // 4 - 1) * 4, T.f32)
    return res, comb, post, slice_fn_early(c, task, live)


def slice_fn_early(c, task, live):
    """``slice_early``'s mix weights only: 16-byte vectors, unconverted."""
    tid, a = c["tid"], c["args"]
    c0 = task * COLS
    oob = fx.Int32(MASK_OOB // 4)
    fn = []
    for i in range_constexpr(-(-FN4 // THREADS)):
        v = tid + THREADS * i
        e = 4 * fx.min(v, FN4 - 1)
        off = (e // KT) * K_MIX + ((e % KT) // COLS) * HIDDEN + c0 + e % COLS
        on = live & (v < FN4)
        fn.append(
            fx.Vector(
                bo.buffer_load(
                    rsrc(a["hc_fn"], MASK_OOB),
                    on.select(off, oob),
                    vec_width=4,
                    dtype=T.f32,
                )
            )
        )
    return fn


GMIX = MIX  # a token's gate outputs the fused layer hands on: post 4 | comb 16 | pre 4


@flyc.jit
def slice_gmix(c, t_n, live):
    """The fused layer's FFN seam: poll this launch's gate outputs (``stage_gate``'s
    GMIX pairs) of every token into ``c["spre"]``'s post, comb and pre (a CTA with no
    slice, ``live`` false, polls nothing)."""
    tid = c["tid"]
    p = c["spre"]
    ppost, pcomb, ppre = p["post"], p["comb"], p["pre"]
    gmix = c["gmix"]
    if (tid < t_n * GMIX) & live:
        t = tid // GMIX
        j = tid % GMIX
        (w,) = c["poll"]([(gmix, tid, 1)])
        v = w[0].bitcast(fx.Float32)
        if j < HC:
            fx.ptr_store(v, ppost + (t * HC + j))
        if (j >= HC) & (j < HC + HC * HC):
            fx.ptr_store(v, pcomb + (t * HC * HC + j - HC))
        if j >= HC + HC * HC:
            fx.ptr_store(v, ppre + (t * HC + j - HC - HC * HC))


@flyc.jit
def slice_early_store(c, early):
    """Write ``slice_early``'s rows (as f32), comb and post to ``c["spre"]``'s LDS."""
    tid, s = c["tid"], c["S"]
    pres, pcomb, ppost = c["spre"]["res"], c["spre"]["comb"], c["spre"]["post"]
    res, comb, post, _ = early
    if tid < s * HC * EARLY_ROW:
        for k in range_constexpr(4):
            w = res[k]
            fx.ptr_store(
                fx.Vector.from_elements([bf_lo(w), bf_hi(w)], fx.Float32),
                pres + (8 * tid + 2 * k),
            )
    if tid < s * HC * HC // 4:
        fx.ptr_store(comb, pcomb + 4 * tid)
    if tid < s * HC // 4:
        fx.ptr_store(post, ppost + 4 * tid)


@flyc.jit
def stage_slice(c, task, pre=None):
    """Compute R_new, the layer input and the partial projections of columns 32 task ..
    +32 (``pre``: ``slice_prefetch``'s loads)."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rl, fl = c["rl"], c["fl"]
    c0 = task * COLS
    early = c.get("spre") is not None
    if const_expr(early):
        # ``pre``: ``slice_early``'s mix weights, 16-byte vectors
        first, fn, nw = None, pre, sx8_weights(c, task)
    else:
        first, fn, nw = (
            (None, slice_fn_loads(c, task), sx8_weights(c, task)) if pre is None else pre
        )
    batched_rounds(
        tid,
        s * KT,
        lambda e: slice_loads(c, c0, e),
        lambda e, got: slice_row(c, c0, e, got),
        first=first,
    )
    stamp(c, 65)  # TMP-TL
    if const_expr(early):
        for i in range_constexpr(len(fn)):
            v = tid + THREADS * i
            if v < FN4:
                fx.ptr_store(fn[i], fl + 4 * v)
    else:
        for i in range_constexpr(len(fn)):
            e = tid + THREADS * i
            if e < MIX * KT:
                fx.ptr_store(fn[i], fl + e)
    gpu.barrier()
    stamp(c, 66)  # TMP-TL
    # vmcnt counts loads and stores in issue order: drain the loads before the puts, or a
    # later wait on one (a register reuse's) also waits out the puts' (peer) write acks
    rocdl.s_waitcnt(vmcnt=0)
    # layer input: bf16 R_new times pre, products rounded, summed in order (as the Triton collapse)
    for pas in range_constexpr(0, s * COLS // 2, THREADS):
        slice_input(c, task, plus(pas, tid), nw)
    stamp_w01(c, 70, 71)  # TMP-TL
    stamp(c, 49)  # TMP-TL
    # sum of squares: token t on wave t % WAVES, two columns a lane
    for t in range_constexpr(s):
        if wave == t % WAVES:
            x0 = fx.ptr_load(rl + (t * KT + 2 * lane))
            x1 = fx.ptr_load(rl + (t * KT + 2 * lane + 1))
            sq = butterfly(x0 * x0 + x1 * x1, (32, 16, 8, 4, 2, 1))
            if lane == 0:
                c["put"](c["pmix"], (task * s + t) * PART + MIX, sq)
    # mixes: fp32 MFMA 16x16x4, A = fn rows, B = R_new^T, a token tile at a time
    for t0, n in token_tiles(s):
        slice_mix(c, task, t0, n)


@flyc.jit
def slice_mix(c, task, t0, n):
    """The mix projection partials of tokens t0 .. t0 + n (``stage_slice``)."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    rl, fl, red = c["rl"], c["fl"], c["red"]
    tok = plus(t0, fx.min(lane % 16, n - 1))
    kw = KT // WAVES
    cs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    for kk in range_constexpr(kw // 4):
        colk = wave * kw + lane // 16 + 4 * kk
        b = fx.ptr_load(rl + (tok * KT + colk))
        for h in range_constexpr(2):
            row = h * 16 + lane % 16
            av = fx.ptr_load(fl + (fx.min(row, MIX - 1) * KT + colk))
            av = (row < MIX).select(av, fx.Float32(0.0))
            ops = rocdl._split_mfma_operands([av, b, cs[h], 0, 0, 0])
            cs[h] = fx.Vector(rocdl.mfma_f32_16x16x4f32(T.vec(4, T.f32), *ops).result)
    for h in range_constexpr(2):
        fx.ptr_store(cs[h], red + ((wave * 2 + h) * 64 + lane) * 4)
    gpu.barrier()
    if tid < MIX * n:
        tl = tid // MIX
        t = plus(t0, tl)
        j = tid % MIX
        h = j // 16
        ln = 16 * ((j % 16) // 4) + tl
        tot = fx.Float32(0.0)
        for w in range_constexpr(WAVES):
            tot = tot + fx.ptr_load(red + (((w * 2 + h) * 64 + ln) * 4 + j % 4))
        c["put"](c["pmix"], (task * s + t) * PART + j, tot)
    gpu.barrier()


# ---------------------------------------------------------------- gate
# comb[r][c] on lane COMB0 + 4 r + c, one DPP row: xor-butterfly sums, (e0 + e1) + (e2 + e3)
COMB0 = 16


def _row_sum(v):
    return butterfly(v, (1, 2))


def _col_sum(v):
    return butterfly(v, (4, 8))


def _row_max(v):
    return butterfly(v, (1, 2), fx.max)


@flyc.jit
def stage_gate(c, t):
    """Token t's slices, in slice order, -> post / comb / next pre."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    red = c["red"]
    a = c["args"]
    # the fused layer: the mixes to the FFN seam as tagged pairs too (``slice_gmix``)
    gmix = c.get("gmix")
    groups = SLICES // GATE_BLOCK
    # lanes 0..7 pre and post, COMB0.. comb (the lanes between repeat 0..7)
    j = (lane < COMB0).select(
        lane % (2 * HC), fx.min(lane - (COMB0 - 2 * HC), MIX - 1)
    )
    # the gate's weights in flight through the wait on the partials
    sc = [ld_f32(a["hc_scale"], i) for i in range(3)]
    base = ld_f32(a["hc_base"], j)
    if tid < groups * PART:
        g = tid // PART
        jp = tid % PART
        vals = c["poll"](
            [
                (c["pmix"], ((g * GATE_BLOCK + k) * s + t) * PART + jp, 1)
                for k in range(GATE_BLOCK)
            ]
        )
        acc = vals[0][0].bitcast(fx.Float32)
        for k in range_constexpr(1, GATE_BLOCK):
            acc = acc + vals[k][0].bitcast(fx.Float32)
        fx.ptr_store(acc, red + (g * PART + jp))
    gpu.barrier()
    if wave == 0:
        mix = fx.ptr_load(red + j)
        sq = fx.ptr_load(red + MIX)
        for g in range_constexpr(1, groups):
            mix = mix + fx.ptr_load(red + (g * PART + j))
            sq = sq + fx.ptr_load(red + (g * PART + MIX))
        # aiter's reduce: rstd = rsq(fma(sum, 1/K, eps)), then each gate fma(mix rstd, scale, base)
        v = mix * hw_rsq(fma(sq, fx.Float32(1.0 / K_MIX), fx.Float32(EPS)))
        if lane < HC:
            pre = sigmoid(fma(v, sc[0], base)) + fx.Float32(HC_EPS)
            bo.buffer_store(pre, rsrc(a["pre_out"]), t * HC + lane)
            if const_expr(gmix is not None):
                c["put"](gmix, t * GMIX + HC + HC * HC + lane, pre)
        if (lane >= HC) & (lane < 2 * HC):
            post = sigmoid(fma(v, sc[1], base)) * fx.Float32(POST_MULT)
            bo.buffer_store(post, rsrc(a["post_out"]), t * HC + lane - HC)
            if const_expr(gmix is not None):
                c["put"](gmix, t * GMIX + lane - HC, post)
        cv = fma(v, sc[2], base)
        # Triton's exp: exp2 of (x - max) log2(e)
        cv = hw_exp2((cv - _row_max(cv)) * fx.Float32(LOG2E))
        # fast_dividef is x rcp(y); its first "+ eps" contracts into the fma
        cv = fma(cv, hw_rcp(_row_sum(cv)), fx.Float32(HC_EPS))
        cv = cv * hw_rcp(_col_sum(cv) + fx.Float32(HC_EPS))
        for _ in range_constexpr(SINKHORN - 1):
            cv = cv * hw_rcp(_row_sum(cv) + fx.Float32(HC_EPS))
            cv = cv * hw_rcp(_col_sum(cv) + fx.Float32(HC_EPS))
        if (lane >= COMB0) & (lane < COMB0 + HC * HC):
            bo.buffer_store(cv, rsrc(a["comb_out"]), t * HC * HC + lane - COMB0)
            if const_expr(gmix is not None):
                c["put"](gmix, t * GMIX + HC + lane - COMB0, cv)
    gpu.barrier()


# ---------------------------------------------------------------- norm
# a lane's LSSQ partials of a token (``lin_rstd``)
LSSQ_PER_LANE = -(-SLICES // 64)


def lssq_specs(lssq, t, lane):
    """The poll specs of token t's LSSQ partials lane ``lane`` sums (``lin_rstd``):
    lane + 64 k, clamped past the last."""
    return [
        (lssq, t * SLICES + fx.min(lane + 64 * k, SLICES - 1), 1)
        for k in range(LSSQ_PER_LANE)
    ]


def lin_rstd(lane, got):
    """A token's rstd = rsq(fma(sum, 1/H, eps)) from its LSSQ partials polled by
    ``lssq_specs`` (every lane of a wave alike): a lane's in index order, then the
    wave's butterfly. The one order the norm and the router (which normalizes its own
    K part, ``moe.router_x_normed``) both take, so both get the same bits."""
    v = got[0][0].bitcast(fx.Float32)
    for k in range_constexpr(1, LSSQ_PER_LANE):
        q = got[k][0].bitcast(fx.Float32)
        if const_expr(64 * (k + 1) > SLICES):
            q = (lane + 64 * k < SLICES).select(q, fx.Float32(0.0))
        v = v + q
    tot = butterfly(v, (1, 2, 4, 8, 16, 32))
    return hw_rsq(fma(tot, fx.Float32(1.0 / HIDDEN), fx.Float32(EPS)))


@flyc.jit
def stage_norm(c, t, store):
    """Token t's RMSNorm: rstd from the slices' LSSQ partials (``lin_rstd``),
    bf16((x rstd) w), handed to ``store``."""
    tid, lane = c["tid"], c["lane"]
    a = c["args"]
    tt = fx.min(tid, 255)
    mine = tid < 256
    cols = [tt * 8 + 2048 * ch for ch in range(3)]
    at = [fx.min(cols[ch], HIDDEN - 8) for ch in range(3)]
    # the norm weights first: they do not wait on the LIN rows
    wts = [[ld_bf(a["norm_w"], at[ch] + j) for j in range(8)] for ch in range(3)]
    # the LSSQ partials and the LIN rows (two 16-byte pairs a chunk) in one poll batch:
    # the same slices put both, so a second batch only added a round trip
    got = c["poll"](
        lssq_specs(c["lssq"], t, lane)
        + [
            (c["lin"], (t * HIDDEN + at[ch]) // 2 + 2 * k, 2)
            for ch in range(3)
            for k in range(2)
        ]
    )
    sq, words = got[:LSSQ_PER_LANE], got[LSSQ_PER_LANE:]
    r = lin_rstd(lane, sq)
    for ch in range_constexpr(3):
        xs = []
        for k in range_constexpr(2):
            for w in words[2 * ch + k]:
                xs += [bf_lo(w), bf_hi(w)]
        ys = [bf16_round((xs[j] * r) * wts[ch][j]) for j in range(8)]
        store(t, at[ch], ys, mine & (cols[ch] < HIDDEN))
    gpu.barrier()


# ---------------------------------------------------------------- reduce
@flyc.jit
def stage_reduce(c, task):
    """Sum the TP ranks' attention partials at this slice's 32 columns in rank order into ``pend_lds``."""
    s, tid = c["S"], c["tid"]
    for pas in range_constexpr(0, s * COLS // 2, THREADS):
        reduce_attn_pair(c, task, plus(pas, tid))
    gpu.barrier()


@flyc.jit
def reduce_attn_pair(c, task, idx):
    """Thread ``idx``'s column pair of token idx / 16 (``stage_reduce``)."""
    s = c["S"]
    c0 = task * COLS
    sent = c.get("sattn") is not None
    # aklr shard v2: the tp (slice, destination) tasks of a slice each read its words;
    # the next launch re-arms them (``rearm_pend``)
    keep = c.get("sattn_keep", False)
    if idx < s * COLS // 2:
        t = idx // (COLS // 2)
        col = c0 + 2 * (idx % (COLS // 2))
        if const_expr(sent):
            own = preg(c["sym"], c["sattn"], "sattn")
            acc0, acc1 = sum_sent(
                own, lambda src: attn_region_pair(src, t, s, col), c["d"].tp,
                rearm=not keep,
            )
        else:
            own = preg(c["sym"], 0, "attn")
            acc0, acc1 = sum_partials(
                c["poll"],
                own,
                lambda src: attn_region_pair(src, t, s, col),
                c["d"].tp,
            )
        lds = c["pend_lds"] + (t * COLS + col - c0)
        fx.ptr_store(bf16_round(acc0), lds)
        fx.ptr_store(bf16_round(acc1), lds + 1)


@flyc.jit
def stage_reduce_pend(c, task):
    """Sum the previous K2's MoE TP partials (``defer_red``: left in the peer FFN region,
    ``pend_src``) at this slice's 32 columns in rank order into ``pend_lds``, rounded to
    bf16 as the MoE reduce stores ``out``."""
    s, tid = c["S"], c["tid"]
    for pas in range_constexpr(0, s * COLS // 2, THREADS):
        reduce_pend_pair(c, task, plus(pas, tid))
    gpu.barrier()


def pend_spec(c, task, srcs):  # TMP-PRO
    """``reduce_pend_pair``'s first sentinel loads of thread ``tid`` from both epoch
    parities' regions ``srcs``, issued before the launch's epoch is known (one pass)."""
    s, tid, tp = c["S"], c["tid"], c["d"].tp
    assert s * COLS // 2 <= THREADS
    idx = fx.min(tid, s * COLS // 2 - 1)
    t = idx // (COLS // 2)
    col = task * COLS + 2 * (idx % (COLS // 2))
    return [load_sent(a, [attn_region_pair(r, t, s, col) for r in range(tp)]) for a in srcs]


@flyc.jit
def reduce_pend_pair(c, task, idx):
    """Thread ``idx``'s column pair of token idx / 16 (``stage_reduce_pend``)."""
    s = c["S"]
    c0 = task * COLS
    src, poll, tp = c["pend_src"], c["pend_poll"], c["d"].tp
    sent = c.get("pend_sent", False)
    spec = c.get("pend_spec")  # TMP-PRO
    # aklr shard v2: the tp (slice, destination) tasks of a slice each read its words;
    # one re-arms them later (``rearm_pend``)
    keep = c.get("pend_keep", False)
    if idx < s * COLS // 2:
        t = idx // (COLS // 2)
        col = c0 + 2 * (idx % (COLS // 2))
        if const_expr(sent and spec is not None):  # TMP-PRO
            odd = c["pend_odd"]()
            first = fx.Vector.from_elements(
                [odd.select(spec[1][r], spec[0][r]) for r in range(tp)], fx.Int32
            )
            acc0, acc1 = sum_sent(
                src, lambda r: attn_region_pair(r, t, s, col), tp, first=first
            )
        elif const_expr(sent):
            acc0, acc1 = sum_sent(
                src, lambda r: attn_region_pair(r, t, s, col), tp, rearm=not keep
            )
        else:
            acc0, acc1 = sum_partials(
                poll, src, lambda r: attn_region_pair(r, t, s, col), tp
            )
        lds = c["pend_lds"] + (t * COLS + col - c0)
        fx.ptr_store(bf16_round(acc0), lds)
        fx.ptr_store(bf16_round(acc1), lds + 1)


@flyc.jit
def rearm_pend(c, task, live):
    """aklr shard v2: re-arm slice ``task``'s words of sentinel region ``pend_src`` that
    the slice's ``pend_keep`` readers left (``reduce_pend_pair``'s), where ``live``."""
    s, tid, tp, src = c["S"], c["tid"], c["d"].tp, c["pend_src"]
    c0 = task * COLS
    for pas in range_constexpr(0, s * COLS // 2, THREADS):
        idx = plus(pas, tid)
        if live & (idx < s * COLS // 2):
            t = idx // (COLS // 2)
            col = c0 + 2 * (idx % (COLS // 2))
            rearm_sent(src, [attn_region_pair(r, t, s, col) for r in range(tp)])


@flyc.jit
def stage_push(c, task, part):
    """Push this rank's attention partial at this slice's 32 columns to every rank's ATTN region."""
    s, tid, tp = c["S"], c["tid"], c["d"].tp
    sent = c.get("sattn") is not None
    for pas in range_constexpr(0, s * COLS // 2, THREADS):
        idx = plus(pas, tid)
        if idx < s * COLS // 2:
            t = idx // (COLS // 2)
            col = task * COLS + 2 * (idx % (COLS // 2))
            w = bo.buffer_load(
                rsrc(part), (t * HIDDEN + col) // 2, vec_width=1, dtype=T.i32
            )
            pair = attn_region_pair(c["rank"], t, s, col)
            for p in range_constexpr(tp):
                if const_expr(sent):
                    dst = preg(c["peer_addr"](p), c["sattn"], "sattn")
                    put_sent(dst, pair, sent_word(fx.Int32(w)))
                else:
                    c["put_words"](preg(c["peer_addr"](p), 0, "attn"), pair, [w])
