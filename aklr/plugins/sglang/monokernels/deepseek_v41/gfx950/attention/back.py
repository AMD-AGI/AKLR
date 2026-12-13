# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K2 ``back``: one DeepSeek-V4.1 attention layer from the rotated query to the
rank's wo_b partial, adapted from vLLM's mono decode (``attention/back.py``).

One launch a layer and rank runs split (flash-decoding over a chunk of a token's
keys from K1's key table, every head of the rank), combine (the chunks merged with
the sink, inverse GPT-J RoPE -> MXFP8 XO as tagged words), wo_a (-> MXFP8 X8B) and
wo_b (-> the caller's hook); the stages hand off device-scope data behind tagged
flags or as tagged words. A token's split and combine units share an XCD where they
fit (``attn_xcd``), so its hand-off stays on that XCD's side of the fabric.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from aklr.plugins.sglang.monokernels.common.mx import clamp_fp8
from aklr.plugins.sglang.monokernels.common.ops import (
    CM_DEV,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    fp8_pack4,
    fresh,
    global_load,
    hw_exp2,
    lane_gather,
    mfma_bf16,
    row_sum,
    rsrc,
    xshfl,
)
from aklr.plugins.sglang.monokernels.common.plan import (
    BLOCKS,
    THREADS,
    WAVES,
    first_task,
)
from aklr.plugins.sglang.monokernels.common.stamps import stamp
from aklr.plugins.sglang.monokernels.common.stamps import stamp_dep  # TMP-TL
from aklr.plugins.sglang.monokernels.common.sync import MASK_OOB, POLL_MAX
from aklr.plugins.sglang.monokernels.deepseek_v41.gfx950.stages.gemv import (
    ld_f32,
    lds_row,
)

from .device import (
    KV_ROW,
    XCDS,
    Dual,
    Mailbox,
    fp8x8_bf16,
    ld_i32,
    mx_code,
    mx_mul,
    pow2,
)
from .gemv import (
    RED,
    gemv_loads,
    gemv_mfmas,
    rows_polls,
    rows_store,
)
from .plan import (
    DATA,
    HALF,
    HEAD_DIM,
    HEAD_TILE,
    KEYS,
    NOPE,
    ROPE,
    ROWS,
    TOPK,
    WOA_ROWS,
    Dims,
    cdiv,
    chunk_keys,
    head_groups,
    key_tiles,
    tile_rows,
    token_tiles,
)

_STREAM = fx.Stream(None)
NEG = -3.4028234663852886e38
LOG2E = 1.4426950408889634
REC = DATA + 8  # a raw record row in LDS: 576 data bytes + 8 scale bytes
# a q row in LDS, i32 words: 512 bf16 + 16 B of pad, so rows do not alias banks
Q_ROW = HEAD_DIM // 2 + 4
P_PAD = 2  # i32 words past a P row: 16 head rows read together hit distinct banks
# wo_a's K order: waves 0..3 / 4..7 take the two 16-row tiles, a K range each, summed in wave order
WOA_SPLIT_K = WAVES * ROWS // WOA_ROWS


class BackBuild(msgspec.Struct, frozen=True):
    tokens: int
    tp: int
    ratio: int  # 0: window only; 1 / 2: top-k over a compressed cache
    timeline: bool = False
    shuffled: bool = False  # wo_b in aiter's (16, 16) preshuffle (wo_a stays row-major)


def plus(t0, v):
    return v if isinstance(t0, int) and t0 == 0 else v + t0


def p_row(d: Dims, s: int) -> int:
    """A P row (one head's chunk of bf16 p) in LDS, i32 words."""
    return chunk_keys(d, s) // 2 + P_PAD


@flyc.jit
def publish(c, region, i):
    """This CTA's stores visible device-wide, then the flag pair (region, i)."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if c["tid"] == 0:
        c["mb"].put(region, i, fx.Int32(1))


@flyc.jit
def await_flags(c, region, n, index):
    """Thread u < n polls flag ``index(u)``; then the CTA proceeds."""
    tid = c["tid"]
    if tid < n:
        c["mb"].poll([(region, index(fx.min(tid, n - 1)), 1)])
    gpu.barrier()


# ---------------------------------------------------------------- keys


def fused_lens(c, t):
    """The fused layer's (ntopk, kv_len) of token t, as K1's ``stage_kt``."""
    a = c["args"]
    sw = c["fused"]["sw"]
    live = ld_i32(a["slot"], a["slot_words"] * t) >= 0
    nswa = live.select(fx.min(ld_i32(a["swa_lens"], t), fx.Int32(sw)), fx.Int32(0))
    ntopk = live.select(fx.min(ld_i32(a["topk_lens"], t), fx.Int32(TOPK)), fx.Int32(0))
    return ntopk, ntopk + nswa


def fused_key(c, t, k, lens, wait=None):
    """The fused layer's key table entry (token t, key k < KEYS), as K1's ``stage_kt``.
    ``wait`` (aklr): run past the window's loads, before the top-k's (this launch's)."""
    a = c["args"]
    sw = c["fused"]["sw"]
    ntopk, kv_len = lens
    sidx = fx.min(fx.max(k - ntopk, 0), sw - 1)
    s_slot = ld_i32(a["swa_idx"], t * sw + sidx)
    val = ((k < kv_len) & (s_slot >= 0)).select(s_slot, fx.Int32(-1))
    if const_expr(wait is not None):
        wait()
    if const_expr("ktag" in c["fused"]):
        # aklr: the select's page index itself as a tagged pair (``_select_topk``)
        local = fx.Int32(
            c["mb"].poll([(c["fused"]["ktag"], t * TOPK + fx.min(k, TOPK - 1), 1)])[0][0]
        )
    else:
        # ``krdy`` (aklr): an index source's top-k, this launch's
        cm = CM_DEV if const_expr("krdy" in c["fused"]) else 0
        local = ld_i32(a["topk"], t * TOPK + fx.min(k, TOPK - 1), cm)
    c_val = (local >= 0).select(local | fx.Int32(-2147483648), fx.Int32(-1))
    return (k < ntopk).select(c_val, val)


def _split_lane_key(c, unit):
    """(token, chunk's first key, this lane's key, live) of split ``unit``."""
    d, s = c["d"], c["S"]
    nchunk = c["nchunk"]
    t = unit // nchunk
    wpg = WAVES // head_groups(d, s)
    kt = c["wave"] % wpg
    k0 = (unit % nchunk) * chunk_keys(d, s)
    return t, k0, k0 + kt * 16 + c["lane"] % 16, kt < key_tiles(d, s)


def fused_entry(c, t, key, wait=None):
    """The fused layer's (kv_len, key table entry, this step's row of the key or -1)."""
    a, s = c["args"], c["S"]
    lens = fused_lens(c, t)
    val = fused_key(c, t, key, lens, wait)
    newrow = fx.Int32(-1)
    for t2 in range_constexpr(s):
        s2 = ld_i32(a["slot"], a["slot_words"] * t2)
        newrow = ((val >= 0) & (val == s2)).select(fx.Int32(t2), newrow)
    return lens[1], val, newrow


def split_unit(key, bid):
    """This CTA's split unit as ``run_back`` places them (n_split: none); one at most."""
    s = key.tokens
    _, n_split, _, _, _, _, _ = back_plan(key)
    xcd = attn_xcd(key)
    if xcd is not None:
        slots, nchunk = xcd[0], n_split // s
        xj = bid // XCDS
        xt = (xj // slots) * XCDS + bid % XCDS
        xs = xj % slots
        return ((xt < s) & (xs < nchunk)).select(xt * nchunk + xs, fx.Int32(n_split))
    assert n_split <= BLOCKS
    return (bid < n_split).select(bid, fx.Int32(n_split))


def fused_pre(c, key, bid):
    """The fused layer's split key entry of this CTA's unit (``fused_entry``), read at
    the launch's start: the split's dependent loads off the K1 / K2 boundary."""
    _, n_split, _, _, _, _, _ = back_plan(key)
    unit = fx.min(split_unit(key, bid), n_split - 1)
    t, _, k, _ = _split_lane_key(c, unit)
    return fused_entry(c, t, k)


def fused_pre_issue(c, key, bid):  # TMP-PRO
    """``fused_pre``'s loads that wait on nothing (the token's lens and slot, its
    top-k entry, the step's slots), issued at the launch's start."""
    _, n_split, _, _, _, _, _ = back_plan(key)
    unit = fx.min(split_unit(key, bid), n_split - 1)
    t, _, k, _ = _split_lane_key(c, unit)
    a, s = c["args"], c["S"]
    return {
        "t": t,
        "k": k,
        "slot": ld_i32(a["slot"], a["slot_words"] * t),
        "swl": ld_i32(a["swa_lens"], t),
        "tkl": ld_i32(a["topk_lens"], t),
        "local": ld_i32(a["topk"], t * TOPK + fx.min(k, TOPK - 1)),
        "s2": [ld_i32(a["slot"], a["slot_words"] * t2) for t2 in range(s)],
    }


def fused_pre_finish(c, p):  # TMP-PRO
    """``fused_pre`` from ``fused_pre_issue``'s loads: its window load (on the token's
    lens) issued here, past the launch's first stage."""
    a, sw = c["args"], c["fused"]["sw"]
    t, k = p["t"], p["k"]
    live = p["slot"] >= 0
    nswa = live.select(fx.min(p["swl"], fx.Int32(sw)), fx.Int32(0))
    ntopk = live.select(fx.min(p["tkl"], fx.Int32(TOPK)), fx.Int32(0))
    kv_len = ntopk + nswa
    sidx = fx.min(fx.max(k - ntopk, 0), sw - 1)
    s_slot = ld_i32(a["swa_idx"], t * sw + sidx)
    val = ((k < kv_len) & (s_slot >= 0)).select(s_slot, fx.Int32(-1))
    local = p["local"]
    c_val = (local >= 0).select(local | fx.Int32(-2147483648), fx.Int32(-1))
    val = (k < ntopk).select(c_val, val)
    newrow = fx.Int32(-1)
    for t2 in range_constexpr(len(p["s2"])):
        newrow = ((val >= 0) & (val == p["s2"][t2])).select(fx.Int32(t2), newrow)
    return kv_len, val, newrow


def key_rec(c, t, k, live=True, val=None, new=None):
    """(data address, scale address, valid) of token t's key k from K1's key
    table: slot | 1 << 31 for a compressed row, a window slot otherwise, -1 for
    none (it reads a zero record: its scores are masked, its values zeros).
    ``val``: the entry itself (the fused layer's); ``new``: the key's record is this
    launch's, read elsewhere (the zero record here)."""
    a, ratio = c["args"], c["ratio"]
    if const_expr(val is None):
        # a table this launch wrote (``krdy``: an index source's) is read past the CU's cache
        cm = CM_DEV if const_expr("krdy" in c) else 0
        val = ld_i32(a["kt"], t * KEYS + fx.min(fx.max(k, 0), KEYS - 1), cm)
    ok = val != fx.Int32(-1)
    if const_expr(live is not True):
        ok = ok & live
    slot = ok.select(val & fx.Int32(0x7FFFFFFF), fx.Int32(0))
    if const_expr(ratio > 0):
        is_c = ok & (val < 0)
        blk = is_c.select(a["comp_block"], a["swa_block"])
        stride = is_c.select(a["comp_stride"], a["swa_stride"])
        base = is_c.select(a["comp"], a["swa"])
    else:
        blk, stride, base = a["swa_block"], a["swa_stride"], a["swa"]
    b = slot // blk
    off = slot % blk
    page = base + fx.Int64(b) * stride
    z = a["zrec"]
    rd = ok if const_expr(new is None) else ok & (new == False)  # noqa: E712
    data = rd.select(page + fx.Int64(off * DATA), z)
    sc = rd.select(page + fx.Int64(blk * DATA + off * 8), z + fx.Int64(DATA))
    return data, sc, ok


ROPE_W0 = (DATA - 2 * ROPE) // 4  # a record's first rope word


def _or_row(v, kvrow, on, w, n):
    """``v`` OR-ed with n words of KVROW at word ``w`` where ``on`` (else zeros: the
    load reads past the buffer)."""
    r = fx.Vector(
        bo.buffer_load(
            rsrc(kvrow, MASK_OOB),
            on.select(w, fx.Int32(MASK_OOB // 4)),
            vec_width=n,
            dtype=T.i32,
            cache_modifier=CM_DEV,
        )
    )
    return fx.Vector.from_elements([v[e] | r[e] for e in range(n)], fx.Int32)


def _scale_byte(scw, blk64):
    return (scw[blk64 // 4] >> (blk64 % 4 * 8)) & 0xFF


def _fp8_pair_f32(word, scale, hi):
    v = rocdl.cvt_scalef32_pk_f32_fp8(
        fx.Vector.make_type(2, fx.Float32),
        as_ir_value(fx.Int32(word)),
        as_ir_value(fx.Float32(scale)),
        hi,
    )
    v = fx.Vector(v)
    return [v[0], v[1]]


# ---------------------------------------------------------------- split


@flyc.jit
def _fused_rows_ready(fz, kvrdy, tid, s):
    """The fused layer: every row of this step's KVROW records flagged (K1's)."""
    if tid < s:
        fz["mb"].poll([(kvrdy, fx.min(tid, s - 1), 1)])
    gpu.barrier()


@flyc.jit
def _fused_q(fz, qp, t, tid, d, qrow):
    """The fused layer's q: token t's rows as wq_b published them, two pairs a load."""
    qspecs = []
    for i in range_constexpr(cdiv(qrow, THREADS)):
        u = fx.min(fresh(tid) + THREADS * i, qrow - 1)
        base = (t * d.q_rows) // 2 + u * 4
        qspecs += [(qp, base, 2), (qp, base + 2, 2)]
    qw = fz["smb"].poll_masked(qspecs)
    return [
        fx.Vector.from_elements(qw[2 * i] + qw[2 * i + 1], fx.Int32)
        for i in range(cdiv(qrow, THREADS))
    ]


@flyc.jit
def stage_split(c, unit):
    """Flash-decoding over chunk ``unit % nchunk`` of token ``unit // nchunk``,
    every head of the rank -> the chunk's partial and (max, sum) per head.

    Wave (head group hg, key tile kt) takes keys 16 kt .. of the chunk, loaded and
    dequantized once, against the group's head tiles; then wave w takes dims
    64 w .. of the PV over every key and head."""
    tid, lane, wave, d, s = c["tid"], c["lane"], c["wave"], c["d"], c["S"]
    a, sl = c["args"], c["sl"]
    nchunk = c["nchunk"]
    t = unit // nchunk
    ch = unit % nchunk
    ck = chunk_keys(d, s)
    ngrp = head_groups(d, s)
    wpg = WAVES // ngrp  # waves a head group
    nkt = key_tiles(d, s)  # 16-key tiles a chunk; the group's other waves only do the PV
    nht = d.head_tiles // ngrp  # head tiles a wave
    hgi = wave // wpg
    kt = wave % wpg
    live = kt < nkt
    g = lane // 16
    r16 = lane % 16
    k0 = ch * ck
    qrow = d.heads * HEAD_DIM // 8
    fz = c.get("fused")
    tagged = tagged_part(c)
    key = k0 + kt * 16 + r16
    if const_expr(fz is None):
        # q does not depend on the key table: in flight before an index source's wait
        qv = []
        for i in range_constexpr(cdiv(qrow, THREADS)):
            u = fresh(tid) + THREADS * i
            qv.append(
                fx.Vector(
                    bo.buffer_load(
                        rsrc(a["q"]),
                        (t * d.q_rows) // 2 + fx.min(u, qrow - 1) * 4,
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
            )
        if const_expr("krdy" in c):
            # an index source's table: this launch builds it after the indexer ran
            await_flags(c, c["krdy"], 1, lambda u: t)
        # kv_len and this lane's key load together: the table holds -1 past a token's keys
        kv_len = ld_i32(a["klen"], t, CM_DEV if const_expr("krdy" in c) else 0)
        data, sc, okv = key_rec(c, t, key, live)
    else:
        # the fused layer: K1's key table computed here; a key whose record this
        # launch wrote (a window slot of this step's rows) comes from KVROW
        pre = fz.get("pre")
        wait = None
        kvrow, kvrdy, qp = fz["kvrow"], fz["kvrdy"], fz["qp"]
        if const_expr("ktag" in fz):
            # aklr: the top-k entries polled themselves (``_select_topk``'s tagged
            # pairs); this step's records' flags and q first, under the select
            assert pre is None
            _fused_rows_ready(fz, kvrdy, tid, s)
            qf0 = _fused_q(fz, qp, t, tid, d, qrow)
        elif const_expr("krdy" in fz):
            # aklr: an index source's top-k, selected in this launch past its K1 part;
            # the window's entry loads in flight through the wait
            assert pre is None
            wait = lambda: await_flags(c, fz["krdy"], 1, lambda u: t)  # noqa: E731
        if const_expr(pre is not None):
            # read at the launch's start (``fused_pre``): this CTA's one unit
            kv_len, val, newrow = pre
        else:
            kv_len, val, newrow = fused_entry(c, t, key, wait)
        new = newrow >= 0
        data, sc, okv = key_rec(c, t, key, live, val=val, new=new)
        rowoff = fx.max(newrow, 0) * KV_ROW
    if k0 < kv_len:
        # lane g's 16 B slices: e4m3 dims 64 c + 16 g .., bf16 rope dims 32 c + 8 g ..
        scw = global_load(sc, words=2)
        nope = [
            global_load(data + fx.Int64(64 * c4 + 16 * g), words=4)
            for c4 in range(NOPE // 64)
        ]
        rope = [
            global_load(data + fx.Int64(NOPE + (cc * 32 + 8 * g) * 2), words=4)
            for cc in range(ROPE // 32)
        ]
        if const_expr(fz is not None):
            # this step's records: every row's flag, then the new keys' lanes read
            # theirs (the others read past the buffer: zeros, OR-ed onto the pool's)
            if const_expr("ktag" not in fz):
                _fused_rows_ready(fz, kvrdy, tid, s)

            nope = [
                _or_row(nope[c4], kvrow, new, rowoff + 16 * c4 + 4 * g, 4)
                for c4 in range(NOPE // 64)
            ]
            rope = [
                _or_row(rope[cc], kvrow, new, rowoff + ROPE_W0 + 16 * cc + 4 * g, 4)
                for cc in range(ROPE // 32)
            ]
            scw = _or_row(scw, kvrow, new, rowoff + DATA // 4, 2)
            if const_expr("ktag" in fz):
                qf = qf0
            else:
                qf = _fused_q(fz, qp, t, tid, d, qrow)
        # (a name of its own: the fused layer's q is not the value qv held before)
        qs = qv if const_expr(fz is None) else qf
        for i in range_constexpr(cdiv(qrow, THREADS)):
            u = fresh(tid) + THREADS * i
            if u < qrow:
                fx.ptr_store(
                    qs[i],
                    sl["q"]
                    + (u // (HEAD_DIM // 8)) * Q_ROW
                    + (u % (HEAD_DIM // 8)) * 4,
                )
        # the raw rows to LDS for the PV: every head group loaded the same keys, group 0 stores
        if (hgi == 0) & live:
            rawb = sl["raw"] + (kt * 16 + r16) * (REC // 4)
            for c4 in range_constexpr(NOPE // 64):
                fx.ptr_store(nope[c4], rawb + (64 * c4 + 16 * g) // 4)
            for cc in range_constexpr(ROPE // 32):
                fx.ptr_store(rope[cc], rawb + (NOPE + (cc * 32 + 8 * g) * 2) // 4)
            if g == 0:
                fx.ptr_store(scw, rawb + DATA // 4)
        gpu.barrier()
        stamp(c, 5)
        # QK: MFMA K chunk 2 c + h is nope dims 64 c + 16 g + 8 h .., q read in the same order
        scale = a["qk_scale"].bitcast(fx.Float32)
        st = sl["st"]
        accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(nht)]
        for c4 in range_constexpr(NOPE // 64):
            ksc = pow2(_scale_byte(scw, c4))
            for h2 in range_constexpr(2):
                kw = fp8x8_bf16(nope[c4][2 * h2], nope[c4][2 * h2 + 1], ksc).bitcast(
                    fx.BFloat16
                )
                for ht in range_constexpr(nht):
                    qb = sl["q"] + ((hgi * nht + ht) * HEAD_TILE + r16) * Q_ROW
                    qw = fx.ptr_load(
                        qb + 32 * c4 + 8 * g + 4 * h2,
                        result_type=fx.Vector.make_type(4, fx.Int32),
                    )
                    accs[ht] = mfma_bf16(kw, qw.bitcast(fx.BFloat16), accs[ht])
        for cc in range_constexpr(ROPE // 32):
            kw = rope[cc].bitcast(fx.BFloat16)
            for ht in range_constexpr(nht):
                qb = sl["q"] + ((hgi * nht + ht) * HEAD_TILE + r16) * Q_ROW
                qw = fx.ptr_load(
                    qb + (NOPE + cc * 32 + 8 * g) // 2,
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
                accs[ht] = mfma_bf16(kw, qw.bitcast(fx.BFloat16), accs[ht])
        # scores of keys 4 g + i (C rows), head r16 of a tile (C column)
        ok = (key < kv_len) & okv
        okw = ok.select(fx.Int32(1), fx.Int32(0))
        valid = [lane_gather(okw, 4 * g + i) != 0 for i in range(4)]
        svs = []
        for ht in range_constexpr(nht):
            sv = [
                valid[i].select(accs[ht][i] * scale, fx.Float32(NEG)) for i in range(4)
            ]
            mw = butterfly(
                fx.max(fx.max(sv[0], sv[1]), fx.max(sv[2], sv[3])), (32, 16), fx.max
            )
            if (g == 0) & live:
                fx.ptr_store(mw, st + ((hgi * nht + ht) * nkt + kt) * HEAD_TILE + r16)
            svs.append(sv)
        gpu.barrier()
        lst = st + d.heads * nkt
        for ht in range_constexpr(nht):
            hti = hgi * nht + ht
            m = fx.ptr_load(st + (hti * nkt) * HEAD_TILE + r16)
            for j in range_constexpr(1, nkt):
                m = fx.max(m, fx.ptr_load(st + (hti * nkt + j) * HEAD_TILE + r16))
            sv = svs[ht]
            p = [valid[i].select(hw_exp2(sv[i] - m), fx.Float32(0.0)) for i in range(4)]
            lw = (p[0] + p[2]) + (p[1] + p[3])
            lw = lw + xshfl(lw, 32)
            lw = lw + xshfl(lw, 16)
            pw = (
                fx.Vector.from_elements(p, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
            )
            pbase = (
                sl["p"]
                + (hti * HEAD_TILE + r16) * p_row(d, s)
                + (fx.min(kt, nkt - 1) * 16 + 4 * g) // 2
            )
            if live:
                fx.ptr_store(fx.Vector.from_elements([pw[0], pw[1]], fx.Int32), pbase)
            if (g == 0) & live:
                fx.ptr_store(lw, lst + (hti * nkt + kt) * HEAD_TILE + r16)
        gpu.barrier()
        if const_expr(tagged):
            # every thread (a head each, clamped): put after the partials
            th = fx.min(tid, d.heads - 1)
            tht = th // HEAD_TILE
            thr = th % HEAD_TILE
            smax = fx.ptr_load(st + (tht * nkt) * HEAD_TILE + thr)
            ssum = fx.ptr_load(lst + (tht * nkt) * HEAD_TILE + thr)
            for j in range_constexpr(1, nkt):
                smax = fx.max(smax, fx.ptr_load(st + (tht * nkt + j) * HEAD_TILE + thr))
                ssum = ssum + fx.ptr_load(lst + (tht * nkt + j) * HEAD_TILE + thr)
        if const_expr(not tagged):
            if tid < d.heads:
                hts = tid // HEAD_TILE
                hr = tid % HEAD_TILE
                mm = fx.ptr_load(st + (hts * nkt) * HEAD_TILE + hr)
                ll = fx.ptr_load(lst + (hts * nkt) * HEAD_TILE + hr)
                for j in range_constexpr(1, nkt):
                    mm = fx.max(mm, fx.ptr_load(st + (hts * nkt + j) * HEAD_TILE + hr))
                    ll = ll + fx.ptr_load(lst + (hts * nkt + j) * HEAD_TILE + hr)
                bo.buffer_store(
                    fx.Vector.from_elements([mm, ll], fx.Float32),
                    rsrc(c["pstat"]),
                    ((t * nchunk + ch) * d.heads + tid) * 2,
                    cache_modifier=CM_DEV,
                )
        # PV: wave w dims 64 w + 4 r16 + dt (an LDS word holds a key's four), lane g keys 4 g + j
        is_rope = wave == WAVES - 1
        dbase = 64 * wave
        sh = (wave % 4) * 8
        accs = [
            [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
            for _ in range(d.head_tiles)
        ]
        for kt2 in range_constexpr(nkt):
            rb0 = sl["raw"] + (kt2 * 16 + 4 * g) * (REC // 4)
            vv = fx.Vector.filled(16, 0.0, fx.Float32)  # [dt][j]
            if is_rope:
                rv = []
                for j in range_constexpr(4):
                    rw = fx.ptr_load(
                        rb0 + j * (REC // 4) + (NOPE + 8 * r16) // 4,
                        result_type=fx.Vector.make_type(2, fx.Int32),
                    )
                    rv.append([bf_lo(rw[0]), bf_hi(rw[0]), bf_lo(rw[1]), bf_hi(rw[1])])
                vv = fx.Vector.from_elements(
                    [rv[j][dt] for dt in range(4) for j in range(4)], fx.Float32
                )
            else:
                nv = []
                for j in range_constexpr(4):
                    rb = rb0 + j * (REC // 4)
                    w = fx.ptr_load(rb + (dbase + 4 * r16) // 4)
                    scb = fx.ptr_load(rb + DATA // 4 + wave // 4)
                    scl = pow2((scb >> sh) & 0xFF)
                    nv.append(
                        _fp8_pair_f32(w, scl, False) + _fp8_pair_f32(w, scl, True)
                    )
                vv = fx.Vector.from_elements(
                    [nv[j][dt] for dt in range(4) for j in range(4)], fx.Float32
                )
            for ht2 in range_constexpr(d.head_tiles):
                pb = fx.ptr_load(
                    sl["p"]
                    + (ht2 * HEAD_TILE + r16) * p_row(d, s)
                    + (kt2 * 16 + 4 * g) // 2,
                    result_type=fx.Vector.make_type(2, fx.Int32),
                ).bitcast(fx.Int16)
                for dt in range_constexpr(4):
                    av = (
                        fx.Vector.from_elements(
                            [vv[dt * 4 + j] for j in range(4)], fx.Float32
                        )
                        .to(fx.BFloat16)
                        .bitcast(fx.Int16)
                    )
                    accs[ht2][dt] = fx.Vector(
                        rocdl.mfma_f32_16x16x16bf16_1k(
                            T.vec(4, T.f32), [av, pb, accs[ht2][dt]]
                        )
                    )
        stamp(c, 6)
        # partial[t][ch][head][dim] bf16: lane (r16, g) owns 32 contiguous B, dims 64 w + 16 g ..
        for ht2 in range_constexpr(d.head_tiles):
            hh = ht2 * HEAD_TILE + r16
            words = []
            for i in range_constexpr(4):
                v4 = fx.Vector.from_elements(
                    [accs[ht2][dt][i] for dt in range(4)], fx.Float32
                )
                w2 = v4.to(fx.BFloat16).bitcast(fx.Int32)
                words += [w2[0], w2[1]]
            off = (((t * nchunk + ch) * d.heads + hh) * HEAD_DIM + dbase + 16 * g) // 2
            if const_expr(tagged):
                # tagged words (the data its own flag): the combine polls them, no
                # store wait and flag between
                for j in range_constexpr(4):
                    c["mb"].put_words(c["part"], off + 2 * j, words[2 * j : 2 * j + 2])
            else:
                for hlf in range_constexpr(2):
                    bo.buffer_store(
                        fx.Vector.from_elements(words[4 * hlf : 4 * hlf + 4], fx.Int32),
                        rsrc(c["part"]),
                        off + 4 * hlf,
                        cache_modifier=CM_DEV,
                    )
        if const_expr(tagged):
            # (max, sum) last: the combine's cheap first wait, the partials mostly
            # in by the time it sees them
            if tid < d.heads:
                put_stat(c, (t * nchunk + ch) * d.heads + tid, smax, ssum)
        else:
            publish(c, c["srdy"], t * nchunk + ch)
        stamp(c, 7)
    if const_expr(fz is not None or tagged):
        if (k0 >= kv_len) & (ch == 0):
            # a pad row: its q (every wq_b, so K1's whole seam) before its first
            # chunk's flag, which its combine awaits: the chain that orders the FFN's
            # seam regions after K1's (``stage_combine``)
            if const_expr(fz is not None):
                pspecs = []
                for i in range_constexpr(cdiv(qrow, THREADS)):
                    u = fx.min(fresh(tid) + THREADS * i, qrow - 1)
                    base = (t * d.q_rows) // 2 + u * 4
                    pspecs += [(qp, base, 2), (qp, base + 2, 2)]
                fz["smb"].poll_masked(pspecs)
            if const_expr(tagged):
                # its combine polls chunk 0: zero partials, an empty (max, sum)
                z = fx.Int32(0)
                for i in range_constexpr(cdiv(d.heads * HEAD_DIM // 2, 2 * THREADS)):
                    u = fx.min(tid + THREADS * i, d.heads * HEAD_DIM // 4 - 1)
                    c["mb"].put_words(c["part"], (t * nchunk * d.heads * HEAD_DIM) // 2 + 2 * u, [z, z])
                if tid < d.heads:
                    put_stat(c, t * nchunk * d.heads + tid, fx.Float32(NEG), fx.Float32(0.0))
            else:
                publish(c, c["srdy"], t * nchunk + ch)


# ---------------------------------------------------------------- combine

# TMP-CH: heads a combine unit (8: a wave each; 4 / 2: two / four waves a head)
COMB_HEADS = int(__import__("os").environ.get("SGLANG_AMD_MONO_CH", "2"))
# TMP-TPR: the split's partials as tagged words the combine polls (no flag hop)
TPR = int(__import__("os").environ.get("SGLANG_AMD_MONO_TPR", "0"))


def tagged_part(c):
    """Whether the split hands its partials off as tagged words (a combine lane
    polls a spec a chunk, and one for the chunks' (max, sum))."""
    return bool(TPR) and COMB_HEADS <= 4 and c["nchunk"] + 1 <= POLL_MAX


def put_stat(c, i, m, l):
    """(max, sum) ``i`` of the partials as two tagged words."""
    c["mb"].put_words(c["pstat"], 2 * i, [m.bitcast(fx.Int32), l.bitcast(fx.Int32)])


@flyc.jit
def stage_combine(c, unit):
    """(token, COMB_HEADS heads) ``unit``, WAVES // COMB_HEADS waves a head, dpl dims
    a lane: the chunks merged with the sink folded in, bf16, inverse RoPE, bf16 ->
    MXFP8 of each 32 dims as tagged words (XO8 / XO8S, ROCm/ATOM's XO): wo_a polls
    the rows."""
    lane, wave, d, s = c["lane"], c["wave"], c["d"], c["S"]
    a = c["args"]
    wph = WAVES // COMB_HEADS  # waves a head
    dpl = HEAD_DIM // (64 * wph)  # dims a lane
    hg_n = d.heads // COMB_HEADS
    t = unit // hg_n
    hg = unit % hg_n
    h = hg * COMB_HEADS + wave // wph
    nchunk = c["nchunk"]
    ck = chunk_keys(d, s)
    tagged = tagged_part(c)
    pos = ld_i32(a["pos"], 2 * t)
    sink = ld_f32(a["sink"], h) * fx.Float32(LOG2E)
    d0 = (wave % wph) * (64 * dpl) + lane * dpl
    rope_lane = d0 >= NOPE
    jj = fx.max((d0 - NOPE) // 2, 0)  # dpl / 2 pairs from here
    cs = [
        rope_lane.select(ld_f32(a["cos_sin"], pos * ROPE + jj + i), fx.Float32(1.0))
        for i in range(dpl // 2)
    ]
    sn = [
        rope_lane.select(
            ld_f32(a["cos_sin"], pos * ROPE + HALF + jj + i), fx.Float32(0.0)
        )
        for i in range(dpl // 2)
    ]
    # the position, sink and RoPE above do not depend on the key table
    if const_expr(c.get("fused") is not None):
        kv_len = fused_lens(c, t)[1]
        nlive = (kv_len + ck - 1) // ck
        if const_expr(not tagged):
            # a pad row's first chunk flags too (``stage_split``)
            await_flags(c, c["srdy"], fx.max(nlive, 1), lambda u: t * nchunk + u)
    else:
        if const_expr("krdy" in c):
            # an index source's key count: written by this launch, past the CU's cache
            await_flags(c, c["krdy"], 1, lambda u: t)
        kv_len = ld_i32(a["klen"], t, CM_DEV if const_expr("krdy" in c) else 0)
        nlive = (kv_len + ck - 1) // ck
        if const_expr(not tagged):
            await_flags(c, c["srdy"], nlive, lambda u: t * nchunk + u)
    stamp(c, 29)  # TMP-TL
    m = fx.Float32(NEG)
    ms, ls, vs = [], [], []
    if const_expr(tagged):
        # lane l's (max, sum): chunk l % nchunk's (a pad row's chunk 0 writes one),
        # polled first; then the partials, a spec a chunk (past the live ones, the
        # last live one's again: loaded, not awaited)
        last = fx.max(nlive, 1) - 1
        sc_ = fx.min(lane % nchunk, last)
        sspec = (c["pstat"], 2 * ((t * nchunk + sc_) * d.heads + h), 2)
        if const_expr(TPR == 2):
            # a gate as ``await_flags``'s: a thread a (head, chunk) polls its (max,
            # sum), then every lane polls its words at once (in by then, mostly)
            tid = c["tid"]
            if tid < COMB_HEADS * nchunk:
                gh = hg * COMB_HEADS + tid // nchunk
                gc = fx.min(tid % nchunk, last)
                c["mb"].poll([(c["pstat"], 2 * ((t * nchunk + gc) * d.heads + gh), 2)])
            gpu.barrier()
        else:
            # every lane its (max, sum) first: fewer bytes a retry
            c["mb"].poll([sspec])
        pspecs = [sspec] + [
            (
                c["part"],
                (((t * nchunk + fx.min(cc, last)) * d.heads + h) * HEAD_DIM + d0) // 2,
                dpl // 2,
            )
            for cc in range(nchunk)
        ]
        got = c["mb"].poll(pspecs)
        st, got = got[0], got[1:]
        stamp(c, 30)  # TMP-TL
        for cc in range_constexpr(nchunk):
            live = cc < nlive
            mc = live.select(lane_gather(st[0], cc).bitcast(fx.Float32), fx.Float32(NEG))
            ms.append(mc)
            ls.append(live.select(lane_gather(st[1], cc).bitcast(fx.Float32), fx.Float32(0.0)))
            vals = []
            for e in range_constexpr(dpl // 2):
                vals += [bf_lo(got[cc][e]), bf_hi(got[cc][e])]
            vs.append([live.select(v, fx.Float32(0.0)) for v in vals])
            m = fx.max(m, mc)
    else:
        for cc in range_constexpr(nchunk):
            live = cc < nlive
            stv = fx.Vector(
                bo.buffer_load(
                    rsrc(c["pstat"]),
                    ((t * nchunk + cc) * d.heads + h) * 2,
                    vec_width=2,
                    dtype=T.f32,
                )
            )
            pl = bo.buffer_load(
                rsrc(c["part"]),
                (((t * nchunk + cc) * d.heads + h) * HEAD_DIM + d0) // 2,
                vec_width=dpl // 2,
                dtype=T.i32,
            )
            pv = [fx.Int32(pl)] if const_expr(dpl == 2) else fx.Vector(pl)
            mc = live.select(stv[0], fx.Float32(NEG))
            ms.append(mc)
            ls.append(live.select(stv[1], fx.Float32(0.0)))
            vals = []
            for e in range_constexpr(dpl // 2):
                vals += [bf_lo(pv[e]), bf_hi(pv[e])]
            vs.append([live.select(v, fx.Float32(0.0)) for v in vals])
            m = fx.max(m, mc)
        stamp(c, 30)  # TMP-TL
    m_final = fx.max(m, sink)
    lsum = hw_exp2(sink - m_final)
    tot = [fx.Float32(0.0)] * dpl
    for cc in range_constexpr(nchunk):
        wgt = hw_exp2(ms[cc] - m_final)
        lsum = lsum + ls[cc] * wgt
        tot = [tot[e] + vs[cc][e] * wgt for e in range(dpl)]
    inv = fx.Float32(1.0) / lsum
    o = [bf16_round(tot[e] * inv) for e in range(dpl)]
    # inverse GPT-J RoPE of each pair: e' = e cos + o sin, o' = o cos - e sin
    y = []
    for i in range_constexpr(dpl // 2):
        e, od = o[2 * i], o[2 * i + 1]
        y += [e * cs[i] + od * sn[i], od * cs[i] - e * sn[i]]
    # bf16, then MXFP8 of each 32 (32 / dpl lanes), as tagged words: wo_a polls the
    # rows themselves (ROCm/ATOM's XO), no flag behind a store wait
    yb = [bf16_round(v) for v in y]
    amax = abs(yb[0])
    for e in range_constexpr(1, dpl):
        amax = fx.max(amax, abs(yb[e]))
    code = mx_code(butterfly(amax, tuple(1 << i for i in range((32 // dpl).bit_length() - 1)), fx.max))
    mul = mx_mul(code)
    q = [clamp_fp8(v * mul) for v in yb]
    at = t * d.q_rows + h * HEAD_DIM + d0
    if const_expr(dpl == 8):
        c["mb"].put_words(c["xo8"], at // 4, [fp8_pack4(*q[:4]), fp8_pack4(*q[4:])])
    elif const_expr(dpl == 4):
        c["mb"].put_words(c["xo8"], at // 4, [fp8_pack4(*q)])
    else:
        # a word of four codes from two lanes: the even lane puts it
        nq = [xshfl(v, 1) for v in q]
        if lane % 2 == 0:
            c["mb"].put_words(c["xo8"], at // 4, [fp8_pack4(q[0], q[1], nq[0], nq[1])])
    if lane % (32 // dpl) == 0:
        c["mb"].put(c["xo8s"], at // 32, code)
    stamp(c, 31)  # TMP-TL


# ---------------------------------------------------------------- wo_a / wo_b


@flyc.jit
def stage_woa(c, task, acc, t0, n):
    """Rows 32 task .. of wo_a from the split-K partials in RED (``acc``: this
    wave's, stored first; None: ``gemv_mfmas`` stored them) -> bf16 -> vLLM's
    MXFP8 of the 32 -> X8B / X8BS mailboxes, wo_b's input."""
    tid, red, d, lane = c["tid"], c["red"], c["d"], c["lane"]
    split = WOA_SPLIT_K
    if const_expr(acc is not None):
        fx.ptr_store(acc, red + (c["wave"] * 64 + lane) * 4)
    gpu.barrier()
    mine = tid < WOA_ROWS * n
    tl = fx.min(tid // WOA_ROWS, n - 1)
    t = plus(t0, tl)
    row = tid % WOA_ROWS
    tile = row // ROWS
    y = bf16_round(
        row_sum(red, row % ROWS, tl, [tile * split + w for w in range(split)])
    )
    amax = butterfly(abs(y), (1, 2, 4, 8, 16), fx.max)
    code = mx_code(amax)
    q = clamp_fp8(y * mx_mul(code))
    w = fp8_pack4(
        q,
        *[
            lane_gather(q.bitcast(fx.Int32), fx.min(lane + k, 63)).bitcast(fx.Float32)
            for k in (1, 2, 3)
        ],
    )
    # tagged words: wo_b polls the rows themselves, no flag behind a store wait
    if mine & (row % 4 == 0):
        c["mb"].put_words(c["x8b"], t * (d.o_rows // 4) + (task * WOA_ROWS + row) // 4, [w])
    if mine & (row == 0):
        c["mb"].put(c["x8bs"], t * (d.o_rows // 32) + task, code)
    gpu.barrier()


def wob_loads(c, task, pred=None):
    a = c["args"]
    return gemv_loads(
        c,
        a["wob"],
        a["wob_s"],
        c["d"].o_rows,
        task * ROWS,
        pred=pred,
        shuffled=c["shuffled"],
    )


def _wob_store(a, t, col, v0, v1):
    word = (
        fx.Vector.from_elements([v0, v1], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
    )
    bo.buffer_store(word, rsrc(a["out"]), (t * a["out_stride"] + col) // 2)


@flyc.jit
def stage_wob(c, task, ops, task2, ops2, has2, t0, n, mark=False):
    """Rows 16 task .. (and 16 task2 .., ``has2``) of wo_b -> bf16 -> out, or
    (``c["wob_out"]``, the mono layer) the caller's hook with each bf16 pair."""
    tid, red = c["tid"], c["red"]
    o_rows = c["d"].o_rows
    a = c["args"]
    gemv_mfmas(c, o_rows, c["xl"], c["xsl"], red, ops, rows=n)
    gemv_mfmas(c, o_rows, c["xl"], c["xsl"], red + RED, ops2, rows=n)
    gpu.barrier()
    if const_expr(mark):
        stamp(c, 15)
    per = ROWS * n // 2  # bf16 pairs a task
    k = tid // per
    emit = c.get("wob_out") or (lambda t, col, v0, v1: _wob_store(a, t, col, v0, v1))
    if (tid < 2 * per) & ((k == 0) | has2):
        u = tid % per
        rp = u % (ROWS // 2)
        tl = u // (ROWS // 2)
        t = plus(t0, tl)
        rk = red + k * RED
        col = (k == 0).select(task, task2) * ROWS + 2 * rp
        v0 = row_sum(rk, 2 * rp, tl)
        v1 = row_sum(rk, 2 * rp + 1, tl)
        emit(t, col, v0, v1)
    gpu.barrier()


# ---------------------------------------------------------------- kernel


def woa_units(s: int, d: Dims) -> int:
    """wo_a's units: past one token tile, a (task, tile) each where they fit the
    CTAs, else a task each.

    ROCm/ATOM's tile tasks: a task's tiles in series on one CTA would leave most
    CTAs idle through wo_a, and a tile's reread of its task's weights hits L2."""
    nt = len(token_tiles(s))
    return d.woa_tasks * nt if nt > 1 and d.woa_tasks * nt <= BLOCKS else d.woa_tasks


def attn_xcd(key):
    """(slots a token, tokens an XCD) where a token's split and combine units fit
    one XCD's CTAs (token t's on XCD t % XCDS, slot j its CTA XCDS j + t % XCDS
    past the tokens of lower rounds), else None (``run_back``). Saves ~0.7 us a
    layer at 6 tokens over spreading the units (ROCm/ATOM's row items). The
    hand-offs stay device scope: an SC0 store or poll is not ordered past the
    CU's L1 (stale polls, torn partials)."""
    s, d = key.tokens, Dims(key.tp)
    slots = cdiv(KEYS, chunk_keys(d, s)) + d.heads // COMB_HEADS
    per = cdiv(s, XCDS)
    return (slots, per) if slots * per * XCDS <= BLOCKS else None


def back_plan(key):
    """(nchunk, n_split, n_comb, COMB0, WOA0, WOB0, early_wob) of a build."""
    s, d = key.tokens, Dims(key.tp)
    ck = chunk_keys(d, s)
    nchunk = cdiv(KEYS, ck)
    n_split = s * nchunk
    n_comb = s * (d.heads // COMB_HEADS)
    COMB0 = n_split % BLOCKS
    assert d.woa_tasks <= BLOCKS
    assert BLOCKS < d.wob_tasks <= 2 * BLOCKS
    # GEMV units past the attention units, so CTAs without attention load weights first
    xcd = attn_xcd(key)
    if xcd is not None:
        WOA0 = xcd[0] * xcd[1] * XCDS % BLOCKS
        WOB0 = (WOA0 + woa_units(s, d)) % BLOCKS
        early_wob = xcd[0] * xcd[1] * XCDS + woa_units(s, d) <= BLOCKS
        return nchunk, n_split, n_comb, COMB0, WOA0, WOB0, early_wob
    WOA0 = (n_split + n_comb) % BLOCKS
    WOB0 = (WOA0 + woa_units(s, d)) % BLOCKS
    # loads complete in issue order, so wo_b's weights go early only if wo_a CTAs do no attention
    early_wob = n_split + n_comb + woa_units(s, d) <= BLOCKS
    return nchunk, n_split, n_comb, COMB0, WOA0, WOB0, early_wob


def back_lds_members(s: int, d: Dims) -> dict:
    """K2's attention LDS structs: the split stage's and the GEMVs' (a union's
    members: one at a time)."""
    rows = tile_rows(s)
    ck = chunk_keys(d, s)

    @fx.struct
    class SplitLds:
        q: fx.Array[fx.Int32, d.heads * Q_ROW, 16]
        raw: fx.Array[fx.Int32, ck * REC // 4, 16]
        p: fx.Array[fx.Int32, d.heads * p_row(d, s), 16]
        st: fx.Array[fx.Float32, 2 * d.heads * key_tiles(d, s), 16]

    @fx.struct
    class GemvLds:
        red: fx.Array[fx.Float32, 2 * RED, 16]
        xl: fx.Array[fx.Int32, rows * lds_row(d.group_k // 4), 16]
        xsl: fx.Array[fx.Int32, rows * lds_row(d.group_k // 32), 16]

    return {"split": SplitLds, "gemv": GemvLds}


def back_lds(s: int, d: Dims):
    """K2's attention LDS: the union of ``back_lds_members``."""
    m = back_lds_members(s, d)
    SplitLds, GemvLds = m["split"], m["gemv"]

    @fx.union
    class BackLds:
        split: SplitLds  # type: ignore[valid-type]
        gemv: GemvLds  # type: ignore[valid-type]

    return BackLds


def back_context(key, lds, args: dict, scratch, tag, layout: dict, copies=None) -> dict:
    """The attention back's context: LDS views (``lds``: an allocated
    ``back_lds``, or a dict of the members' views), mailbox (tag ``tag``),
    scratch regions, arguments by name."""
    s, d = key.tokens, Dims(key.tp)
    tid = fx.thread_idx.x
    if isinstance(lds, dict):
        spl, gml = lds["split"], lds["gemv"]
    else:
        spl, gml = lds.split.peek(), lds.gemv.peek()
    c = {
        "S": s,
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": gml.red.ptr,
        "xl": gml.xl.ptr,
        "xsl": gml.xsl.ptr,
        "d": d,
        "ratio": key.ratio,
        "shuffled": key.shuffled,
        "mb": Mailbox(tag),
        "nchunk": back_plan(key)[0],
        "sl": {"q": spl.q.ptr, "raw": spl.raw.ptr, "p": spl.p.ptr, "st": spl.st.ptr},
        "args": args,
    }
    for region, (off, _) in layout.items():
        at = scratch + fx.Int64(off)
        c[region] = Dual(at, copies[region]) if copies and region in copies else at
    return c


@flyc.jit
def run_back(c, key, bid, mid=None):
    """The attention back's stages on this CTA: split, combine, wo_a, wo_b.
    ``mid``: called past the combine, its wo_b weights issued."""
    s = key.tokens
    dd = Dims(key.tp)
    # plain ints: a Python object read inside traced control flow is carried
    woa_tasks, groups, group_k = dd.woa_tasks, dd.groups, dd.group_k
    q_rows, o_rows, wob_tasks = dd.q_rows, dd.o_rows, dd.wob_tasks
    a = c["args"]
    tiles = token_tiles(s)
    _, n_split, n_comb, COMB0, WOA0, WOB0, early_wob = back_plan(key)
    stamp(c, 0)
    xcd = attn_xcd(key)
    if const_expr(xcd is not None):
        # token t's units on XCD t % XCDS: slot j of CTA XCDS j + x, round j // slots
        # (a stage in a one-trip loop, as in the spread placement's below)
        slots, nchunk = xcd[0], n_split // s
        xj = bid // XCDS
        xt = (xj // slots) * XCDS + bid % XCDS
        xs = xj % slots
        on = xt < s
        su = (on & (xs < nchunk)).select(xt * nchunk + xs, fx.Int32(n_split))
        for unit in range(su, fx.min(su + 1, n_split), 1):
            stage_split(c, unit)
        stamp(c, 1)
        cu = (on & (xs >= nchunk)).select(
            xt * (slots - nchunk) + xs - nchunk, fx.Int32(n_comb)
        )
        for unit in range(cu, fx.min(cu + 1, n_comb), 1):
            stage_combine(c, unit)
    else:
        for unit in range(first_task(bid, 0), n_split, BLOCKS):
            stage_split(c, unit)
        stamp(c, 1)
        for unit in range(first_task(bid, COMB0), n_comb, BLOCKS):
            stage_combine(c, unit)
    gpu.barrier()
    stamp(c, 2)
    if const_expr(c.get("ka") is not None):
        # the GEMVs' weights read from the kernarg segment here: none held through the attention
        _kg = vars(c["ka"]("woa", "woa_s", "wob", "wob_s"))  # TMP-TL
        c["args"] = c["args"] | _kg
        stamp_dep(c, 56, list(_kg.values()))  # TMP-TL
        a = c["args"]
    # the GEMV weights right after the attention work: the wo_a unit's (if any), then wo_b's
    nt = len(tiles)
    units = woa_units(s, dd)
    woa_spread = units > woa_tasks
    woa_unit = first_task(bid, WOA0)
    has_woa = woa_unit < units
    woa_t = fx.min(woa_unit % woa_tasks, woa_tasks - 1)
    ops = gemv_loads(
        c,
        a["woa"],
        a["woa_s"],
        group_k,
        woa_t * WOA_ROWS,
        WOA_SPLIT_K,
        tiled=True,
        pred=has_woa,
    )
    wob_unit = first_task(bid, WOB0)
    if const_expr(nt == 1):
        # one or two wo_b tasks a CTA, every one on the step's rows
        wob_tile = 0
        wob_ts = [wob_unit, wob_unit + BLOCKS]
    else:
        # a tile a CTA (ROCm/ATOM's tile tasks): rows read once, every task's weights in flight
        wob_tile = wob_unit % nt
        per_tile = (BLOCKS - wob_tile + nt - 1) // nt
        most = -(-wob_tasks // (BLOCKS // nt))
        wob_ts = [wob_unit // nt + k * per_tile for k in range(most)]

    def wob_weights():
        # one tile: the first task is every CTA's (BLOCKS < wob_tasks), unmasked
        return [
            wob_loads(c, t)
            if nt == 1 and k == 0
            else wob_loads(c, fx.min(t, wob_tasks - 1), pred=t < wob_tasks)
            for k, t in enumerate(wob_ts)
        ]

    if const_expr(early_wob):
        wops = wob_weights()
    if const_expr(mid is not None):
        # the fused layer's FFN seam inputs, polled under the weights in flight
        mid()
    if const_expr(c.get("tl") is not None):
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
    stamp(c, 8)

    def woa_tile(ti, n_tokens):
        # wo_a on token tile ``ti``: its group's MXFP8 XO rows polled (the data its own flag)
        t0, n = tiles[ti]
        grp = woa_t // (woa_tasks // groups)
        rows = rows_polls(
            c,
            c["xo8"],
            c["xo8s"],
            group_k // 4,
            group_k // 32,
            t0,
            n,
            sentinel=True,
            strides=(q_rows // 4, q_rows // 32),
            offs=(grp * (group_k // 4), grp * (group_k // 32)),
        )
        stamp(c, 9)
        rows_store(c, rows, group_k // 4, group_k // 32, c["xl"], c["xsl"], n)
        gemv_mfmas(
            c,
            group_k,
            c["xl"],
            c["xsl"],
            c["red"],
            ops,
            split=WOA_SPLIT_K,
            tiled=True,
            rows=n,
        )
        stage_woa(c, woa_t, None, t0, n)

    if has_woa:
        if const_expr(woa_spread):
            # this unit's tile of its task
            for ti in range_constexpr(nt):
                if woa_unit // woa_tasks == ti:
                    woa_tile(ti, tiles[ti][1])
            stamp(c, 10)
        else:
            # every token tile in turn, the first waiting on every row's flags
            for ti in range_constexpr(nt):
                woa_tile(ti, s if ti == 0 else 0)
            stamp(c, 10)
    stamp(c, 3)
    if const_expr(not early_wob):
        wops = wob_weights()
    stamp(c, 11)

    def wob_tile_run(ti):
        # every wo_b task of this CTA on token tile ``ti``, two at a time
        t0, n = tiles[ti]
        rows = rows_polls(
            c, c["x8b"], c["x8bs"], o_rows // 4, o_rows // 32, t0, n, sentinel=True
        )
        stamp(c, 12)
        rows_store(
            c,
            rows,
            o_rows // 4,
            o_rows // 32,
            c["xl"],
            c["xsl"],
            n,
        )
        stamp(c, 14)
        for k in range_constexpr(0, len(wob_ts), 2):
            k2 = min(k + 1, len(wob_ts) - 1)
            # an odd last task runs alone: its pair is itself, masked off
            has2 = wob_ts[k2] < (wob_tasks if k2 > k else 0)
            run = (
                c,
                wob_ts[k],
                wops[k],
                fx.min(wob_ts[k2], wob_tasks - 1),
                wops[k2],
                has2,
                t0,
                n,
            )
            if const_expr(nt == 1 and k == 0):
                stage_wob(*run, mark=True)
            else:
                if wob_ts[k] < wob_tasks:
                    stage_wob(*run, mark=k == 0)
        stamp(c, 13)

    for ti in range_constexpr(nt):
        if wob_tile == ti:
            wob_tile_run(ti)
    stamp(c, 4)
