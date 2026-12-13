# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run wqkv_a, the q / kv norms, RoPE, the V4 KV store and wq_b (K1's attention front)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from aklr.plugins.sglang.monokernels.common.epoch import gstore
from aklr.plugins.sglang.monokernels.common.mx import clamp_fp8
from aklr.plugins.sglang.monokernels.common.ops import (
    bf16_round,
    butterfly,
    fp8_pack4,
    fresh,
    hw_rsq,
    row_sum,
    rsrc,
    xshfl,
)
from aklr.plugins.sglang.monokernels.common.plan import first_task
from aklr.plugins.sglang.monokernels.common.stamps import stamp
from aklr.plugins.sglang.monokernels.common.stamps import stamp_dep  # TMP-TL
import os as _os  # TMP-XV

X8V = int(_os.environ.get("SGLANG_AMD_MONO_X8V", "2"))  # TMP-XV
QSENT = int(_os.environ.get("SGLANG_AMD_MONO_QSENT", "1"))  # TMP-QSENT
# the fused layer's split CTAs from this one (0: K2's placement), wq_b off them  # TMP-FATT
FATT = int(_os.environ.get("SGLANG_AMD_MONO_FATT", "16"))
# TMP-WQBL: the fused index layer's wq_b (and its gate) past the scoring, not before it:
# ``run_front`` leaves it as ``c["wqb_late"]`` (1: its weights loaded then; 2: held)
WQBL = int(_os.environ.get("SGLANG_AMD_MONO_WQBL", "1"))
# TMP-IQE: the index query's weights issued ahead of ``before_wqb`` (the head weights' CTAs
# 112 .. 127 otherwise issue them past their head, the q rows' poll waiting behind them)
IQE = int(_os.environ.get("SGLANG_AMD_MONO_IQE", "0"))
from aklr.plugins.sglang.monokernels.common.sync import preg
from aklr.plugins.sglang.monokernels.deepseek_v41.gfx950.stages.gemv import (
    ld_f32,
    lds_row,
    plus,
    poll_copy,
    tile_rows,
    token_tiles,
)
from aklr.plugins.sglang.monokernels.deepseek_v41.gfx950.token_par import (
    KG_WORDS,
    QX_GROUPS,
    chunk_pairs,
    half_pair,
)

from . import index_query
from .device import (
    BLOCKS,
    CM_DEV,
    KV_ROW,
    THREADS,
    WAVES,
    XCDS,
    Dual,
    Mailbox,
    ceil_exp,
    div_rn,
    fma,
    ld_i32,
    mx_code,
    mx_mul,
)
from .gemv import (
    RED,
    chain_loads,
    chain_mfmas,
    chain_slots,
    chain_store,
    chain_sum,
    gemv_loads,
    gemv_mfmas,
    rows_loads,
    rows_polls,
    rows_store,
)
from .plan import (
    DATA,
    EPS,
    HALF,
    HEAD_DIM,
    HIDDEN,
    KEYS,
    KV_DIM,
    NOPE,
    Q_RANK,
    QKV_ROWS,
    ROPE,
    ROWS,
    TOPK,
    WINDOW,
    WQKV_KPARTS,
    WQKV_TASKS,
    Dims,
    front_scratch,
    wqkv_order,
    wqkv_split,
)

X_WORDS = HIDDEN // 4
X_GROUPS = HIDDEN // 32
QX_WORDS = Q_RANK // 4
KSTEPS = HIDDEN // 128 // WQKV_KPARTS  # an X8 K half's 128-steps
KWORDS = KSTEPS * 32
KGROUPS = KSTEPS * 4


class FrontBuild(msgspec.Struct, frozen=True):
    tokens: int
    tp: int
    kt: bool = False  # also write K2's key table
    # a row's window index slots: the window, plus the block's keys for the DSpark draft
    swa_width: int = WINDOW
    shuffled: bool = False  # wqkv and wq_b in aiter's (16, 16) preshuffle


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


# ---------------------------------------------------------------- kt


@flyc.jit
def stage_kt(c, t, topk_val=None):
    """Token t's keys for K2: ``KT[t][k] = slot | 1 << 31`` for its top-k compressed
    rows (k < ntopk), its window slots for k in [ntopk, kv_len), -1 past them or
    for an invalid slot; KLEN[t] = kv_len (0 for a pad row), KLEN[S + t] = ntopk.
    ``dev``: device scope, for a table the same launch reads (K2's). ``topk_val``
    (aklr): thread k's top-k entry, selected in this launch, in place of ``topk``'s."""
    tid = c["tid"]
    a = c["args"]
    cm = CM_DEV if const_expr(c.get("dev", False)) else 0
    sw = c.get("swa_width", WINDOW)
    live = ld_i32(a["slot"], a["slot_words"] * t) >= 0
    nswa = live.select(fx.min(ld_i32(a["swa_lens"], t), fx.Int32(sw)), fx.Int32(0))
    ntopk = live.select(fx.min(ld_i32(a["topk_lens"], t), fx.Int32(TOPK)), fx.Int32(0))
    kv_len = ntopk + nswa
    for i in range_constexpr((KEYS + THREADS - 1) // THREADS):
        k = fresh(tid) + THREADS * i
        sidx = fx.min(fx.max(k - ntopk, 0), sw - 1)
        s_slot = ld_i32(a["swa_idx"], t * sw + sidx)
        val = ((k < kv_len) & (s_slot >= 0)).select(s_slot, fx.Int32(-1))
        if const_expr(topk_val is None):
            local = ld_i32(a["topk"], t * TOPK + fx.min(k, TOPK - 1))
        else:
            assert TOPK == THREADS
            local = topk_val if i == 0 else fx.Int32(-1)
        c_val = (local >= 0).select(local | fx.Int32(-2147483648), fx.Int32(-1))
        val = (k < ntopk).select(c_val, val)
        if k < KEYS:
            bo.buffer_store(val, rsrc(a["kt"]), t * KEYS + k, cache_modifier=cm)
    if tid == 0:
        bo.buffer_store(kv_len, rsrc(a["klen"]), t, cache_modifier=cm)
        bo.buffer_store(ntopk, rsrc(a["klen"]), c["S"] + t, cache_modifier=cm)


# ---------------------------------------------------------------- wqkv_a


def stage_wqkv(c, ops, slots, n, halves):
    """Run the wqkv chains against a token tile of n rows."""
    accs = chain_mfmas(c, c["xl"], c["xsl"], ops, n, HIDDEN // 128, slots, halves)
    gpu.barrier()
    return accs


@flyc.jit
def wqkv_publish(c, task, accs, slots, order, t0, n, live, part=None, s=0):
    """Sum wqkv rows 16 task .. for tokens t0 .. t0 + n in SGLang's order into fp32 QKVP.
    Split (``part``): part 0 sums the first half of ``order`` into QKVP's second region
    (``s`` rows on), part 1 the rest onto that sum."""
    tid, red = c["tid"], c["red"]
    chain_store(c, red, accs, slots)
    gpu.barrier()
    if (tid < ROWS * n) & live:
        r = tid % ROWS
        tl = tid // ROWS
        at = plus(t0, tl) * QKV_ROWS + task * ROWS + r
        if const_expr(part is None):
            c["mb"].put(c["qkvp"], at, chain_sum(red, r, tl, order))
        else:
            h, mid = len(order) // 2, s * QKV_ROWS + at
            if part == 0:
                c["mb"].put(c["qkvp"], mid, chain_sum(red, r, tl, order[:h]))
            else:
                tot = c["mb"].poll([(c["qkvp"], mid, 1)])[0][0].bitcast(fx.Float32)
                c["mb"].put(c["qkvp"], at, chain_sum(red, r, tl, order[h:], tot))
    gpu.barrier()


# ``MonoBuild.sx8``: the rows one poll of ``sx8_rows`` takes at most (a thread's
# pairs of a wider tile at once do not fit the VGPRs, as ROCm/ATOM's SLICE_X8_POLL_ROWS)
SX8_POLL_ROWS = 12


@flyc.jit
def _store_if(live, v, at):
    if live:
        fx.ptr_store(v, at)


def sx8_rows(c, t0, n):
    """``MonoBuild.sx8``: tokens t0 .. t0 + n's X8 rows, the slices' tagged words and
    codes (X8P / X8SP), polled until current (the words are their own flags) into
    LDS ``xl`` / ``xsl`` (``x_store``'s layout)."""
    for r0 in range(0, n, SX8_POLL_ROWS):
        _sx8_poll(c, t0, n, r0, min(SX8_POLL_ROWS, n - r0))
    gpu.barrier()


def _sx8_poll(c, t0, n, r0, rows):
    tid = c["tid"]
    parts = []
    for base, width, dst, lrow in (
        (c["x8p"], X_WORDS, c["xl"], lds_row(X_WORDS)),
        (c["x8sp"], X_GROUPS, c["xsl"], lds_row(X_GROUPS)),
    ):
        # two words a spec (16 B of pairs), every thread's specs in one batch
        nq = rows * width // 2
        for i in range(-(-nq // THREADS)):
            e = tid + THREADS * i
            ec = fx.min(e, nq - 1)
            r, w = r0 + ec // (width // 2), ec % (width // 2) * 2
            parts.append((base, (t0 + r) * width + w, e < nq, dst + (r * lrow + w)))
    # aklr shard (``layer.MonoBuild.shard_a``): every rank's slices' words, in the peer buffer
    mb = c.get("sx8_mb", c["mb"])
    stamp(c, 92)  # TMP-TL
    got = mb.poll([(b, at, 2) for b, at, _, _ in parts], batch=len(parts))
    stamp(c, 60)  # TMP-TL
    for (_, _, live, at), words in zip(parts, got):
        _store_if(live, fx.Vector.from_elements(words, fx.Int32), at)


# ---------------------------------------------------------------- q / kv norms


@flyc.jit
def stage_qkv(c, t, which=3):
    """Token t: q_norm to QX8, and kv_norm + RoPE to the fp8_ds_mla record at its slot
    (``which``: 1 q_norm only, 2 kv_norm only, 3 both)."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    a = c["args"]
    do_q, do_kv = (which & 1) != 0, (which & 2) != 0
    # the fused layer: the record to KVROW too, behind a KVRDY flag, for the attention
    kvrow = c.get("kvrow")
    tt = fx.min(tid, 255)
    mine = tid < 256
    qc = [fx.min(tt * 8 + j, Q_RANK - 1) for j in range(8)]
    # independent loads first: they overlap the partials' wait
    qw = [c["ldbf"](a["qn_w"], qc[j]) for j in range(8)] if do_q else []
    kw = [c["ldbf"](a["kvn_w"], tt * 2 + j) for j in range(2)] if do_kv else []
    # token parallel: t is this rank's row, tg the step's
    tok_par = c.get("tok_par", False)
    tg = plus(c["t0"], t) if const_expr(tok_par) else t
    if const_expr(do_kv):
        pos = ld_i32(a["pos"], 2 * tg)
        slot = ld_i32(a["slot"], a["slot_words"] * tg)
        jr = tt - NOPE // 2
        is_rope = jr >= 0
        jj = fx.max(jr, 0)
        cs = is_rope.select(ld_f32(a["cos_sin"], pos * ROPE + jj), fx.Float32(1.0))
        sn = is_rope.select(
            ld_f32(a["cos_sin"], pos * ROPE + HALF + jj), fx.Float32(0.0)
        )
    specs = [(c["qkvp"], t * QKV_ROWS + qc[j], 1) for j in range(8)] if do_q else []
    if const_expr(do_kv):
        specs += [(c["qkvp"], t * QKV_ROWS + Q_RANK + tt * 2 + j, 1) for j in range(2)]
    got = c["mb"].poll(specs)
    stamp(c, 67)  # TMP-TL
    vals = [bf16_round(g[0].bitcast(fx.Float32)) for g in got]
    if const_expr(do_q):
        xq = [((tt * 8 + j) < Q_RANK).select(vals[j], fx.Float32(0.0)) for j in range(8)]
        ssq = xq[0] * xq[0]
        for j in range_constexpr(1, 8):
            ssq = ssq + xq[j] * xq[j]
        ssq = butterfly(ssq, (32, 16, 8, 4, 2, 1))
        if (lane == 0) & mine:
            fx.ptr_store(ssq, red + wave)
    if const_expr(do_kv):
        xk = vals[-2:]
        # kv's sum of squares in the order of SGLang's K store (fused_k_norm_rope_flashmla, gfx950)
        ssk = butterfly(fma(xk[0], xk[0], xk[1] * xk[1]), (16, 8, 4, 2, 1))
        if (lane % 32 == 0) & mine:
            fx.ptr_store(ssk, red + 16 + tt // 32)
    gpu.barrier()
    if const_expr(do_q):
        tq = (fx.ptr_load(red + 0) + fx.ptr_load(red + 1)) + (
            fx.ptr_load(red + 2) + fx.ptr_load(red + 3)
        )
        rq = hw_rsq(
            div_rn(tq, fx.Float32(float(Q_RANK)), fx.Float32(1.0 / Q_RANK))
            + fx.Float32(EPS)
        )
        stage_q_out(c, t, tg, tt, mine, xq, qw, rq)
    if const_expr(do_kv):
        pk = [fx.ptr_load(red + 16 + w) for w in range(8)]
        tk = ((pk[0] + pk[4]) + (pk[2] + pk[6])) + ((pk[1] + pk[5]) + (pk[3] + pk[7]))
        rk = hw_rsq(
            div_rn(tk, fx.Float32(float(KV_DIM)), fx.Float32(1.0 / KV_DIM))
            + fx.Float32(EPS)
        )
        stage_kv_out(c, t, tg, tt, mine, xk, kw, rk, is_rope, cs, sn, slot, kvrow)
    stamp(c, 68)  # TMP-TL


@flyc.jit
def stage_q_out(c, t, tg, tt, mine, xq, qw, rq):
    """``stage_qkv``'s q: the normed row's MXFP8 to QX8 (and an index source's qr)."""
    a = c["args"]
    tok_par = c.get("tok_par", False)
    # q: bf16 normed row, then vLLM's MXFP8 (a 32-group = 4 threads)
    ys = [bf16_round((xq[j] * rq) * qw[j]) for j in range(8)]
    amax = abs(ys[0])
    for y in ys[1:]:
        amax = fx.max(amax, abs(y))
    code = mx_code(butterfly(amax, (1, 2), fx.max))
    mul = mx_mul(code)
    if mine & (tt * 8 < Q_RANK):
        w0 = fp8_pack4(*[clamp_fp8(ys[i] * mul) for i in range(4)])
        w1 = fp8_pack4(*[clamp_fp8(ys[4 + i] * mul) for i in range(4)])
        if const_expr(tok_par):
            # to every rank's QG / QGS, at the step's row: wq_b reads every row's
            for p in range_constexpr(c["d"].tp):
                words_dst, codes_dst = c["q_dsts"][p]
                c["mb"].put_words(words_dst, tg * QX_WORDS + 2 * tt, [w0, w1])
                if tt % 4 == 0:
                    c["mb"].put(codes_dst, tg * QX_GROUPS + tt // 4, code)
        else:
            # tagged words: wq_b polls the rows themselves, no flag behind a store wait
            c["mb"].put_words(c["qx8"], t * QX_WORDS + 2 * tt, [w0, w1])
            if tt % 4 == 0:
                c["mb"].put(c["qx8s"], t * (Q_RANK // 32) + tt // 4, code)
    if const_expr(c.get("index", False)):  # noqa: SIM102
        # the bf16 qr, SGLang's indexer's input (an index source's K1)
        if mine & (tt * 8 < Q_RANK):
            words = [
                fx.Vector.from_elements([ys[2 * i], ys[2 * i + 1]], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Int32)[0]
                for i in range(4)
            ]
            bo.buffer_store(
                fx.Vector.from_elements(words, fx.Int32),
                rsrc(a["qr_out"]),
                tg * (Q_RANK // 2) + 4 * tt,
            )
            if const_expr(tok_par):
                for p in range_constexpr(c["d"].tp):
                    if c["rank"] != p:
                        # two pairs a store: a store moves 16 B at most
                        for h in range_constexpr(2):
                            c["mb"].put_words(
                                c["qr_dsts"][p],
                                tg * (Q_RANK // 2) + half_pair(Q_RANK // 2, tt, h),
                                words[2 * h : 2 * h + 2],
                            )


@flyc.jit
def stage_kv_out(c, t, tg, tt, mine, xk, kw, rk, is_rope, cs, sn, slot, kvrow):
    """``stage_qkv``'s kv: kv_norm, RoPE and the fp8_ds_mla record at its slot."""
    red = c["red"]
    a = c["args"]
    tok_par = c.get("tok_par", False)
    # kv: this thread's pair (2 tt, 2 tt + 1), fp32 rounding as SGLang's V4 K store
    kn = [(xk[j] * rk) * kw[j] for j in range(2)]
    e0 = is_rope.select(fma(kn[0], cs, -(kn[1] * sn)), kn[0])
    e1 = is_rope.select(fma(kn[0], sn, kn[1] * cs), kn[1])
    # record quant of the nope dims: a 64-block = 32 threads (half a wave)
    amax = butterfly(fx.max(abs(e0), abs(e1)), (1, 2, 4, 8, 16), fx.max)
    rcode = ceil_exp(
        div_rn(
            fx.max(amax, fx.Float32(1e-4)), fx.Float32(448.0), fx.Float32(1.0 / 448.0)
        )
    )
    inv = mx_mul(rcode)
    q0 = clamp_fp8(e0 * inv)
    q1 = clamp_fp8(e1 * inv)
    n0 = xshfl(q0, 1)
    n1 = xshfl(q1, 1)
    word = fp8_pack4(q0, q1, n0, n1)
    rope_word = (
        fx.Vector.from_elements([e0, e1], fx.Float32)
        .to(fx.BFloat16)
        .bitcast(fx.Int32)[0]
    )
    blk = a["swa_block"]
    sblock = slot // blk
    soff = slot % blk
    base = a["swa"] + fx.Int64(sblock) * fx.Int64(a["swa_stride"])
    rec = base + fx.Int64(soff * DATA)
    if mine & (tt % 32 == 0) & (tt < NOPE // 2):
        fx.ptr_store(rcode.bitcast(fx.Float32), red + 8 + tt // 32)
    gpu.barrier()
    if mine & (slot >= 0):
        if tt < NOPE // 2:
            if tt % 2 == 0:
                gstore(rec + fx.Int64(2 * tt), word, words=1)
        else:
            gstore(rec + fx.Int64(NOPE + 4 * (tt - NOPE // 2)), rope_word, words=1)
        if tt == 0:
            sc = base + fx.Int64(blk * DATA + soff * 8)
            gstore(sc, fx.Vector.from_elements(record_scales(red), fx.Int32), words=2)
    if const_expr(kvrow is not None):
        # a pad row's too: the attention's new-key lanes read whatever row they match
        if mine:
            nope = tt < NOPE // 2
            w = nope.select(word, rope_word)
            at = nope.select(tt // 2, DATA // 4 - ROPE // 2 + (tt - NOPE // 2))
            if (tt % 2 == 0) | (tt >= NOPE // 2):
                bo.buffer_store(
                    w, rsrc(kvrow), t * KV_ROW + at, cache_modifier=CM_DEV
                )
            if tt == 0:
                bo.buffer_store(
                    fx.Vector.from_elements(record_scales(red), fx.Int32),
                    rsrc(kvrow),
                    t * KV_ROW + DATA // 4,
                    cache_modifier=CM_DEV,
                )
        publish(c, c["kvrdy"], t)
    if const_expr(tok_par):
        # the record to every other rank's KG (``record_from``), a pad row's too
        if mine:
            nope = tt < NOPE // 2
            w = nope.select(word, rope_word)
            at = nope.select(tt // 2, DATA // 4 - ROPE // 2 + (tt - NOPE // 2))
            for p in range_constexpr(c["d"].tp):
                if c["rank"] != p:
                    if (tt % 2 == 0) | (tt >= NOPE // 2):
                        c["mb"].put_words(c["kv_dsts"][p], tg * KG_WORDS + at, [w])
                    if tt == 0:
                        c["mb"].put_words(
                            c["kv_dsts"][p],
                            tg * KG_WORDS + DATA // 4,
                            record_scales(red),
                        )
        gpu.barrier()


def record_scales(red):
    """The record's two scale words, from the 7 codes ``stage_qkv`` put in ``red``."""
    sb = [fx.ptr_load(red + 8 + b).bitcast(fx.Int32) for b in range(7)]
    w0 = sb[0] | (sb[1] << 8) | (sb[2] << 16) | (sb[3] << 24)
    w1 = sb[4] | (sb[5] << 8) | (sb[6] << 16)
    return [w0, w1]


@flyc.jit
def record_from(c, kg, t):
    """Row t, another rank's: its window record from KG -> its slot (``stage_qkv``'s
    stores)."""
    tid = c["tid"]
    a = c["args"]
    if tid < KG_WORDS:
        (w,) = c["mb"].poll([(kg, t * KG_WORDS + tid, 1)])
        slot = ld_i32(a["slot"], a["slot_words"] * t)
        if slot >= 0:
            blk = a["swa_block"]
            soff = slot % blk
            base = a["swa"] + fx.Int64(slot // blk) * fx.Int64(a["swa_stride"])
            data = tid < DATA // 4
            off = data.select(
                soff * DATA + 4 * tid, blk * DATA + soff * 8 + 4 * (tid - DATA // 4)
            )
            gstore(base + fx.Int64(off), w[0], words=1)


@flyc.jit
def qr_from(c, qrg, t):
    """Row t, another rank's: its bf16 qr from QRG -> ``qr_out``."""
    tid = c["tid"]
    for k in range_constexpr(-(-(Q_RANK // 2) // THREADS)):
        q = tid + THREADS * k
        if q < Q_RANK // 2:
            (w,) = c["mb"].poll([(qrg, t * (Q_RANK // 2) + q, 1)])
            pair = chunk_pairs(Q_RANK // 2, q // 2) + q % 2
            bo.buffer_store(w[0], rsrc(c["args"]["qr_out"]), t * (Q_RANK // 2) + pair)


def token_par_context(c, own, t0, rank, bases, sym, pl):
    """Point the front at token parallel (``token_par``): its rows t0 .. t0 + own,
    the peers' gather regions it pushes to, and QG / QGS, where wq_b reads every
    row's q latent."""
    c |= {
        "tok_par": True,
        "own": own,
        "t0": t0,
        "rank": rank,
        "poll": c["mb"].poll,
        "q_dsts": [(preg(b, pl["qg"], "qg"), preg(b, pl["qgs"], "qgs")) for b in bases],
        "kv_dsts": [preg(b, pl["kg"], "kg") for b in bases],
        "qr_dsts": [preg(b, pl["qrg"], "qrg") for b in bases],
        "qg": preg(sym, pl["qg"], "qg"),
        "qgs": preg(sym, pl["qgs"], "qgs"),
    }


# ---------------------------------------------------------------- wq_b


def wqb_rope(c, task0, pos_t, n):
    """Return (cos, sin) of this thread's rope pair for ``stage_wqb``'s epilogue."""
    a = c["args"]
    rp = c["tid"] % (ROWS // 2)
    dim = (task0 * ROWS) % HEAD_DIM + 2 * rp
    jj = fx.max((dim - NOPE) >> 1, 0)
    return ld_f32(a["cos_sin"], pos_t * ROPE + jj), ld_f32(
        a["cos_sin"], pos_t * ROPE + HALF + jj
    )


def wqb_pos(c, t0, n):
    """Return this thread's token position for ``stage_wqb``'s epilogue."""
    per = ROWS * n // 2
    tl = fx.min((c["tid"] % per) // (ROWS // 2), n - 1)
    return ld_i32(c["args"]["pos"], 2 * (t0 + tl))


def fatt_region(fatt):
    """The fused layer's attention region (TMP-FATT): its split CTAs' span, XCDS a slot."""
    return XCDS * fatt[1]


def fatt_role(bid, fatt, s, r):
    """The fused layer's (TMP-FATT) role r (0: gate, 1: q norm, 2: kv norm): this CTA's
    token, else s. The roles on the attention region's CTAs past a slot's s split CTAs."""
    abase, nck = fatt
    per = XCDS - s
    assert per * nck >= 3 * s
    rb = (bid + (BLOCKS - abase % BLOCKS)) % BLOCKS
    idx = (rb // XCDS) * per + rb % XCDS - s
    if const_expr(abase % BLOCKS == 0):
        # the region from CTA 0: its first two slots' roles (on the slice CTAs that run
        # kv's wqkv tasks) the last ones -- kv norm's, which waits on those tasks, and the spare
        idx = (idx + per * (nck - 2)) % (per * nck)
    on = (rb < XCDS * nck) & (rb % XCDS >= s) & (idx >= r * s) & (idx < (r + 1) * s)
    return on.select(idx - r * s, fx.Int32(s))


@flyc.jit
def stage_wqb(c, task0, bops, t0, n, rope, extra=None):
    """Run the CTA's wq_b tasks: GEMV, bf16, GPT-J RoPE of dims 448.., store q.
    ``extra`` (task, rope, owned): bops' last is that task, not task0 + BLOCKS k,
    stored only where ``owned``."""
    tid, red, d = c["tid"], c["red"], c["d"]
    a = c["args"]
    # the fused layer: q as tagged pairs (QP), the attention polls the rows themselves
    qp = c.get("qp")
    nt = len(bops)
    for k in range_constexpr(nt):
        gemv_mfmas(c, Q_RANK, c["qxl"], c["qxsl"], red + k * RED, bops[k], rows=n)
    gpu.barrier()
    per = ROWS * n // 2  # bf16 pairs a task
    for p in range_constexpr(-(-nt * per // THREADS)):
        _wqb_epilogue(c, task0, t0, plus(p * THREADS, tid), nt, per, rope, extra, qp)
    gpu.barrier()


@flyc.jit
def _wqb_epilogue(c, task0, t0, idx, nt, per, rope, extra, qp):
    red, d = c["red"], c["d"]
    a = c["args"]
    live = fx.Int32(nt * per)
    if const_expr(extra is not None):
        # extra[2]: whether this CTA owns the extra task (else its masked zeros stay unstored)
        live = extra[2].select(live, fx.Int32((nt - 1) * per))
    if idx < live:
        k = idx // per
        u = idx % per
        rp = u % (ROWS // 2)
        tl = u // (ROWS // 2)
        t = plus(t0, tl)
        task = task0 + BLOCKS * k
        cs, sn = rope
        if const_expr(extra is not None):
            last = k == nt - 1
            task = last.select(extra[0], task)
            cs = last.select(extra[1][0], cs)
            sn = last.select(extra[1][1], sn)
        r0 = task * ROWS + 2 * rp
        rk = red + k * RED
        v0 = bf16_round(row_sum(rk, 2 * rp, tl))
        v1 = bf16_round(row_sum(rk, 2 * rp + 1, tl))
        is_rope = (task * ROWS) % HEAD_DIM + 2 * rp >= NOPE
        e0 = is_rope.select(v0 * cs - v1 * sn, v0)
        e1 = is_rope.select(v0 * sn + v1 * cs, v1)
        word = (
            fx.Vector.from_elements([e0, e1], fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int32)[0]
        )
        if const_expr(qp is None):
            bo.buffer_store(word, rsrc(a["q"]), (t * d.q_rows + r0) // 2)
        else:
            c["mb"].put_words(qp, (t * d.q_rows + r0) // 2, [word])


# ---------------------------------------------------------------- kernel


def front_lds(s: int, d: Dims):
    """K1's LDS (the attention front's stages)."""
    rows = tile_rows(s)
    wqb_per_cta = d.wqb_tasks // BLOCKS + (1 if X8V & 4 or FATT else 0)  # TMP-XV TMP-FATT

    @fx.struct
    class FrontLds:
        red: fx.Array[fx.Float32, wqb_per_cta * RED + 16, 16]
        qxl: fx.Array[fx.Int32, rows * lds_row(QX_WORDS), 16]
        qxsl: fx.Array[fx.Int32, rows * lds_row(Q_RANK // 32), 16]
        xl: fx.Array[fx.Int32, rows * lds_row(X_WORDS), 16]
        xsl: fx.Array[fx.Int32, rows * lds_row(X_GROUPS), 16]

    return FrontLds


def front_q_words(s: int, d: Dims) -> int:
    """TMP-WQBL: ``front_lds``'s words through qxsl (red, qxl, qxsl), each 16-byte aligned:
    a union member past them keeps q's rows for a late wq_b."""
    rows = tile_rows(s)
    wqb_per_cta = d.wqb_tasks // BLOCKS + (1 if X8V & 4 or FATT else 0)
    r4 = lambda n: -(-n // 4) * 4  # noqa: E731
    return (
        r4(wqb_per_cta * RED + 16)
        + r4(rows * lds_row(QX_WORDS))
        + r4(rows * lds_row(Q_RANK // 32))
    )


def front_context(key, lds, args: dict, scratch, tag, layout=None, copies=None) -> dict:
    """Return the front stages' context: LDS views, mailbox, scratch regions and
    arguments. ``copies``: the dual regions' copy word offsets (``layer.dual_copies``)."""
    s, d = key.tokens, Dims(key.tp)
    tid = fx.thread_idx.x
    c = {
        "S": s,
        "tid": tid,
        "bid": fx.block_idx.x,
        "lane": tid % 64,
        "wave": tid // 64,
        "red": lds.red.ptr,
        "xl": lds.xl.ptr,
        "xsl": lds.xsl.ptr,
        "qxl": lds.qxl.ptr,
        "qxsl": lds.qxsl.ptr,
        "mb": Mailbox(tag),
        "d": d,
        "swa_width": key.swa_width,
        "shuffled": key.shuffled,
        "ldbf": lambda ptr, i: fx.Float32(
            fx.BFloat16(bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.bf16))
        ),
        "args": args,
    }
    for region, (off, _) in (layout or front_scratch(s, d)).items():
        at = scratch + fx.Int64(off)
        c[region] = Dual(at, copies[region]) if copies and region in copies else at
    return c


@flyc.jit
def run_front(
    c,
    key,
    bid,
    x8_given=False,
    before_wqkv=None,
    after_wqkv=None,
    before_wqb=None,
    qkv_first=0,
    after_wqb=None,
    prefetch=None,
    sx8=None,
    iq_first=False,
):
    """Run the front's stages on this CTA; the seam publishes X8 before them.
    ``qkv_first``: the first CTA of the q / kv norms; ``after_wqb``: work past
    wq_b and the index query's tiles, before the index quant; ``prefetch(seen)``:
    loads to issue behind the wqkv's weights (``seen`` None), then behind its X8
    rows (which return first; ``seen``: whether this CTA saw every row's XRDY).
    ``sx8`` (``layer.SX8``, ``MonoBuild.sx8``): the slices put X8P / X8SP themselves,
    the wqkv CTAs poll those rows; the q and kv norms on CTAs of their own.
    ``iq_first`` (aklr, the fused index layer, ROCm/ATOM's wqb_late): the index query and
    its quant before wq_b, whose output the layer's attention reads past its top-k."""
    s = key.tokens
    # the wqkv GEMV takes all of K from X8, which the seam publishes
    assert x8_given
    wqb_tasks = Dims(key.tp).wqb_tasks
    a = c["args"]
    tiles = token_tiles(s)
    # wqkv_a and qkv on this rank's rows (token parallel), wq_b on the step's
    own = c.get("own", s)
    wtiles = token_tiles(own)
    wqb_per_cta = wqb_tasks // BLOCKS
    assert wqb_tasks % BLOCKS == 0
    n_wqkv = WQKV_TASKS  # a row tile a CTA, all of K in SGLang's order
    QKV0 = qkv_first
    WQB0 = 0
    waves, halves, order = wqkv_order(s)
    # a row tile's chains on two CTAs (``wqkv_split``): half its weights each land sooner
    split = sx8 is None and len(wtiles) == 1 and wqkv_split(s, own)
    assert sx8 is None or len(wtiles) == 1
    chains = waves // 2 if split else waves
    dead = -(-chains // WAVES) * WAVES - chains
    # the chains' partials, and a dead wave's, fit ``red``
    assert (waves + dead) * 64 * 4 <= wqb_per_cta * RED

    # loads complete in issue order: each CTA issues its latency-critical loads first
    wqb_task = first_task(bid, WQB0)
    if const_expr(len(wtiles) == 1):
        units = 2 * n_wqkv if split else n_wqkv
        wqkv_unit = first_task(bid, 0 if sx8 is None else sx8["W0"])
        has_wqkv = wqkv_unit < units
        unit = fx.min(wqkv_unit, units - 1)
        task, part = unit % n_wqkv, unit // n_wqkv
        # split: the key table past the norms', gates' and qkv's CTAs (``build_mono_k1``)
        kt_from = (QKV0 + own if split else n_wqkv) if sx8 is None else sx8["KT0"]
        kt_step = BLOCKS - kt_from
    else:
        # a row tile's token tiles on CTAs task, task + n_wqkv, .. (ROCm/ATOM), not one in turn
        task = bid % n_wqkv
        group = bid // n_wqkv
        ctas = (BLOCKS - 1 - task) // n_wqkv + 1
        has_wqkv = group < fx.min(ctas, len(wtiles))
        # the key table on the CTAs without a tile, else past the first round
        kt_from = n_wqkv * len(wtiles) if n_wqkv * len(wtiles) < BLOCKS else n_wqkv
        kt_step = BLOCKS - kt_from

    # TMP-XV bit 2: the gates' and norms' CTAs run no wq_b task; helper CTAs from H0
    # take theirs, a third task each
    free_mode = (
        len(wtiles) == 1
        and sx8 is not None
        and X8V & 4
        and sx8["H0"] + 6 * own <= sx8["W0"]
    )
    fatt = c.get("fatt")  # TMP-FATT
    assert fatt is None or not free_mode
    if const_expr(fatt is not None):
        # the fused layer's attention region (``fatt_region``: its split CTAs and the
        # gates and norms between them) runs no wq_b task: the split CTAs wait on q with
        # their keys in flight (ROCm/ATOM's attention CTAs); the CTAs past it take theirs
        abase, nfree = fatt[0], fatt_region(fatt)
        assert len(wtiles) == 1 and 3 * nfree <= BLOCKS
        rb = (bid + (BLOCKS - abase)) % BLOCKS
        keep = rb >= nfree
        hx = rb - nfree
        helper = (hx >= 0) & (hx < 2 * nfree)
        hc = fx.min(fx.max(hx, 0), 2 * nfree - 1)
        xtask = (abase + hc // 2) % BLOCKS + BLOCKS * (hc % 2)
        free_mode = True
    elif const_expr(free_mode):
        g0, q0_, k0_, h0 = sx8["GATE0"], sx8["Q0"], sx8["K0"], sx8["H0"]
        keep = (
            ((bid < g0) | (bid >= g0 + own))
            & ((bid < q0_) | (bid >= q0_ + own))
            & ((bid < k0_) | (bid >= k0_ + own))
        )
        hx = bid - h0
        helper = (hx >= 0) & (hx < 6 * own)
        hc = fx.min(fx.max(hx, 0), 6 * own - 1)
        fi = hc // 2
        fb = (fi < own).select(
            g0 + fi, (fi < 2 * own).select(q0_ - own + fi, k0_ - 2 * own + fi)
        )
        xtask = fb + BLOCKS * (hc % 2)

    def wqb_weights(pred=None):
        bpred = pred
        if const_expr(free_mode):
            bpred = keep if pred is None else pred & keep
        ops = [
            gemv_loads(
                c,
                a["wqb"],
                a["wqb_s"],
                Q_RANK,
                (wqb_task + BLOCKS * i) * ROWS,
                pred=bpred,
                shuffled=c["shuffled"],
            )
            for i in range(wqb_per_cta)
        ]
        if const_expr(free_mode):
            ops.append(
                gemv_loads(
                    c,
                    a["wqb"],
                    a["wqb_s"],
                    Q_RANK,
                    xtask * ROWS,
                    pred=helper if pred is None else pred & helper,
                    shuffled=c["shuffled"],
                )
            )
        return ops

    slots = chain_slots(c, HIDDEN // 128, waves, part * chains if split else 0, chains)
    kv_first = sx8 is not None and X8V & 2  # TMP-XV
    if const_expr(kv_first):
        # a slice CTA's wqkv unit: its weights land through the wait on the partials
        kops = chain_loads(
            c, a["wqkv"], a["wqkv_s"], HIDDEN, task * ROWS, slots, has_wqkv, c["shuffled"]
        )
    if const_expr(before_wqkv is not None):
        before_wqkv()
    if const_expr(not kv_first):
        kops = chain_loads(
            c, a["wqkv"], a["wqkv_s"], HIDDEN, task * ROWS, slots, has_wqkv, c["shuffled"]
        )
    if const_expr(prefetch is not None):
        prefetch(None)  # weights only: they land through the wait on the norms
    if const_expr(after_wqkv is not None):
        after_wqkv()
    # one token tile: the wq_b weights here on a CTA without a wqkv tile (the qkv stage's polls
    # behind them land by then); a wqkv CTA's past its GEMV, as its barriers wait on every load
    early_wqb = len(wtiles) == 1
    late_norm = early_wqb and sx8 is not None and X8V & 1 and not free_mode  # TMP-XV
    if const_expr(late_norm):
        # a norm CTA's polls would wait for its wq_b weights (vmcnt): those go out past its norm
        q0, k0 = sx8["Q0"], sx8["K0"]
        norm_cta = ((bid >= q0) & (bid < q0 + own)) | ((bid >= k0) & (bid < k0 + own))
        off_norm = ((bid < q0) | (bid >= q0 + own)) & ((bid < k0) | (bid >= k0 + own))
        bops = wqb_weights((wqkv_unit >= units) & off_norm)
    elif const_expr(early_wqb):
        bops = wqb_weights(wqkv_unit >= units)
    if const_expr(key.kt):
        # K2's key table on CTAs past the wqkv units; K2 reads it a launch later
        kt_first = bid - kt_from
        for t in range((kt_first >= 0).select(kt_first, fx.Int32(s)), s, kt_step):
            stage_kt(c, t)
    stamp(c, 35)
    poss = [wqb_pos(c, t0, n) for t0, n in tiles]

    def x_loads(t0, n):
        return [
            rows_loads(
                c,
                c["x8"],
                c["x8s"],
                X_WORDS,
                p * KWORDS,
                KWORDS,
                X_GROUPS,
                p * KGROUPS,
                KGROUPS,
                t0,
                n,
                pred=has_wqkv,
            )
            for p in range(WQKV_KPARTS)
        ]

    def x_store(regs, n):
        for p in range_constexpr(WQKV_KPARTS):
            rows_store(
                c,
                regs[p],
                KWORDS,
                KGROUPS,
                c["xl"] + p * KWORDS,
                c["xsl"] + p * KGROUPS,
                n,
                lds_row(X_WORDS),
                lds_row(X_GROUPS),
            )

    if const_expr(sx8 is not None):
        # wqkv_a: the slices' tagged rows straight to LDS, no flags
        t0, n = wtiles[0]
        if has_wqkv:
            sx8_rows(c, t0, n)
            _accs = stage_wqkv(c, kops, slots, n, halves)
            stamp(c, 61)  # TMP-TL
            wqkv_publish(
                c,
                task,
                _accs,
                slots,
                order,
                t0,
                n,
                has_wqkv,
                None,
                s,
            )
            bops = wqb_weights()
    if const_expr(sx8 is None and len(wtiles) == 1):
        # wqkv_a: one row tile a CTA, all of K in LDS
        t0, n = wtiles[0]
        await_flags(c, c["xrdy"], WQKV_KPARTS * own, lambda u: u)
        regs = x_loads(t0, n)
        if const_expr(prefetch is not None):
            prefetch(True)  # every CTA saw every row's XRDY
        x_store(regs, n)
        accs = stage_wqkv(c, kops, slots, n, halves)
        wqkv_publish(
            c, task, accs, slots, order, t0, n, has_wqkv, part if split else None, s
        )
        if has_wqkv:
            bops = wqb_weights()
    if const_expr(len(wtiles) > 1):
        # wqkv_a: this CTA's tiles of its row tile, each on its own tokens' flags
        for ti in range_constexpr(len(wtiles)):
            t0, n = wtiles[ti]
            if has_wqkv & (fx.Int32(ti) % ctas == group):
                await_flags(
                    c, c["xrdy"], WQKV_KPARTS * n, lambda u: WQKV_KPARTS * t0 + u
                )
                x_store(x_loads(t0, n), n)
                # nothing assigned in a traced branch: FlyDSL yields no None
                wqkv_publish(
                    c,
                    task,
                    stage_wqkv(c, kops, slots, n, halves),
                    slots,
                    order,
                    t0,
                    n,
                    has_wqkv,
                )
        if const_expr(prefetch is not None):
            prefetch(False)  # a CTA saw its own tiles' XRDY only
        # the wq_b weights in flight through the wait on q
        bops = wqb_weights()

    stamp(c, 36)
    if const_expr(c.get("ka") is not None):
        # the qkv and wq_b stages' arguments read here: none held through the seam and the wqkv
        _kg = vars(c["ka"](*c["ka_names"]))  # TMP-TL
        c["args"] = c["args"] | _kg
        stamp_dep(c, 55, list(_kg.values()))  # TMP-TL
        a = c["args"]
    if const_expr(sx8 is None):
        for t in range(first_task(bid, QKV0), own, BLOCKS):
            stage_qkv(c, t)
    elif const_expr(fatt is not None):
        for t in range(fatt_role(bid, fatt, own, 1), own, BLOCKS):
            stage_qkv(c, t, 1)
        for t in range(fatt_role(bid, fatt, own, 2), own, BLOCKS):
            stage_qkv(c, t, 2)
    else:
        for t in range(first_task(bid, sx8["Q0"]), own, BLOCKS):
            stage_qkv(c, t, 1)
        for t in range(first_task(bid, sx8["K0"]), own, BLOCKS):
            stage_qkv(c, t, 2)
        stamp(c, 69)  # TMP-TL
        if const_expr(late_norm):
            if norm_cta:
                bops = wqb_weights()
    stamp(c, 37)

    # wq_b: every task's rows for one token tile at a time
    ropes = [wqb_rope(c, wqb_task, poss[ti], tiles[ti][1]) for ti in range(len(tiles))]
    if const_expr(free_mode):
        xropes = [wqb_rope(c, xtask, poss[ti], tiles[ti][1]) for ti in range(len(tiles))]
    if const_expr(before_wqb is not None and not IQE):
        # work that does not wait on q: it runs while the qkv stage finishes
        before_wqb()
    # an index source's index query (``index_query``): a wq_b task a CTA, on wq_b's q rows
    chains = c.get("iq_chains")
    iq_ip = chains is not None and index_query.iq_inplace(s)
    # aklr: the group tasks on CTAs ``iq_ranges`` (off the slow CTAs), else task = bid
    iq_ranges = c.get("iq_ranges")
    iq_task = bid if iq_ranges is None else index_query.cta_rank(bid, iq_ranges)
    if const_expr(chains is not None):
        assert index_query.IQ_TASKS == BLOCKS
        iq_load = index_query.iq_weights(
            c, a["iq_w"], a["iq_ws"], iq_task, chains, group=iq_ip
        )
        # every step's weights in flight through the wait on q (ROCm/ATOM's iq_ops)
        iq_ops = [iq_load(b0) for b0 in range(0, len(chains[0]), index_query.IQ_BATCH)]

        def iq_batch(b0):
            return iq_ops[b0 // index_query.IQ_BATCH]

    if const_expr(before_wqb is not None and IQE):  # TMP-IQE
        before_wqb()

    def index_tile(ti, t0, n):
        if const_expr(iq_ip):
            # one token tile: a CTA a (head, 32-dim group), quantized in place
            if iq_task < index_query.IQ_GROUP_TASKS:
                index_query.stage_iq_group(
                    c, a, iq_task, chains, iq_batch, c["qxl"], c["qxsl"], n
                )
                if const_expr("iqd" in c and "iqt" not in c):  # TMP-IQT
                    publish(c, c["iqd"], iq_task)
                stamp(c, 87)  # TMP-TL
        elif const_expr(chains is not None):
            index_query.stage_iq(
                c, bid, chains, iq_batch, c["qxl"], c["qxsl"], c["iq"], t0, n
            )
            publish(c, c["iqrdy"], ti * index_query.IQ_TASKS + bid)

    if const_expr(c.get("tok_par", False)):
        # every row's q latent from QG / QGS, where its owner's qkv put it
        for ti in range_constexpr(len(tiles)):
            t0, n = tiles[ti]
            poll_copy(
                c,
                c["tid"],
                THREADS,
                [
                    (
                        c["qg"],
                        lambda u: plus(t0 * QX_WORDS, u),
                        n * QX_WORDS,
                        c["qxl"],
                        QX_WORDS,
                    ),
                    (
                        c["qgs"],
                        lambda u: plus(t0 * QX_GROUPS, u),
                        n * QX_GROUPS,
                        c["qxsl"],
                        QX_GROUPS,
                    ),
                ],
            )
            gpu.barrier()
            if const_expr(ti == 0):
                stamp(c, 38)
            stage_wqb(c, wqb_task, bops, t0, n, ropes[ti])
            index_tile(ti, t0, n)
    else:
        qx = (c["qx8"], c["qx8s"], QX_WORDS, Q_RANK // 32)

        def wqb_tiles():
            regs = rows_polls(c, *qx, *tiles[0], sentinel=bool(QSENT))
            stamp(c, 38)
            for ti in range_constexpr(len(tiles)):
                t0, n = tiles[ti]
                rows_store(c, regs, QX_WORDS, Q_RANK // 32, c["qxl"], c["qxsl"], n)
                if const_expr(ti + 1 < len(tiles)):
                    regs = rows_polls(c, *qx, *tiles[ti + 1], sentinel=bool(QSENT))
                extra = None
                if const_expr(free_mode):
                    extra = (xtask, xropes[ti], helper)
                if const_expr(not iq_first):
                    stage_wqb(c, wqb_task, bops, t0, n, ropes[ti], extra)
                index_tile(ti, t0, n)

        if const_expr(free_mode):
            if keep:
                wqb_tiles()
        else:
            wqb_tiles()
    if const_expr(after_wqb is not None):
        after_wqb()
    if const_expr(chains is not None and not iq_ip):
        index_query.run_iquant(c, a, s)
    if const_expr(iq_first):
        # q's rows are still in LDS: one token tile, no helper tasks
        assert len(tiles) == 1 and not free_mode and not c.get("tok_par", False)
        if const_expr(WQBL):  # TMP-WQBL
            c["wqb_late"] = lambda: stage_wqb(
                c, wqb_task, wqb_weights() if WQBL == 1 else bops, *tiles[0], ropes[0], None
            )
        else:
            stage_wqb(c, wqb_task, bops, *tiles[0], ropes[0], None)
    stamp(c, 39)
