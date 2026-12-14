# SPDX-License-Identifier: Apache-2.0
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 2bee58b2d, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/mono/device/select.py (``radix_select``, ``radix_slot``, ``order_key``)
# atom/mono/device/ops.py (``wave_prefix_dpp``)
"""A CTA's top-k of up to ``per * THREADS`` f32 values by 8-bit radix passes over their u32
order keys, the keys in registers.

aklr: a thread holds places ``tid``, ``tid + THREADS``, ... (strided), so a row's keys spread
over every wave at any length and the passes skip the rounds wholly past ``n`` (wave-uniform);
the winners land in LDS slots in no particular order. A tie at the k-th key is broken by
(thread, round) order: any one total order, as SGLang's top-k leaves ties unordered.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, T

from aklr.plugins.sglang.monokernels.common.ops import (
    CM_DEV,
    ballot,
    fresh,
    popcount,
    rsrc,
    uniform,
    wave_max_i32,
)
from aklr.plugins.sglang.monokernels.common.plan import THREADS, WAVES

INT_MIN = -(2**31)
BINS = 256
COPIES = 8  # pass 0's histograms: lane l adds into copy l % COPIES
H0_STRIDE = BINS + 4  # the copies 4 words apart in bank
PASSES = 4


def _place(tid, e):
    """Key e's place of thread ``tid``."""
    return 4 * tid + ((e // 4) * 4 * THREADS + e % 4)


def _lo(e):
    """The lowest place of round e (over the threads)."""
    return (e // 4) * 4 * THREADS + e % 4


def select_layout(k: int) -> dict[str, int]:
    """Word offsets of ``radix_select``'s LDS for top ``k``."""
    hist = COPIES * H0_STRIDE  # passes 1 ..: a histogram each
    cnt = hist + (PASSES - 1) * BINS  # the waves' prefix-sum totals
    slots = cnt + WAVES  # a winner a slot: (place, key)
    junk = slots + 2 * k  # a word a lane: the uncounted keys' adds
    return {"hist": hist, "cnt": cnt, "slots": slots, "junk": junk, "words": junk + 64}


def select_words(k: int) -> int:
    """The LDS words ``radix_select`` needs for top ``k``."""
    return max(select_layout(k)["words"], selc_layout(k)["words"])


# ``radix_select_v3``: one 12-bit histogram pass over the keys, then the keys of the k-th's
# bin and above (at most CAP) compacted into LDS by wave ballots, the last 20 bits resolved
# over those alone (two 10-bit passes); more candidates: ``radix_select``. The rounds are
# skipped past n by groups of SELG (a group a basic block), the keys past n made
# lane << A_SHIFT (bins 0 .. 63, a lane's own: so a k-th there falls back)
A_SHIFT = 20
A_BINS = 1 << (32 - A_SHIFT)
A_COPIES = 4  # lane % A_COPIES
A_STRIDE = A_BINS + 8  # the copies 8 words apart in bank
B_BINS = 1 << 10
CAP = 2048
SELG = 4


def _groups(nkeys):
    """The rounds by groups of SELG: (the group's lowest place, its rounds)."""
    out = []
    for e0 in range(0, nkeys, SELG):
        es = list(range(e0, min(e0 + SELG, nkeys)))
        out.append((min(_lo(e) for e in es), es))
    return out


def mbcnt(bal, base=0):
    """``base`` + how many of ballot ``bal``'s lanes are below this lane."""
    lo = rocdl.mbcnt_lo(T.i32, Int32(bal).ir_value(), Int32(base).ir_value())
    return Int32(rocdl.mbcnt_hi(T.i32, Int32(bal >> 32).ir_value(), lo))


def selc_layout(k: int) -> dict[str, int]:
    """Word offsets of ``radix_select_v3``'s LDS; the winners' slots are ``radix_select``'s,
    over the first pass's histogram once read."""
    old = select_layout(k)
    hb = A_COPIES * A_STRIDE
    hc = hb + B_BINS
    misc = hc + B_BINS
    cnt = misc + 8
    junk = cnt + WAVES
    junk2 = junk + 64  # two words a lane: the unplaced keys' stores
    cand = junk2 + 128
    assert old["slots"] + 2 * k <= A_BINS and cand % 4 == 0 and CAP % THREADS == 0
    return {"hb": hb, "hc": hc, "misc": misc, "cnt": cnt, "junk": junk, "junk2": junk2,
            "cand": cand, "slots": old["slots"], "words": cand + 2 * CAP}  # fmt: skip


def u32_lt(a, b):
    """a < b as unsigned 32-bit keys held in Int32s."""
    return (a ^ Int32(INT_MIN)) < (b ^ Int32(INT_MIN))


def order_key(bits):
    """The u32 order key of f32 bits, held in an Int32."""
    return (bits < 0).select(~bits, bits | INT_MIN)


def wave_prefix_dpp(v):
    """Inclusive prefix sum of an Int32 over the wave's lanes in lane order: DPP row shifts
    within 16-lane rows, then the row broadcasts 15 and 31."""
    v = Int32(v)
    for ctrl, rows in ((0x111, 0xF), (0x112, 0xF), (0x114, 0xF), (0x118, 0xF),
                       (0x142, 0xA), (0x143, 0xC)):  # fmt: skip
        v = v + Int32(update_dpp_i32(Int32(0), v, ctrl, rows, 0xF, False))
    return v


def _lds4(ptr, off):
    v = fx.Vector(fx.ptr_load(ptr + off, result_type=fx.Vector.make_type(4, Int32)))
    return [v[e] for e in range(4)]


@flyc.jit
def _count(lds, hoff, keys, tid, n, lane, prefix, mask, shift, copies, junk):
    """Count the keys below ``n`` matching ``prefix`` under the static ``mask`` by their digit
    at ``shift``, then the barrier. A round wholly past n is skipped (uniform); a key that does
    not count adds to its lane's junk word."""
    if const_expr(copies > 1):
        hoff = hoff + (lane % copies) * H0_STRIDE
    for e in range_constexpr(len(keys)):
        if Int32(_lo(e)) < n:
            u = fresh(keys[e])
            m = _place(tid, e) < n
            if const_expr(mask != 0):
                m = m & ((u & Int32(_signed(mask))) == prefix)
            if const_expr(mask != 0):
                if m:
                    fx.llvm.atomic_add(
                        lds + (hoff + ((u >> shift) & 255)), Int32(1), syncscope="workgroup"
                    )
            else:
                at = m.select(hoff + ((u >> shift) & 255), junk + lane)
                fx.llvm.atomic_add(lds + at, Int32(1), syncscope="workgroup")
    gpu.barrier()


def _signed(m: int) -> int:
    return m - (1 << 32) if m >= 1 << 31 else m


def _digit(h, lane, copies, remain):
    """From histogram ``h`` (the sum of its ``copies``): the digit holding the ``remain``-th
    largest counted key, one uniform word ``hit << 25 | whole << 24 | digit << 16 | remain'``
    (``remain'`` still to take in the digit, ``whole`` 1 if that is all of its keys; 0: fewer
    than ``remain`` counted)."""
    v = _lds4(h, 252 - 4 * lane)
    for c in range_constexpr(1, copies):
        w = _lds4(h + c * H0_STRIDE, 252 - 4 * lane)
        v = [a + b for a, b in zip(v, w)]
    cnt = [v[3], v[2], v[1], v[0]]  # digits 255 - 4 l .. 252 - 4 l
    tot = (cnt[0] + cnt[1]) + (cnt[2] + cnt[3])
    above = wave_prefix_dpp(tot) - tot
    pick = Int32(0)
    for j in range_constexpr(4):
        here = (above < remain) & (above + cnt[j] >= remain)
        whole = (above + cnt[j] == remain).select(Int32(1 << 24), Int32(0))
        word = Int32(1 << 25) | whole | ((255 - 4 * lane - j) << 16) | (remain - above)
        pick = here.select(word, pick)
        above = above + cnt[j]
    return uniform(wave_max_i32(pick))  # one lane at most holds the digit


@flyc.jit
def _cta_prefix(v, lane, wave, cnt):
    """(exclusive prefix of ``v`` in thread order, CTA total): one barrier."""
    incl = wave_prefix_dpp(v)
    if lane == 63:
        fx.ptr_store(incl, cnt + wave)
    gpu.barrier()
    before = Int32(0)
    total = Int32(0)
    for w in range_constexpr(WAVES):
        c = fx.ptr_load(cnt + w)
        before = before + (wave > w).select(c, Int32(0))
        total = total + c
    return before + incl - v, total


@flyc.jit
def radix_select(lds, tid, keys, n, k):
    """The best min(k, n) of the CTA's order keys (thread ``tid``'s ``keys`` at places
    ``tid + THREADS e``, below ``n``) into LDS slots 0 .. n_out; returns ``n_out`` (uniform).
    Every thread calls it; ``lds``: ``select_words(k)`` words. Ends with a barrier."""
    lay = select_layout(k)
    lane = tid % 64
    wave = uniform(tid // 64)
    for i in range_constexpr(-(-lay["cnt"] // THREADS)):
        if tid + i * THREADS < lay["cnt"]:
            fx.ptr_store(Int32(0), lds + (tid + i * THREADS))
    gpu.barrier()
    prefix, remain, live = Int32(0), Int32(k), Int32(1)
    mask = 0
    for p in range_constexpr(PASSES):
        shift = 24 - 8 * p
        copies = COPIES if p == 0 else 1
        hoff = 0 if p == 0 else lay["hist"] + BINS * (p - 1)
        if live != 0:
            _count(
                lds, hoff, keys, tid, n, lane, prefix, mask, shift, copies, lay["junk"]
            )
            got = _digit(lds + hoff, lane, copies, remain)
            prefix = prefix | (((got >> 16) & 255) << shift)
            remain = (((got >> 25) & 1) != 0).select(got & 0xFFFF, remain)
            # none hit (fewer than k keys): prefix 0 keeps them all
            live = ((got >> 25) & 1) & (((got >> 24) & 1) ^ 1)
        mask = mask | (0xFF << shift)
    # a key above the k-th's prefix, or equal to it and among the first ``remain`` such in
    # (thread, round) order: one prefix sum of the two counts (16-bit halves)
    assert len(keys) * THREADS < 1 << 16
    count = Int32(0)
    for e in range_constexpr(len(keys)):
        if Int32(_lo(e)) < n:
            ok = _place(tid, e) < n
            gt = (ok & u32_lt(prefix, keys[e])).select(Int32(1), Int32(0))
            count = count + gt + (ok & (keys[e] == prefix)).select(Int32(1 << 16), Int32(0))
    before, total = _cta_prefix(count, lane, wave, lds + lay["cnt"])
    ab, tb = before & 0xFFFF, (before >> 16) & 0xFFFF
    for e in range_constexpr(len(keys)):
        if Int32(_lo(e)) < n:
            u = fresh(keys[e])
            ok = _place(tid, e) < n
            gt = ok & u32_lt(prefix, u)
            tie = ok & (u == prefix)
            if gt | (tie & (tb < remain)):
                fx.ptr_store(
                    fx.Vector.from_elements([_place(tid, e), u], Int32),
                    lds + (lay["slots"] + 2 * (ab + fx.min(tb, remain))),
                )
            ab = ab + gt.select(Int32(1), Int32(0))
            tb = tb + tie.select(Int32(1), Int32(0))
    gpu.barrier()
    return (total & 0xFFFF) + fx.min((total >> 16) & 0xFFFF, remain)


def _digit_b(h, lane, remain):
    """``_digit`` over a ``B_BINS`` histogram, 16 bins a lane, one uniform word
    ``hit << 30 | whole << 29 | digit << 16 | remain'``."""
    base = B_BINS - 16 - 16 * lane
    v = [_lds4(h, base + 4 * q) for q in range(4)]
    cnt = [v[q][r] for q in (3, 2, 1, 0) for r in (3, 2, 1, 0)]  # digits base + 15 .. base
    tot = Int32(0)
    for c in cnt:
        tot = tot + c
    above = wave_prefix_dpp(tot) - tot
    pick = Int32(0)
    for j in range_constexpr(16):
        here = (above < remain) & (above + cnt[j] >= remain)
        whole = (above + cnt[j] == remain).select(Int32(1 << 29), Int32(0))
        word = Int32(1 << 30) | whole | ((base + 15 - j) << 16) | (remain - above)
        pick = here.select(word, pick)
        above = above + cnt[j]
    return uniform(wave_max_i32(pick))


@flyc.jit
def _waves_before(v, lane, wave, cnt):
    """The sum of wave-uniform ``v`` over the waves below this one: one barrier."""
    if lane == 0:
        fx.ptr_store(v, cnt + wave)
    gpu.barrier()
    before = Int32(0)
    for w in range_constexpr(WAVES):
        c = fx.ptr_load(cnt + w)
        before = before + (wave > w).select(c, Int32(0))
    return uniform(before)


@flyc.jit
def _v3_fast(lds, tid, keys, n, k, d, rem, C, lane, wave):
    """``radix_select_v3`` past its first pass, the k-th's 12-bit digit d, ``rem`` still to
    take from its C keys: d's bin and the bins above it into the candidates alike (one
    ballot a key), the candidates' pass taking the ones above as winners."""
    lay = selc_layout(k)
    slots, cand, junk, junk2 = lay["slots"], lay["cand"], lay["junk"], lay["junk2"]
    groups = _groups(len(keys))
    Ct = C + (Int32(k) - rem)
    sc = Int32(0)
    for lo, es in groups:
        if Int32(lo) < n:
            for e in es:
                sc = sc + popcount(ballot(((keys[e] >> A_SHIFT) & (A_BINS - 1)) >= d))
    pc = _waves_before(sc, lane, wave, lds + lay["cnt"])
    for lo, es in groups:
        if Int32(lo) < n:
            for e in es:
                u = keys[e]
                ok = ((u >> A_SHIFT) & (A_BINS - 1)) >= d
                b = ballot(ok)
                at = ok.select(cand + 2 * mbcnt(b, pc), junk2 + 2 * lane)
                fx.ptr_store(fx.Vector.from_elements([_place(tid, e), u], Int32), lds + at)
                pc = pc + popcount(b)
    gpu.barrier()
    cu, cp, cv = [], [], []
    for i in range_constexpr(CAP // THREADS):
        ci = tid + i * THREADS
        v = fx.Vector(
            fx.ptr_load(lds + (cand + 2 * ci), result_type=fx.Vector.make_type(2, Int32))
        )
        cp.append(Int32(v[0]))
        cu.append(Int32(v[1]))
        cv.append(ci < Ct)
    prefix, remain, live = d << A_SHIFT, rem, Int32(1)
    mask = _signed((A_BINS - 1) << A_SHIFT)
    for p, (shift, hoff) in enumerate(((10, lay["hb"]), (0, lay["hc"]))):
        if live != 0:
            for i in range_constexpr(CAP // THREADS):
                if Int32(i * THREADS) < Ct:
                    m = cv[i] & ((cu[i] & Int32(mask)) == prefix)
                    at = m.select(hoff + ((cu[i] >> shift) & (B_BINS - 1)), junk + lane)
                    fx.llvm.atomic_add(lds + at, Int32(1), syncscope="workgroup")
            gpu.barrier()
            got = _digit_b(lds + hoff, lane, remain)
            prefix = prefix | (((got >> 16) & (B_BINS - 1)) << shift)
            remain = (((got >> 30) & 1) != 0).select(got & 0xFFFF, remain)
            live = ((got >> 30) & 1) & (((got >> 29) & 1) ^ 1)
        mask = mask | _signed((B_BINS - 1) << shift)
    sg, st = Int32(0), Int32(0)
    for i in range_constexpr(CAP // THREADS):
        if Int32(i * THREADS) < Ct:
            sg = sg + popcount(ballot(cv[i] & u32_lt(prefix, cu[i])))
            st = st + popcount(ballot(cv[i] & (cu[i] == prefix)))
    before = _waves_before(sg | (st << 16), lane, wave, lds + lay["cnt"])
    ab, tb = before & 0xFFFF, (before >> 16) & 0xFFFF
    for i in range_constexpr(CAP // THREADS):
        if Int32(i * THREADS) < Ct:
            gt = cv[i] & u32_lt(prefix, cu[i])
            tie = cv[i] & (cu[i] == prefix)
            bg, bt = ballot(gt), ballot(tie)
            a_i, t_i = mbcnt(bg, ab), mbcnt(bt, tb)
            take = gt | (tie & (t_i < remain))
            at = take.select(slots + 2 * (a_i + fx.min(t_i, remain)), junk2 + 2 * lane)
            fx.ptr_store(fx.Vector.from_elements([cp[i], cu[i]], Int32), lds + at)
            ab = ab + popcount(bg)
            tb = tb + popcount(bt)
    gpu.barrier()


@flyc.jit
def select_zero(lds, tid, k):
    """``radix_select_v3``'s histograms zeroed ahead (``select_row(zeroed=True)``)."""
    zq = selc_layout(k)["cnt"] // 4  # the histograms and misc
    for i in range_constexpr(-(-zq // THREADS)):
        if tid + i * THREADS < zq:
            fx.ptr_store(
                fx.Vector.from_elements([Int32(0)] * 4, Int32), lds + 4 * (tid + i * THREADS)
            )
    gpu.barrier()


@flyc.jit
def radix_select_v3(lds, tid, keys, n, k, zeroed=False):
    """``radix_select`` (same slots and result) by a 12-bit first pass, then the k-th's
    bin and above compacted (``_v3_fast``); with more than CAP of those keys or at most k
    keys, ``radix_select`` itself. The keys past n are lane << A_SHIFT."""
    lay = selc_layout(k)
    lane = tid % 64
    wave = uniform(tid // 64)
    if const_expr(not zeroed):
        select_zero(lds, tid, k)
    hoff = (lane % A_COPIES) * A_STRIDE
    for lo, es in _groups(len(keys)):
        if Int32(lo) < n:
            for e in es:
                at = hoff + ((keys[e] >> A_SHIFT) & (A_BINS - 1))
                fx.llvm.atomic_add(lds + at, Int32(1), syncscope="workgroup")
    gpu.barrier()
    # the k-th's digit: thread t's 8 digits from the top, one CTA prefix sum
    base = A_BINS - 8 - 8 * tid
    va, vb = _lds4(lds, base), _lds4(lds, base + 4)
    for c in range_constexpr(1, A_COPIES):
        wa, wb = _lds4(lds, base + c * A_STRIDE), _lds4(lds, base + c * A_STRIDE + 4)
        va = [x + y for x, y in zip(va, wa)]
        vb = [x + y for x, y in zip(vb, wb)]
    cnt = [vb[3], vb[2], vb[1], vb[0], va[3], va[2], va[1], va[0]]  # digits base + 7 .. base
    tot = (cnt[0] + cnt[1]) + (cnt[2] + cnt[3]) + ((cnt[4] + cnt[5]) + (cnt[6] + cnt[7]))
    above, _ = _cta_prefix(tot, lane, wave, lds + lay["cnt"])
    for j in range_constexpr(8):
        if (above < Int32(k)) & (above + cnt[j] >= Int32(k)):
            fx.ptr_store(
                fx.Vector.from_elements(
                    [Int32(1 << 30) | ((base + 7 - j) << 16) | (Int32(k) - above), cnt[j]], Int32
                ),
                lds + lay["misc"],
            )
        above = above + cnt[j]
    gpu.barrier()
    got = uniform(fx.ptr_load(lds + lay["misc"]))
    C = uniform(fx.ptr_load(lds + (lay["misc"] + 1)))
    d = (got >> 16) & (A_BINS - 1)
    ntot = C + (Int32(k) - (got & 0xFFFF))
    fast = (((got >> 30) & 1) != 0) & (ntot <= Int32(CAP)) & (d >= 64)
    n_out = Int32(k)
    if fast:
        _v3_fast(lds, tid, keys, n, k, d, got & 0xFFFF, C, lane, wave)
    else:
        n_out = radix_select(lds, tid, keys, n, k)
    return n_out


def radix_place(lds, slot, n_out, k):
    """Slot ``slot``'s place (-1 past ``n_out``)."""
    lay = select_layout(k)
    v = fx.ptr_load(lds + (lay["slots"] + 2 * fx.min(slot, k - 1)))
    return (slot < n_out).select(v, Int32(-1))


@flyc.jit
def select_row(lds, tid, row, n, k, per, zeroed=False):
    """The top-``k`` columns of an f32 row of ``n`` (at most ``per * THREADS``) values at
    global address ``row``, read at device scope (written earlier in the launch):
    -> thread ``tid``'s winner (slot tid, -1 past min(k, n)). k == THREADS.
    ``zeroed``: ``select_zero`` ran since the last select."""
    assert k == THREADS and per % 4 == 0
    # the row holds whole quads past n (the scorer's chunks): a quad's tail is masked
    res = rsrc(row, ((n + 3) & ~3) * 4)
    keys = []
    for q in range_constexpr(per // 4):
        v = fx.Vector(
            bo.buffer_load(
                res, 4 * tid + q * 4 * THREADS, vec_width=4, dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )
        keys += [order_key(Int32(v[j])) for j in range(4)]
    lane_key = (tid % 64) << A_SHIFT
    keys = [(_place(tid, e) < n).select(u, lane_key) for e, u in enumerate(keys)]
    n_out = radix_select_v3(lds, tid, keys, n, k, zeroed)
    return radix_place(lds, tid, n_out, k)
