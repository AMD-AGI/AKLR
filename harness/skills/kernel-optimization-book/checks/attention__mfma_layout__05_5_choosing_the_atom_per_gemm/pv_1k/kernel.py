"""FlyDSL dense MLA decode over a paged fp8 KV pool: K3's DSPARK verify prefix (96 heads, page size 1).
One CTA per equal-step chunk of all rows' keys, its logit and value waves a step apart over rotating bf16 LDS
tiles; the combine kernel merges each row's chunks into output and lse."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import math as fmath
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import BFloat16, Float32, Int16, Int32, T
from flydsl.expr.typing import Vector as Vec

NHEAD = 96
DQK = 576
DV = 512
QBLK = DQK // 32
BI = 32
# bf16 elements of an LDS block of BI keys by 32 dims, and of a tile of QBLK blocks (three rotate by step).
BLK = BI * 32
TILE = QBLK * BLK
NQT = NHEAD // 16
# Waves 0 .. NQW - 1 run the logits and softmax of TPW head tiles each (one K read feeds TPW MFMAs); the
# others run the value GEMM of PDV or PDV - 1 value tiles of 16 dims for all heads, one step behind.
TPW = 2
NQW = NQT // TPW
NWT = 8
THREADS = NWT * 64
GTHREADS = NQW * 64
KTH = GTHREADS // BI
PDV = 7
KWORDS = DQK // 4
PWORDS = 64 * 4  # Int32 words of one head tile's bf16 P
# A key's 16-byte fp8 pieces: waves NQW + 1 .. NWT - 2 convert NW6 a thread (KTH threads a key), waves NQW and
# NWT - 1 the other R7, NW7 a thread (KTH7 threads a key).
NW6 = 4
KTH7 = 4
R7 = DQK // 16 - NW6 * KTH
NW7 = R7 // KTH7
assert R7 % KTH7 == 0
MINSTEPS = 8
CTHREADS = 256
MSLICE = CTHREADS // 64
CPT = DV // 64
CUNR = 4
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
NEGBIG = -1.0e30
MINIT = -1.0e20
TAU = 8.0  # rescale threshold (log2 units): P may reach 2^TAU between rescales
PLA = 2  # value-GEMM tile reads in flight ahead of their MFMA
QLA = 3  # logit-GEMM tile reads in flight ahead of their MFMA

_ROUNDS = ((16, 1), (32, 2), (40, 1), (64, 2), (80, 3))


def _rounds(rows):
    """Rounds of one CTA per CU the grid holds for a row count: few rows favour few long chunks, many rows a few
    rounds to even out the CUs."""
    return next((r for top, r in _ROUNDS if rows <= top), 4)


def _swz(key):
    """The 16-byte chunk XOR of a key's 64-byte LDS row: key bits (2, 3) map to chunk XOR (0, 2, 3, 1), so the keys
    one ds_read_b128 / ds_write_b128 / ds_read_b64_tr_b16 phase touches fall on distinct banks.
    """
    return ((((key >> 2) ^ (key >> 3)) & 1) << 1) | ((key >> 3) & 1)


def _keep_branch():
    """An empty side-effecting asm: keeps LLVM from if-converting the enclosing branch into selects."""
    _llvm.inline_asm(None, [], "", "", has_side_effects=True)


@fx.struct
class Shared:
    """LDS: three key tiles rotating by step; the softmax probabilities (two parities of head tiles, each lane's
    16 bytes as it holds them), the rescale factors (two parities) and the epilogue's 1 / sum per head.
    """

    vt: fx.Array[BFloat16, 3 * TILE, 16]
    pb: fx.Array[Int32, 2 * NWT * PWORDS, 16]
    ab: fx.Array[Float32, 2 * NWT * 16, 16]
    ib: fx.Array[Float32, NHEAD, 16]


@fx.struct
class CShared:
    """LDS of the combine kernel: each thread's CPT partial sums, plus the slice maxima and sums."""

    part: fx.Array[Int32, CTHREADS * CPT, 16]
    scr: fx.Array[Float32, 2 * MSLICE, 16]


@functools.cache
def _build(sm_scale, kv_scale, rows, width, bt_stride, dev):
    """Compile the partial and combine kernels for one row count and table shape."""
    ncu = torch.cuda.get_device_properties(dev).multi_processor_count
    nblk = _rounds(rows) * ncu
    while nblk <= rows:
        nblk += ncu
    NGRP = (rows + 63) // 64
    tmax = rows * ((width + BI - 1) // BI)
    # S = ceil(steps / (grid - rows)) always fits; hi - lo <= tot rows / (nblk (nblk - rows)) + 1 for any
    # tot <= tmax, so the bisection covers just that range.
    span = 2 + tmax * rows // (nblk * (nblk - rows))
    NBIS = 1
    while (1 << NBIS) <= span:
        NBIS += 1
    scale2 = float(sm_scale) * float(kv_scale) * LOG2E
    vscale = float(kv_scale)

    def _wsum(x):
        """Sum of x over the 64 lanes of the wave, in every lane."""
        for d in range_constexpr(6):
            x = x + x.shuffle_xor(1 << d, 64)
        return x

    def _uni(x):
        """A wave-uniform Int32 moved to a scalar register."""
        return fx.Int32(rocdl.readfirstlane(T.i32, x))

    def _plan(ln_p, b, lane):
        """Each wave's own chunking (lane l holds rows l + 64 g): chunks of S steps, S the smallest whose chunk count
        fits the grid. Returns chunk b's row, the row's first chunk, its chunk count and live length, the chunk
        length in keys and the chunk count."""
        lcs = []
        sts = []
        oks = []
        tot = fx.Int32(0)
        for g in range_constexpr(NGRP):
            r = lane + fx.Int32(64 * g)
            ok = r < fx.Int32(rows)
            ln = fx.ptr_load(fx.add_offset(ln_p, ok.select(r, fx.Int32(0))))
            lc = (ln > fx.Int32(width)).select(fx.Int32(width), ln)
            lc = (lc < fx.Int32(0)).select(fx.Int32(0), lc)
            lc = ok.select(lc, fx.Int32(0))
            st = (lc + fx.Int32(BI - 1)) // BI
            lcs.append(lc)
            sts.append(st)
            oks.append(ok)
            tot = tot + st
        tot = _uni(_wsum(tot))

        def chunks(s):
            cs = []
            for g in range_constexpr(NGRP):
                c = (sts[g] + s - fx.Int32(1)) // s
                c = (c < fx.Int32(1)).select(fx.Int32(1), c)
                cs.append(oks[g].select(c, fx.Int32(0)))
            return cs

        lo = (tot + fx.Int32(nblk - 1)) // nblk
        lo = (lo < fx.Int32(MINSTEPS)).select(fx.Int32(MINSTEPS), lo)
        hi = (tot + fx.Int32(nblk - rows - 1)) // (nblk - rows)
        hi = (hi < fx.Int32(MINSTEPS)).select(fx.Int32(MINSTEPS), hi)
        for _ in range_constexpr(NBIS):
            mid = (lo + hi) // 2
            cs = chunks(mid)
            n = cs[0]
            for g in range_constexpr(1, NGRP):
                n = n + cs[g]
            fit = _uni(_wsum(n)) <= fx.Int32(nblk)
            hi = fit.select(mid, hi)
            lo = fit.select(lo, mid + fx.Int32(1))
        stp = hi
        cs = chunks(stp)
        # Exclusive prefix of the chunk counts in row order (lane-major within each group of 64 rows).
        base = fx.Int32(0)
        row = fx.Int32(0)
        cbase = fx.Int32(0)
        crow = fx.Int32(0)
        lrow = fx.Int32(0)
        for g in range_constexpr(NGRP):
            pre = cs[g]
            tg = cs[g]
            for d in range_constexpr(6):
                other = tg.shuffle_xor(1 << d, 64)
                up = (lane & fx.Int32(1 << d)) != fx.Int32(0)
                pre = up.select(pre + other, pre)
                tg = tg + other
            ex = base + pre - cs[g]
            hit = (b >= ex).select(
                (b < ex + cs[g]).select(fx.Int32(1), fx.Int32(0)), fx.Int32(0)
            )
            hb = hit != fx.Int32(0)
            row = row + hb.select(lane + fx.Int32(64 * g), fx.Int32(0))
            cbase = cbase + hb.select(ex, fx.Int32(0))
            crow = crow + hb.select(cs[g], fx.Int32(0))
            lrow = lrow + hb.select(lcs[g], fx.Int32(0))
            base = base + tg
        row = _uni(_wsum(row))
        cbase = _uni(_wsum(cbase))
        crow = _uni(_wsum(crow))
        lrow = _uni(_wsum(lrow))
        cnum = _uni(base)
        return row, cbase, crow, lrow, stp * BI, cnum

    def _swap(x, wide):
        """The pair (x, x of lane ^ 16) (wide: ^ 32) in some order, in every lane, by one permlane swap."""
        xi = fx.Float32(x).bitcast(Int32).ir_value()
        op = rocdl.permlane32_swap if wide else rocdl.permlane16_swap
        st = op(_llvm.StructType.get_literal([T.i32, T.i32]), xi, xi, False, False)
        return [
            fx.Int32(_llvm.extractvalue(T.i32, st, [k])).bitcast(Float32)
            for k in range(2)
        ]

    @flyc.kernel
    def part_kernel(q_t, kv_t, bt_t, ln_t, mt_t, po_t, pl_t):
        tid = fx.thread_idx.x
        b = fx.Int32(fx.block_idx.x)

        lds = fx.SharedAllocator().allocate(Shared).peek()
        vp = lds.vt.ptr
        vi = fx.recast_iter(Int32, vp)
        pbp = lds.pb.ptr
        abp = lds.ab.ptr
        ibp = lds.ib.ptr

        lane = tid % 64
        wave = tid // 64
        uw = _uni(wave)
        lr = lane % 16
        lg = lane // 16

        row, cbase, crow, ln, ch, cnum = _plan(fx.get_iter(ln_t), b, lane)
        sp = b - cbase
        pos0 = sp * ch
        end = pos0 + ch
        end = (end > ln).select(ln, end)
        span = end - pos0
        span = (span < fx.Int32(0)).select(fx.Int32(0), span)
        nsteps = (span + fx.Int32(BI - 1)) // BI

        if b < cnum:
            if tid + sp == fx.Int32(0):
                fx.ptr_store(
                    Vec.from_elements([cbase, crow], Int32),
                    fx.add_offset(fx.get_iter(mt_t), row * 2),
                )

            kvp = fx.get_iter(kv_t)
            btp = fx.get_iter(bt_t)
            kk = tid % BI
            jj = (tid // BI) % KTH
            swk = _swz(fx.Int32(kk))
            qkb = lr * 32 + ((lg ^ _swz(lr)) * 8)
            kq = lane // 4
            trb = [
                kq * 32
                + (((fx.Int32(2 * p) + (lane % 4) // 2) ^ _swz(kq)) * 8)
                + (lane % 2) * 4
                for p in range(2)
            ]
            one_f = fx.Float32(1.0).ir_value()
            rowt = row * bt_stride

            lastk = end - fx.Int32(1)
            lastk = (lastk < fx.Int32(0)).select(fx.Int32(0), lastk)

            def slot_at(spos):
                """Table entry of the key at spos, or of the chunk's last key past its end (its logit is masked)."""
                return fx.ptr_load(
                    fx.add_offset(btp, rowt + (spos < end).select(spos, lastk))
                )

            def gload(sidx, goff, gstr, c):
                """Piece c of this thread's 16-byte fp8 pieces of pool row sidx: int32 offset goff + gstr c."""
                return fx.ptr_load(
                    fx.add_offset(kvp, sidx * KWORDS + goff + c * gstr), T.i32x4
                )

            def store_piece(words, sb, lstr, ioff, c):
                """Store piece c (bf16, converted from fp8 words[c]) at int32 offsets sb[h] + lstr c + ioff."""
                v = Vec(words[c])
                f = []
                for w4 in range_constexpr(4):
                    w = fx.Int32(v[w4]).ir_value()
                    for sel in (False, True):
                        pk = Vec(
                            rocdl.cvt_scalef32_pk_bf16_fp8(
                                T.vec(2, T.bf16), w, one_f, sel
                            )
                        )
                        f.append(fx.Int32(pk.bitcast(Int32)[0]))
                for h in range_constexpr(2):
                    fx.ptr_store(
                        Vec.from_elements(f[4 * h : 4 * h + 4], Int32),
                        fx.add_offset(vi, sb[h] + ioff + c * lstr),
                    )

            def conv_loop_part(words, sb, lstr, ioff, sidx, goff, gstr):
                """Convert and store every piece, reissuing each piece's load for the key of pool row sidx into
                the freed registers, one piece at a time."""
                out = []
                for c in range_constexpr(len(words)):
                    store_piece(words, sb, lstr, ioff, c)
                    out.append(gload(sidx, goff, gstr, c))
                    rocdl.sched_barrier(0)
                return out

            # PV(-1) of the first step must add exactly zero: tile 2's value blocks, P parity 1 and alpha parity 1.
            zi4 = Vec.filled(4, 0, Int32)
            for z in range_constexpr(4):
                fx.ptr_store(zi4, fx.add_offset(vi, TILE + (tid + THREADS * z) * 4))
            fx.ptr_store(zi4, fx.add_offset(pbp, NWT * PWORDS + tid * 4))
            if tid < fx.Int32(NWT * 16):
                fx.ptr_store(
                    Vec.from_elements([fx.Float32(1.0)], Float32),
                    fx.add_offset(abp, NWT * 16 + tid),
                )
            tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), BFloat16)
            tr_layout = fx.make_layout(4, 1)

            def pv_offsets(n0, ndv):
                """Per-lane LDS element offsets of value tiles n0 .. n0 + ndv - 1 (n0 wave-uniform)."""
                offs = []
                for d in range_constexpr(ndv):
                    n = n0 + fx.Int32(d)
                    offs.append(
                        ((n & fx.Int32(1)) == fx.Int32(0)).select(trb[0], trb[1])
                        + (n // 2) * BLK
                    )
                return offs

            def pv_read(off, base):
                halves = []
                for t in range_constexpr(2):
                    src = fx.make_view(
                        fx.add_offset(vp, off + base + t * (BLK // 2)), tr_layout
                    )
                    dst = fx.make_rmem_tensor(tr_layout, BFloat16)
                    fx.copy(tr_atom, src, dst)
                    halves.append(Vec(dst.load()))
                return halves[0].shuffle(halves[1], [0, 1, 2, 3, 4, 5, 6, 7])

            def pv_step(acc, offs, base, ppar):
                """acc[ndv h + d] = alpha_h acc[ndv h + d] + V_d P_h for the previous step (tile at base, parity
                ppar)."""
                ndv = len(offs)
                acc = list(acc)

                def rd(h):
                    a_h = fx.Float32(
                        fx.ptr_load(fx.add_offset(abp, ppar * (NWT * 16) + 16 * h + lr))
                    )
                    p_h = Vec(
                        fx.ptr_load(
                            fx.add_offset(
                                pbp, ppar * (NWT * PWORDS) + h * PWORDS + lane * 4
                            ),
                            T.i32x4,
                        )
                    ).bitcast(BFloat16)
                    return a_h, p_h

                vb = [pv_read(offs[d], base) for d in range(ndv)]
                ops = [rd(h) for h in range(PLA)]
                rocdl.sched_barrier(0)
                for h in range_constexpr(NQT):
                    ah, ph = ops[h]
                    if h + PLA < NQT:
                        ops.append(rd(h + PLA))
                    aa = [acc[ndv * h + d] for d in range(ndv)]
                    # A wave-uniform branch: most steps rescale no head of the tile.
                    rescale = fx.Int64(rocdl.ballot(T.i64, ah != fx.Float32(1.0)))
                    if rescale != fx.Int64(0):
                        _keep_branch()
                        a4 = Vec.from_elements([ah] * 4, Float32)
                        aa = [Vec(x * a4) for x in aa]
                    for d in range_constexpr(ndv):
                        # Arm under test: two 16x16x16bf16_1k over the two k halves of each lane's 8 values
                        # (both operands split alike, so the contraction is the same) in place of one 16x16x32.
                        v16 = vb[d].bitcast(Int16)
                        p16 = ph.bitcast(Int16)
                        half = Vec(
                            rocdl.mfma_f32_16x16x16bf16_1k(
                                T.f32x4,
                                [v16.shuffle(v16, [0, 1, 2, 3]), p16.shuffle(p16, [0, 1, 2, 3]), aa[d]],
                            )
                        )
                        acc[ndv * h + d] = Vec(
                            rocdl.mfma_f32_16x16x16bf16_1k(
                                T.f32x4,
                                [v16.shuffle(v16, [4, 5, 6, 7]), p16.shuffle(p16, [4, 5, 6, 7]), half],
                            )
                        )
                        rocdl.sched_barrier(0)
                return acc

            def store_out(acc, n0, ndv):
                """Lane holds head 16h + lr, value dims 16 (n0 + d) + 4lg .. +4: one 8-byte store per block."""
                pop = fx.get_iter(po_t)
                for h in range_constexpr(NQT):
                    ivh = fx.Float32(fx.ptr_load(fx.add_offset(ibp, 16 * h + lr)))
                    pbase = (b * NHEAD + 16 * h + lr) * DV + 4 * lg + n0 * 16
                    for d in range_constexpr(ndv):
                        vals = Vec.from_elements(
                            [fx.Float32(acc[ndv * h + d][e]) * ivh for e in range(4)],
                            Float32,
                        ).to(BFloat16)
                        fx.ptr_store(vals, fx.add_offset(pop, pbase + 16 * d))

            if uw < fx.Int32(NQW):
                qp = fx.get_iter(q_t)
                qv = []
                for j in range_constexpr(TPW):
                    qbase = (row * NHEAD + (uw * TPW + j) * 16 + lr) * DQK + 8 * lg
                    qv.append(
                        [
                            fx.ptr_load(fx.add_offset(qp, qbase + 32 * ks), T.bf16x8)
                            for ks in range(QBLK)
                        ]
                    )
                # The Q loads land before the loop, so the waitcnt pass emits no vmcnt waits inside it.
                rocdl.s_waitcnt(vmcnt=0)
                init = []
                for j in range_constexpr(TPW):
                    init = init + [fx.Float32(MINIT), fx.Float32(0.0)]

                def kread(kbase, i):
                    """K-tile read i of the 2 QBLK half blocks of 16 keys, the tile's lane offset at kbase."""
                    return fx.ptr_load(
                        fx.add_offset(
                            vp, kbase + (i // 2) * BLK + (i % 2) * (BLK // 2)
                        ),
                        T.bf16x8,
                    )

                # Steps 0 .. nsteps - 1; the value waves' extra step (PV of the last) is matched by one barrier.
                for it, st in range(fx.Int32(0), nsteps, fx.Int32(1), init=init):
                    itv = fx.Int32(it)
                    bpos = pos0 + itv * BI
                    cur = itv % fx.Int32(3)
                    par = itv & fx.Int32(1)

                    # One barrier a step: tile it is complete, P / alpha of step it - 2 are consumed, and every
                    # wave is done with tile it - 2, whose buffer this step's conversion overwrites.
                    fx.barrier()
                    sa = [
                        [Vec.filled(4, 0.0, Float32), Vec.filled(4, 0.0, Float32)]
                        for _ in range(TPW)
                    ]
                    kbase = qkb + cur * TILE
                    kvs = [kread(kbase, i) for i in range(QLA)]
                    rocdl.sched_barrier(0)
                    for i in range_constexpr(2 * QBLK):
                        t = i % 2
                        for j in range_constexpr(TPW):
                            sa[j][t] = Vec(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.f32x4, [kvs[i], qv[j][i // 2], sa[j][t]]
                                )
                            )
                        if i + QLA < 2 * QBLK:
                            kvs.append(kread(kbase, i + QLA))
                        rocdl.sched_barrier(0)
                    # Raw logits; the scale is applied by the max (exact: scale2 > 0) and folded into the exponent.
                    sv = [
                        fx.Float32(sa[j][t][e])
                        for j in range(TPW)
                        for t in range(2)
                        for e in range(4)
                    ]
                    # Only the chunk's last step can hold keys past its end: a uniform branch.
                    if bpos + fx.Int32(BI) > end:
                        _keep_branch()
                        kb = bpos + 4 * lg
                        sv = [
                            (kb + fx.Int32(16 * ((i % 8) // 4) + i % 4) < end).select(
                                sv[i], fx.Float32(NEGBIG)
                            )
                            for i in range(8 * TPW)
                        ]
                    # The running sum stays a per-lane partial, reduced after the loop; the cross-lane max runs only
                    # when a ballot on the lane-local maxima finds a head that gained more than TAU.
                    mr = [fx.Float32(st[2 * j]) for j in range(TPW)]
                    sr = [fx.Float32(st[2 * j + 1]) for j in range(TPW)]
                    mloc = []
                    for j in range_constexpr(TPW):
                        m = sv[8 * j]
                        for e in range_constexpr(1, 8):
                            m = m.maximumf(sv[8 * j + e])
                        mloc.append(m * scale2)
                    fires = [
                        fx.Int64(rocdl.ballot(T.i64, mloc[j] > mr[j] + fx.Float32(TAU)))
                        != fx.Int64(0)
                        for j in range(TPW)
                    ]
                    mnew = list(mr)
                    alph = [fx.Float32(1.0) for _ in range(TPW)]
                    srs = list(sr)
                    if functools.reduce(lambda x, y: x | y, fires):
                        _keep_branch()
                        red = []
                        for j in range_constexpr(TPW):
                            o = _swap(mloc[j], False)
                            m = o[0].maximumf(o[1])
                            o = _swap(m, True)
                            red.append(o[0].maximumf(o[1]))
                        mnew = [
                            fires[j].select(mr[j].maximumf(red[j]), mr[j])
                            for j in range(TPW)
                        ]
                        alph = [
                            fmath.exp2(mr[j] - mnew[j], fastmath="afn")
                            for j in range(TPW)
                        ]
                        srs = [sr[j] * alph[j] for j in range(TPW)]
                    nst = []
                    for j in range_constexpr(TPW):
                        tq = uw * TPW + j
                        alpha = alph[j]
                        fx.ptr_store(
                            Vec.from_elements([alpha], Float32),
                            fx.add_offset(abp, par * (NWT * 16) + tq * 16 + lr),
                        )
                        pv = [
                            fmath.exp2(
                                fx.fma(sv[8 * j + e], fx.Float32(scale2), -mnew[j]),
                                fastmath="afn",
                            )
                            for e in range(8)
                        ]
                        pf8 = Vec.from_elements(pv, Float32).to(BFloat16)
                        fx.ptr_store(
                            pf8.bitcast(Int32),
                            fx.add_offset(
                                pbp, par * (NWT * PWORDS) + tq * PWORDS + lane * 4
                            ),
                        )
                        ssum = pv[0]
                        for e in range_constexpr(1, 8):
                            ssum = ssum + pv[e]
                        nst = nst + [mnew[j], srs[j] + ssum]
                    res = yield nst

                fx.barrier()
                for j in range_constexpr(TPW):
                    mrun = fx.Float32(res[2 * j])
                    o = _swap(fx.Float32(res[2 * j + 1]), False)
                    srun = o[0] + o[1]
                    o = _swap(srun, True)
                    srun = o[0] + o[1]
                    nonempty = srun > fx.Float32(0.0)
                    inv = nonempty.select(fx.Float32(1.0) / srun, fx.Float32(0.0))
                    lsev = nonempty.select(
                        (mrun + fmath.log2(srun.maximumf(fx.Float32(1.0e-38)))) * LN2,
                        fx.Float32(NEGBIG),
                    )
                    hq = (uw * TPW + j) * 16 + lr
                    fx.ptr_store(
                        Vec.from_elements([inv], Float32), fx.add_offset(ibp, hq)
                    )
                    if lane < fx.Int32(16):
                        fx.ptr_store(
                            Vec.from_elements([lsev], Float32),
                            fx.add_offset(fx.get_iter(pl_t), b * NHEAD + hq),
                        )
                fx.barrier()
            else:
                # Value waves run PV(it - 1). Waves NQW and NWT - 1 share the SIMD that runs no logits, so they take
                # PDV value tiles and the other three PDV - 1, evening out the MFMA work of the SIMDs.
                vw = uw - fx.Int32(NQW)
                if (vw == fx.Int32(0)) | (vw == fx.Int32(NWT - NQW - 1)):
                    pn0 = (vw == fx.Int32(0)).select(
                        fx.Int32(0), fx.Int32(DV // 16 - PDV)
                    )
                    poffs = pv_offsets(pn0, PDV)
                    # Pieces NW6 KTH + j7 + KTH7 c of every key.
                    j7 = lane // BI + (vw == fx.Int32(0)).select(
                        fx.Int32(0), fx.Int32(KTH7 // 2)
                    )
                    sb7 = [
                        kk * 16
                        + (NW6 * KTH // 2 + j7 // 2) * (BLK // 2)
                        + (((j7 % 2) * 2 + h) ^ swk) * 4
                        for h in range(2)
                    ]
                    go7 = (NW6 * KTH + j7) * 4
                    LS7 = (KTH7 // 2) * (BLK // 2)
                    s0 = slot_at(pos0 + kk)
                    s1 = slot_at(pos0 + BI + kk)
                    s2 = slot_at(pos0 + 2 * BI + kk)
                    w0 = [gload(s0, go7, 4 * KTH7, c) for c in range(NW7)]
                    w1 = [gload(s1, go7, 4 * KTH7, c) for c in range(NW7)]
                    for c in range_constexpr(NW7):
                        store_piece(w0, sb7, LS7, fx.Int32(0), c)
                    NA7 = NQT * PDV
                    init = [Vec.filled(4, 0.0, Float32) for _ in range(NA7)] + w1 + [s2]
                    for it, st in range(
                        fx.Int32(0), nsteps + fx.Int32(1), fx.Int32(1), init=init
                    ):
                        acc = [Vec(st[n]) for n in range(NA7)]
                        words = [st[NA7 + c] for c in range(NW7)]
                        slot_next = fx.Int32(st[NA7 + NW7])
                        itv = fx.Int32(it)
                        bpos = pos0 + itv * BI
                        prv = (itv + fx.Int32(2)) % fx.Int32(3)
                        nxt = (itv + fx.Int32(1)) % fx.Int32(3)
                        ppar = fx.Int32(1) - (itv & fx.Int32(1))
                        fx.barrier()
                        acc = pv_step(acc, poffs, prv * TILE, ppar)
                        rocdl.sched_barrier(0)
                        gout = conv_loop_part(
                            words, sb7, LS7, nxt * (TILE // 2), slot_next, go7, 4 * KTH7
                        )
                        gout = gout + [slot_at(bpos + 3 * BI + kk)]
                        res = yield acc + gout

                    acc = [Vec(res[n]) for n in range(NA7)]
                    fx.barrier()
                    store_out(acc, pn0, PDV)
                else:
                    pn0 = fx.Int32(PDV) + (vw - fx.Int32(1)) * (PDV - 1)
                    poffs = pv_offsets(pn0, PDV - 1)
                    NA = NQT * (PDV - 1)
                    # Pieces jj + KTH c (c < NW6) of every key, KTH threads a key.
                    sb6 = [
                        kk * 16 + jj // 2 * (BLK // 2) + (((jj % 2) * 2 + h) ^ swk) * 4
                        for h in range(2)
                    ]
                    go6 = jj * 4
                    LS6 = (KTH // 2) * (BLK // 2)
                    s0 = slot_at(pos0 + kk)
                    s1 = slot_at(pos0 + BI + kk)
                    s2 = slot_at(pos0 + 2 * BI + kk)
                    w0 = [gload(s0, go6, 4 * KTH, c) for c in range(NW6)]
                    w1 = [gload(s1, go6, 4 * KTH, c) for c in range(NW6)]
                    for c in range_constexpr(NW6):
                        store_piece(w0, sb6, LS6, fx.Int32(0), c)
                    init = [Vec.filled(4, 0.0, Float32) for _ in range(NA)] + w1 + [s2]
                    for it, st in range(
                        fx.Int32(0), nsteps + fx.Int32(1), fx.Int32(1), init=init
                    ):
                        acc = [Vec(st[n]) for n in range(NA)]
                        words = [st[NA + c] for c in range(NW6)]
                        slot_next = fx.Int32(st[NA + NW6])
                        itv = fx.Int32(it)
                        bpos = pos0 + itv * BI
                        prv = (itv + fx.Int32(2)) % fx.Int32(3)
                        nxt = (itv + fx.Int32(1)) % fx.Int32(3)
                        ppar = fx.Int32(1) - (itv & fx.Int32(1))
                        fx.barrier()
                        # The next step's keys into tile it + 1 (fp8 -> bf16), then the gather two steps ahead.
                        gout = conv_loop_part(
                            words, sb6, LS6, nxt * (TILE // 2), slot_next, go6, 4 * KTH
                        )
                        gout = gout + [slot_at(bpos + 3 * BI + kk)]
                        rocdl.sched_barrier(0)
                        acc = pv_step(acc, poffs, prv * TILE, ppar)
                        res = yield acc + gout

                    acc = [Vec(res[n]) for n in range(NA)]
                    fx.barrier()
                    store_out(acc, pn0, PDV - 1)

    @flyc.kernel
    def comb_kernel(po_t, pl_t, mt_t, out_t, lse_t):
        tid = fx.thread_idx.x
        head = fx.Int32(fx.block_idx.x)
        row = fx.Int32(fx.block_idx.y)
        lds = fx.SharedAllocator().allocate(CShared).peek()
        krm = lds.part.ptr
        scrp = lds.scr.ptr

        mt = Vec(fx.ptr_load(fx.add_offset(fx.get_iter(mt_t), row * 2), T.i32x2))
        cb = fx.Int32(mt[0])
        nl = fx.Int32(mt[1])

        msl = tid // 64
        mln = tid % 64
        dim = mln * CPT
        plp = fx.get_iter(pl_t)
        mpo = fx.get_iter(po_t)
        rbase = cb * NHEAD
        negb = fx.Float32(NEGBIG)
        zerof = fx.Float32(0.0)

        def slot(i):
            """Address-safe chunk index for a possibly out of range trip."""
            ok = i < nl
            ii = ok.select(i, fx.Int32(0))
            return ok, rbase + ii * NHEAD + head

        # Each wave takes every MSLICE-th chunk: its own max, then its own
        # scaled sum; the waves are flash-merged through LDS below.
        mcur = negb
        for ib in range(0, nl, MSLICE * CUNR):
            for u in range_constexpr(CUNR):
                ok, off = slot(ib + msl + fx.Int32(MSLICE * u))
                lv = fx.ptr_load(fx.add_offset(plp, off))
                mcur = mcur.maximumf(ok.select(lv, negb))

        ssum = zerof
        macc = Vec.filled(CPT, 0.0, Float32)
        for ib in range(0, nl, MSLICE * CUNR):
            for u in range_constexpr(CUNR):
                ok, off = slot(ib + msl + fx.Int32(MSLICE * u))
                lv = fx.ptr_load(fx.add_offset(plp, off))
                sc = ok.select(fmath.exp2((lv - mcur) * LOG2E), zerof)
                ov = Vec(fx.ptr_load(fx.add_offset(mpo, off * DV + dim), T.bf16x8)).to(
                    Float32
                )
                macc = Vec(fx.fma(ov, Vec.from_elements([sc] * CPT, Float32), macc))
                ssum = ssum + sc

        if mln == fx.Int32(0):
            fx.ptr_store(Vec.from_elements([mcur], Float32), fx.add_offset(scrp, msl))
            fx.ptr_store(
                Vec.from_elements([ssum], Float32), fx.add_offset(scrp, MSLICE + msl)
            )
        fx.ptr_store(macc.bitcast(Int32), fx.add_offset(krm, tid * CPT))
        fx.barrier()

        if msl == fx.Int32(0):
            mv = Vec(fx.ptr_load(scrp, T.f32x4))
            sv = Vec(fx.ptr_load(fx.add_offset(scrp, MSLICE), T.f32x4))
            mtop = fx.Float32(mv[0])
            for k in range_constexpr(1, MSLICE):
                mtop = mtop.maximumf(fx.Float32(mv[k]))
            tot = zerof
            acc8 = Vec.filled(CPT, 0.0, Float32)
            for k in range_constexpr(MSLICE):
                wk = fmath.exp2((fx.Float32(mv[k]) - mtop) * LOG2E)
                tot = tot + wk * fx.Float32(sv[k])
                part = Vec(
                    fx.ptr_load(
                        fx.add_offset(krm, (k * 64 + mln) * CPT), T.vec(CPT, T.i32)
                    )
                ).bitcast(Float32)
                acc8 = Vec(fx.fma(part, Vec.from_elements([wk] * CPT, Float32), acc8))
            live = mtop > fx.Float32(-1.0e29)
            lsef = mtop + fmath.log2(tot.maximumf(fx.Float32(1.0e-38))) * LN2
            mul = live.select(vscale / tot.maximumf(fx.Float32(1.0e-38)), zerof)
            fx.ptr_store(
                Vec(
                    fx.fma(
                        acc8,
                        Vec.from_elements([mul] * CPT, Float32),
                        Vec.filled(CPT, 0.0, Float32),
                    )
                ).to(BFloat16),
                fx.add_offset(fx.get_iter(out_t), (row * NHEAD + head) * DV + dim),
            )
            if mln == fx.Int32(0):
                fx.ptr_store(
                    Vec.from_elements(
                        [live.select(lsef, fx.Float32(float("-inf")))], Float32
                    ),
                    fx.add_offset(fx.get_iter(lse_t), row * NHEAD + head),
                )

    @flyc.jit
    def launch_all(
        q_t, kv_t, bt_t, ln_t, mt_t, po_t, pl_t, out_t, lse_t, stream: fx.Stream
    ):
        part_kernel(q_t, kv_t, bt_t, ln_t, mt_t, po_t, pl_t).launch(
            grid=(nblk, 1, 1), block=(THREADS, 1, 1), stream=stream
        )
        comb_kernel(po_t, pl_t, mt_t, out_t, lse_t).launch(
            grid=(NHEAD, rows, 1), block=(CTHREADS, 1, 1), stream=stream
        )

    def launch(q, kv_cache, block_table, cache_seqlens, output, lse):
        po = torch.empty((nblk * NHEAD * DV,), dtype=torch.bfloat16, device=q.device)
        pl = torch.empty((nblk * NHEAD,), dtype=torch.float32, device=q.device)
        mt = torch.empty((rows * 2,), dtype=torch.int32, device=q.device)
        launch_all(
            q.view(-1),
            kv_cache.view(torch.int32).view(-1),
            torch.as_strided(block_table, ((rows - 1) * bt_stride + width,), (1,)),
            cache_seqlens.view(-1),
            mt,
            po,
            pl,
            output.view(-1),
            lse.view(-1),
            fx.Stream(torch.cuda.current_stream()),
        )

    return launch


def run(
    *,
    q,
    kv_cache,
    sparse_indices,
    sparse_lens,
    extra_kv_cache,
    extra_sparse_indices,
    extra_sparse_lens,
    block_table,
    cache_seqlens,
    cu_seqlens_k,
    causal,
    head_dim_v,
    sm_scale,
    sinks,
    kv_cache_format,
    kv_scale,
    return_lse,
    kv_cache_layout,
    output,
    lse,
):
    """Write the dense MLA decode of this row batch into output and lse."""
    fn = _build(
        sm_scale,
        kv_scale,
        q.shape[0],
        block_table.shape[1],
        block_table.stride(0),
        q.device.index,
    )
    fn(q, kv_cache, block_table, cache_seqlens, output, lse)
