"""FlyDSL dense MLA decode over a paged fp8 KV pool for K3's decode (96 heads, page size 1), rows cut by cu_seqlens_k.
One CTA per chunk of up to MAXSEG row segments, its logit and value waves a step apart over rotating bf16 LDS tiles;
a combine kernel merges each row's partials in chunk order."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import BFloat16, Float32, Int32, T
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
CPT = DV // 64
CSL = 4  # combine: column slices of a head, one wave each, and chunk groups of a wave
CUNR = 4  # combine: partial loads in flight a lane
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
NEGBIG = -1.0e30
MINIT = -1.0e20
TAU = 8.0  # rescale threshold (log2 units): P may reach 2^TAU between rescales
PLA = 2  # value-GEMM tile reads in flight ahead of their MFMA
QLA = 3  # logit-GEMM tile reads in flight ahead of their MFMA
MAXSEG = 3  # row segments of a chunk compiled straight-line
SEGC = 15  # phantom steps a row segment is charged in the chunk split: its fixed start and flush cost
SPANROWS = 44  # fewest rows compiled with row-spanning chunks
SPANMIN = 12  # steps the row-spanning split must save to be used
SEGF = 9  # Int32 fields of a segment-table entry, padded to SEGQ 16-byte words
SEGQ = (SEGF + 3) // 4
ROWRED = (0xB1, 0x4E, 0x141, 0x140)  # DPP xor 1, xor 2, row mirror, row half mirror
ROWSHR = 0x110  # DPP row_shr:0
ROWROR8 = 0x128  # DPP row_ror:8

_ROUNDS = ((64, 1), (80, 3))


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


@functools.cache
def _build(sm_scale, kv_scale, rows, width, dev):
    """Compile the partial and combine kernels for one row count and table shape."""
    ncu = torch.cuda.get_device_properties(dev).multi_processor_count
    nblk = _rounds(rows) * ncu
    while nblk <= rows:
        nblk += ncu
    NGRP = (rows + 63) // 64

    @fx.struct
    class Shared:
        """LDS: three key tiles rotating by step; P and the rescale factors (two parities each), 1 / sum per head,
        and the row-spanning split's per-row (virtual start, steps, live length, first entry) and segment table.
        """

        vt: fx.Array[BFloat16, 3 * TILE, 16]
        pb: fx.Array[Int32, 2 * NWT * PWORDS, 16]
        ab: fx.Array[Float32, 2 * NWT * 16, 16]
        ib: fx.Array[Float32, NHEAD, 16]
        ri: fx.Array[Int32, 4 * 64 * NGRP, 16]
        sg: fx.Array[Int32, SEGQ * 4 * 64 * NGRP, 16]

    tmax = rows * ((width + BI - 1) // BI)
    # S = ceil(steps / (grid - rows)) always fits; hi - lo <= tot rows / (nblk (nblk - rows)) + 1 for any
    # tot <= tmax, so the bisection covers just that range.
    span = 2 + tmax * rows // (nblk * (nblk - rows))
    NBIS = 1
    while (1 << NBIS) <= span:
        NBIS += 1
    NSLOT = nblk + rows  # chunk b's segment of row r is slot r + b
    # Below SPANROWS rows the row-aligned split's imbalance costs less than a segment switch and its planning.
    SPANS = rows >= SPANROWS

    scale2 = float(sm_scale) * float(kv_scale) * LOG2E
    vscale = float(kv_scale)

    def _dpp(x, ctrl):
        """Lane value of x under DPP control ctrl (every lane's source valid, else 0)."""
        xi = fx.Int32(x).ir_value()
        z = fx.Int32(0).ir_value()
        return fx.Int32(rocdl.update_dpp(T.i32, z, xi, ctrl, 0xF, 0xF, True))

    def _iswap(x, wide):
        """Lane value of x plus that of lane ^ 16 (wide: ^ 32), by one permlane swap."""
        xi = fx.Int32(x).ir_value()
        op = rocdl.permlane32_swap if wide else rocdl.permlane16_swap
        st = op(_llvm.StructType.get_literal([T.i32, T.i32]), xi, xi, False, False)
        return fx.Int32(_llvm.extractvalue(T.i32, st, [0])) + fx.Int32(_llvm.extractvalue(T.i32, st, [1]))

    def _wsum(x):
        """Sum of the Int32 x over the 64 lanes of the wave, as a scalar: DPP quad xors and row mirrors reduce each
        16-lane row, two permlane swaps the rows."""
        for ctrl in ROWRED:
            x = x + _dpp(x, ctrl)
        x = _iswap(x, False)
        x = _iswap(x, True)
        return _uni(x)

    def _uni(x):
        """A wave-uniform Int32 moved to a scalar register."""
        return fx.Int32(rocdl.readfirstlane(T.i32, x))

    def _lane(x, l):
        """x of lane l (a scalar) as a scalar."""
        return fx.Int32(rocdl.readlane(T.i32, fx.Int32(x).ir_value(), fx.Int32(l).ir_value()))

    def _first_lane(mask):
        """The lowest lane set in a ballot mask, as a scalar."""
        lo = _arith.trunci(T.i32, _llvm.intr_cttz(mask, False, results=[T.i64]))
        return _uni(fx.Int32(lo) & fx.Int32(63))

    def _xscan(x, lane):
        """Exclusive prefix sum of the Int32 x over the wave's lanes, and the wave total as a scalar: DPP row scans,
        then the row totals read out of lanes 15, 31, 47, 63."""
        lr16 = lane % 16
        pre = x
        for sh in (1, 2, 4, 8):
            rem = _dpp(pre, ROWSHR + sh)
            pre = (lr16 >= fx.Int32(sh)).select(pre + rem, pre)
        rt = [_lane(pre, 16 * k + 15) for k in range(4)]
        pre = (
            pre
            + (lane >= fx.Int32(16)).select(rt[0], fx.Int32(0))
            + (lane >= fx.Int32(32)).select(rt[1], fx.Int32(0))
            + (lane >= fx.Int32(48)).select(rt[2], fx.Int32(0))
        )
        return pre - x, rt[0] + rt[1] + rt[2] + rt[3]

    def _plan(ln_p, lane):
        """Each wave's own chunking (lane l holds rows l + 64 g): chunks of S steps, S the smallest whose chunk count
        fits the grid. Returns the per-row state, the bisection's bounds on S and its round count; the kernel runs
        the rounds with _fits and places its chunk with _place."""
        lcs = []
        sts = []
        oks = []
        rts = []
        tot = fx.Int32(0)
        for g in range_constexpr(NGRP):
            r = lane + fx.Int32(64 * g)
            ok = r < fx.Int32(rows)
            rs = ok.select(r, fx.Int32(0))
            rt = fx.Int32(fx.ptr_load(fx.add_offset(ln_p, rs)))
            ln = fx.ptr_load(fx.add_offset(ln_p, rs + fx.Int32(1))) - rt
            lc = (ln > fx.Int32(width)).select(fx.Int32(width), ln)
            lc = (lc < fx.Int32(0)).select(fx.Int32(0), lc)
            lc = ok.select(lc, fx.Int32(0))
            st = (lc + fx.Int32(BI - 1)) // BI
            lcs.append(lc)
            sts.append(st)
            oks.append(ok)
            rts.append(rt)
            tot = tot + st
        tot = _wsum(tot)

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
        # Bisection rounds: floor(log2(hi - lo)) + 1 halvings take [lo, hi] to one candidate.
        dlh = hi - lo
        nr = fx.Int32(0)
        for k in range_constexpr(NBIS):
            nr = nr + (dlh >= fx.Int32(1 << k)).select(fx.Int32(1), fx.Int32(0))
        return (lcs, oks, rts, chunks), lo, hi, nr

    def _fits(pl, s):
        """Whether chunks of s steps fit the grid."""
        cs = pl[3](s)
        n = cs[0]
        for g in range_constexpr(1, NGRP):
            n = n + cs[g]
        return _wsum(n) <= fx.Int32(nblk)

    def _place(pl, stp, b, lane):
        """Chunk b's row, the row's first chunk, its chunk count and live length, the chunk length in keys, the
        chunk count and the row's first table entry, for chunks of stp steps."""
        lcs, _, rts, chunks = pl
        cs = chunks(stp)
        # Chunk counts prefixed in row order, lane-major within each group of 64 rows.
        base = fx.Int32(0)
        row = fx.Int32(0)
        cbase = fx.Int32(0)
        crow = fx.Int32(0)
        lrow = fx.Int32(0)
        rowt = fx.Int32(0)
        anyh = fx.Int32(0)
        for g in range_constexpr(NGRP):
            ex, gt = _xscan(cs[g], lane)
            ex = base + ex
            hit = (b >= ex).select((b < ex + cs[g]).select(fx.Int32(1), fx.Int32(0)), fx.Int32(0))
            hb = hit != fx.Int32(0)
            row = row + hb.select(lane + fx.Int32(64 * g), fx.Int32(0))
            cbase = cbase + hb.select(ex, fx.Int32(0))
            crow = crow + hb.select(cs[g], fx.Int32(0))
            lrow = lrow + hb.select(lcs[g], fx.Int32(0))
            rowt = rowt + hb.select(rts[g], fx.Int32(0))
            anyh = anyh + hit
            base = base + gt
        # At most one lane of one group holds chunk b: read its values out of that lane.
        hl = _first_lane(rocdl.ballot(T.i64, anyh != fx.Int32(0)))
        row = _lane(row, hl)
        cbase = _lane(cbase, hl)
        crow = _lane(crow, hl)
        lrow = _lane(lrow, hl)
        rowt = _lane(rowt, hl)
        cnum = _uni(base)
        return row, cbase, crow, lrow, stp * BI, cnum, rowt

    def _swap(x, wide):
        """The pair (x, x of lane ^ 16) (wide: ^ 32) in some order, in every lane, by one permlane swap."""
        xi = fx.Float32(x).bitcast(Int32).ir_value()
        op = rocdl.permlane32_swap if wide else rocdl.permlane16_swap
        st = op(_llvm.StructType.get_literal([T.i32, T.i32]), xi, xi, False, False)
        return [fx.Int32(_llvm.extractvalue(T.i32, st, [k])).bitcast(Float32) for k in range(2)]

    @flyc.kernel
    def part_kernel(q_t, kv_t, bt_t, ln_t, mt_t, po_t, pl_t, out_t, lse_t):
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

        # The row-aligned split: the fewest steps S whose chunks of S steps, each in one row, fit the grid.
        pl, blo, bhi, nr = _plan(fx.get_iter(ln_t), lane)
        for _, bs in range(fx.Int32(0), nr, fx.Int32(1), init=[blo, bhi]):
            lo_ = fx.Int32(bs[0])
            hi_ = fx.Int32(bs[1])
            mid = (lo_ + hi_) // 2
            fit = _fits(pl, mid)
            bres = yield [fit.select(lo_, mid + fx.Int32(1)), fit.select(mid, hi_)]
        S = fx.Int32(bres[1])
        orow, ocbase, ocrow, oln, och, ocnum, orowt = _place(pl, S, b, lane)

        def aligned_seg():
            """The row-aligned split's segment: (row, first slot, slot count, place, slot, key start, key end, steps,
            first entry)."""
            osp = b - ocbase
            op0 = osp * och
            oen = op0 + och
            oen = (oen > oln).select(oln, oen)
            osn = oen - op0
            osn = (osn < fx.Int32(0)).select(fx.Int32(0), osn)
            osteps = (osn + fx.Int32(BI - 1)) // BI
            return orow, ocbase, ocrow, osp, b, op0, oen, osteps, orowt

        if const_expr(SPANS):
            rip = lds.ri.ptr
            # Rows back to back in a virtual step space, each its live steps (at least one) after SEGC phantom steps
            # that charge a chunk the fixed cost of starting a row; chunk b takes virtual steps [b A, (b + 1) A).
            vbase = fx.Int32(0)
            grp = []
            lcs, oks, rts, _ = pl
            for g in range_constexpr(NGRP):
                ok, rt, lc = oks[g], rts[g], lcs[g]
                stp = (lc + fx.Int32(BI - 1)) // BI
                stp = (stp < fx.Int32(1)).select(fx.Int32(1), stp)
                cost = ok.select(stp + fx.Int32(SEGC), fx.Int32(0))
                ex, gt = _xscan(cost, lane)
                grp.append((ok, rt, lc, stp, vbase + ex + fx.Int32(SEGC)))
                vbase = vbase + gt
            A = (vbase + fx.Int32(nblk - 1)) // nblk
            A = (A < fx.Int32(MINSTEPS)).select(fx.Int32(MINSTEPS), A)
            spans = A + fx.Int32(SPANMIN) <= S
            vlo = b * A
            vhi = vlo + A
            nseg = fx.Int32(0)
            r0 = fx.Int32(0)
            for g in range_constexpr(NGRP - 1, -1, -1):
                ok, rt, lc, stp, rsr = grp[g]
                hit = ok & (rsr < vhi) & (rsr + stp > vlo)
                hmask = rocdl.ballot(T.i64, hit)
                r0 = (fx.Int64(hmask) != fx.Int64(0)).select(_first_lane(hmask) + fx.Int32(64 * g), r0)
                nseg = nseg + _wsum(hit.select(fx.Int32(1), fx.Int32(0)))
                if (uw == fx.Int32(0)) & ok:
                    fx.ptr_store(
                        Vec.from_elements([rsr, stp, lc, rt], Int32),
                        fx.add_offset(rip, (lane + fx.Int32(64 * g)) * 4),
                    )
            fx.barrier()
            # At most MAXSEG segments a chunk, else the row-aligned split: rows r .. r + MAXSEG share a chunk iff row r
            # ends in or past the chunk where row r + MAXSEG starts.
            nbad = fx.Int32(0)
            for g in range_constexpr(NGRP):
                ok, rt, lc, stp, rsr = grp[g]
                rn = lane + fx.Int32(64 * g + MAXSEG)
                okn = ok & (rn < fx.Int32(rows))
                nx = fx.Int32(fx.ptr_load(fx.add_offset(rip, okn.select(rn, fx.Int32(0)) * 4)))
                over = okn & ((rsr + stp - fx.Int32(1)) // A >= nx // A)
                nbad = nbad + _wsum(over.select(fx.Int32(1), fx.Int32(0)))
            spans = spans & (nbad == fx.Int32(0))
            nseg = spans.select(nseg, (b < ocnum).select(fx.Int32(1), fx.Int32(0)))

            def seg_lane(k):
                """Segment k (per lane) of this chunk: its row, the row's first slot and slot count, this slot's place in
                the row, the slot, the key range in the row, its step count and the row's first table entry.
                """
                r = r0 + k
                inf = Vec(fx.ptr_load(fx.add_offset(rip, r * 4), T.i32x4))
                rsr = fx.Int32(inf[0])
                stp = fx.Int32(inf[1])
                lc = fx.Int32(inf[2])
                rt = fx.Int32(inf[3])
                a0 = (vlo > rsr).select(vlo, rsr) - rsr
                e0 = (vhi < rsr + stp).select(vhi, rsr + stp) - rsr
                p0 = a0 * BI
                en = e0 * BI
                en = (en > lc).select(lc, en)
                sn = en - p0
                sn = (sn < fx.Int32(0)).select(fx.Int32(0), sn)
                i0 = rsr // A
                i1 = (rsr + stp - fx.Int32(1)) // A
                steps = (sn + fx.Int32(BI - 1)) // BI
                new = (
                    r,
                    r + i0,
                    i1 - i0 + fx.Int32(1),
                    b - i0,
                    r + b,
                    p0,
                    en,
                    steps,
                    rt,
                )
                return [spans.select(x, y) for x, y in zip(new, aligned_seg())]

            # The segment table, so that only the segment count stays live past the split.
            sgp = lds.sg.ptr
            if uw == fx.Int32(0):
                for g in range_constexpr(NGRP):
                    k = lane + fx.Int32(64 * g)
                    if k < nseg:
                        w = seg_lane(k) + [fx.Int32(0)] * (SEGQ * 4 - SEGF)
                        for q in range_constexpr(SEGQ):
                            fx.ptr_store(
                                Vec.from_elements(w[4 * q : 4 * q + 4], Int32),
                                fx.add_offset(sgp, k * (SEGQ * 4) + 4 * q),
                            )
            fx.barrier()

            def seg_info(kseg):
                """Segment kseg's (row, first slot, slot count, place, slot, key start, key end, steps, first entry)."""
                w = []
                for q in range_constexpr(SEGQ):
                    v = Vec(
                        fx.ptr_load(
                            fx.add_offset(sgp, fx.Int32(kseg) * (SEGQ * 4) + 4 * q),
                            T.i32x4,
                        )
                    )
                    w = w + [_uni(fx.Int32(v[e])) for e in range(4)]
                return tuple(w[:SEGF])

        else:
            nseg = (b < ocnum).select(fx.Int32(1), fx.Int32(0))

            def seg_info(kseg):
                """The chunk's one segment."""
                return aligned_seg()

        def seg_body(kseg):
            """Segment kseg: its partial, or for a row's only slot its output."""
            row, cbase, crow, sp, slot, pos0, end, nsteps, rowt = seg_info(kseg)
            # The previous segment's staged partial is consumed before this one's tiles overwrite it.
            fx.barrier()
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
                kq * 32 + (((fx.Int32(2 * p) + (lane % 4) // 2) ^ _swz(kq)) * 8) + (lane % 2) * 4
                for p in range(2)
            ]
            one_f = fx.Float32(1.0).ir_value()

            lastk = end - fx.Int32(1)
            lastk = (lastk < fx.Int32(0)).select(fx.Int32(0), lastk)

            def slot_at(spos):
                """Table entry of the key at spos, or of the chunk's last key past its end (its logit is masked)."""
                return fx.ptr_load(fx.add_offset(btp, rowt + (spos < end).select(spos, lastk)))

            def gload(sidx, goff, gstr, c):
                """Piece c of this thread's 16-byte fp8 pieces of pool row sidx: int32 offset goff + gstr c."""
                return fx.ptr_load(fx.add_offset(kvp, sidx * KWORDS + goff + c * gstr), T.i32x4)

            def store_piece(words, sb, lstr, ioff, c):
                """Store piece c (bf16, converted from fp8 words[c]) at int32 offsets sb[h] + lstr c + ioff."""
                v = Vec(words[c])
                f = []
                for w4 in range_constexpr(4):
                    w = fx.Int32(v[w4]).ir_value()
                    for sel in (False, True):
                        pk = Vec(rocdl.cvt_scalef32_pk_bf16_fp8(T.vec(2, T.bf16), w, one_f, sel))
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
                    offs.append(((n & fx.Int32(1)) == fx.Int32(0)).select(trb[0], trb[1]) + (n // 2) * BLK)
                return offs

            def pv_read(off, base):
                halves = []
                for t in range_constexpr(2):
                    src = fx.make_view(fx.add_offset(vp, off + base + t * (BLK // 2)), tr_layout)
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
                    a_h = fx.Float32(fx.ptr_load(fx.add_offset(abp, ppar * (NWT * 16) + 16 * h + lr)))
                    p_h = Vec(
                        fx.ptr_load(
                            fx.add_offset(pbp, ppar * (NWT * PWORDS) + h * PWORDS + lane * 4),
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
                        acc[ndv * h + d] = Vec(rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [vb[d], ph, aa[d]]))
                        rocdl.sched_barrier(0)
                return acc

            nm1 = (nsteps > fx.Int32(0)).select(nsteps - fx.Int32(1), fx.Int32(0))

            def pv_only(acc, poffs, itv):
                """Step itv of a value wave without conversion: PV(itv - 1) only."""
                fx.barrier()
                return pv_step(
                    acc,
                    poffs,
                    ((itv + fx.Int32(2)) % fx.Int32(3)) * TILE,
                    fx.Int32(1) - (itv & fx.Int32(1)),
                )

            def store_out(acc, n0, ndv):
                """Stage the normalized bf16 partial in LDS (row-major by head, 16-byte chunks XOR-swizzled by head):
                lane holds head 16h + lr, value dims 16 (n0 + d) + 4lg .. +4."""
                for h in range_constexpr(NQT):
                    ivh = fx.Float32(fx.ptr_load(fx.add_offset(ibp, 16 * h + lr)))
                    hrow = fx.Int32(16 * h) + lr
                    for d in range_constexpr(ndv):
                        vals = Vec.from_elements(
                            [fx.Float32(acc[ndv * h + d][e]) * ivh for e in range(4)],
                            Float32,
                        ).to(BFloat16)
                        chk = (n0 + fx.Int32(d)) * 2 + lg // 2
                        off = hrow * (DV // 2) + (chk ^ ((lr % 8) * 2)) * 4 + (lg % 2) * 2
                        fx.ptr_store(vals.bitcast(Int32), fx.add_offset(vi, off))

            def staged(u):
                """16-byte chunk u of the staged partial, in head-major order."""
                hrow = u // (DV // 8)
                chk = u % (DV // 8)
                return fx.ptr_load(
                    fx.add_offset(vi, hrow * (DV // 2) + (chk ^ ((hrow % 8) * 2)) * 4),
                    T.i32x4,
                )

            def flush_out():
                """Every thread copies 16-byte chunks of the staged partial to global, contiguous across lanes."""
                pop = fx.get_iter(po_t)
                obase = slot * (NHEAD * DV)
                for k in range_constexpr(NHEAD * DV // 8 // THREADS):
                    u = tid + fx.Int32(k * THREADS)
                    fx.ptr_store(
                        Vec(staged(u)).bitcast(BFloat16),
                        fx.add_offset(pop, obase + u * 8),
                    )

            if uw < fx.Int32(NQW):
                qp = fx.get_iter(q_t)
                qv = []
                for j in range_constexpr(TPW):
                    qbase = (row * NHEAD + (uw * TPW + j) * 16 + lr) * DQK + 8 * lg
                    qv.append(
                        [fx.ptr_load(fx.add_offset(qp, qbase + 32 * ks), T.bf16x8) for ks in range(QBLK)]
                    )
                # The Q loads land before the loop, so the waitcnt pass emits no vmcnt waits inside it.
                rocdl.s_waitcnt(vmcnt=0)
                init = []
                for j in range_constexpr(TPW):
                    init = init + [fx.Float32(MINIT), fx.Float32(0.0)]

                def kread(kbase, i):
                    """K-tile read i of the 2 QBLK half blocks of 16 keys, the tile's lane offset at kbase."""
                    return fx.ptr_load(
                        fx.add_offset(vp, kbase + (i // 2) * BLK + (i % 2) * (BLK // 2)),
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
                    sa = [[Vec.filled(4, 0.0, Float32), Vec.filled(4, 0.0, Float32)] for _ in range(TPW)]
                    kbase = qkb + cur * TILE
                    kvs = [kread(kbase, i) for i in range(QLA)]
                    rocdl.sched_barrier(0)
                    for i in range_constexpr(2 * QBLK):
                        t = i % 2
                        for j in range_constexpr(TPW):
                            sa[j][t] = Vec(
                                rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [kvs[i], qv[j][i // 2], sa[j][t]])
                            )
                        if i + QLA < 2 * QBLK:
                            kvs.append(kread(kbase, i + QLA))
                        rocdl.sched_barrier(0)
                    # Raw logits; the scale is applied by the max (exact: scale2 > 0) and folded into the exponent.
                    sv = [fx.Float32(sa[j][t][e]) for j in range(TPW) for t in range(2) for e in range(4)]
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
                        fx.Int64(rocdl.ballot(T.i64, mloc[j] > mr[j] + fx.Float32(TAU))) != fx.Int64(0)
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
                        mnew = [fires[j].select(mr[j].maximumf(red[j]), mr[j]) for j in range(TPW)]
                        alph = [fmath.exp2(mr[j] - mnew[j], fastmath="afn") for j in range(TPW)]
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
                            fx.add_offset(pbp, par * (NWT * PWORDS) + tq * PWORDS + lane * 4),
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
                    fx.ptr_store(Vec.from_elements([inv], Float32), fx.add_offset(ibp, hq))
                    if lane < fx.Int32(16):
                        if crow == fx.Int32(1):
                            fx.ptr_store(
                                Vec.from_elements(
                                    [nonempty.select(lsev, fx.Float32(float("-inf")))],
                                    Float32,
                                ),
                                fx.add_offset(fx.get_iter(lse_t), row * NHEAD + hq),
                            )
                        else:
                            fx.ptr_store(
                                Vec.from_elements([lsev], Float32),
                                fx.add_offset(fx.get_iter(pl_t), slot * NHEAD + hq),
                            )
                fx.barrier()
                # The value waves stage the partial in LDS between these two barriers; the asm keeps them distinct.
                _keep_branch()
                fx.barrier()
            else:
                # Value waves run PV(it - 1). Waves NQW and NWT - 1 share the SIMD that runs no logits, so they take
                # PDV value tiles and the other three PDV - 1, evening out the MFMA work of the SIMDs.
                vw = uw - fx.Int32(NQW)
                if (vw == fx.Int32(0)) | (vw == fx.Int32(NWT - NQW - 1)):
                    pn0 = (vw == fx.Int32(0)).select(fx.Int32(0), fx.Int32(DV // 16 - PDV))
                    poffs = pv_offsets(pn0, PDV)
                    # Pieces NW6 KTH + j7 + KTH7 c of every key.
                    j7 = lane // BI + (vw == fx.Int32(0)).select(fx.Int32(0), fx.Int32(KTH7 // 2))
                    sb7 = [
                        kk * 16 + (NW6 * KTH // 2 + j7 // 2) * (BLK // 2) + (((j7 % 2) * 2 + h) ^ swk) * 4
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
                    # Steps nsteps - 1 and nsteps would convert keys past the chunk: they run PV only, after the loop.
                    for it, st in range(fx.Int32(0), nm1, fx.Int32(1), init=init):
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
                        gout = conv_loop_part(words, sb7, LS7, nxt * (TILE // 2), slot_next, go7, 4 * KTH7)
                        gout = gout + [slot_at(bpos + 3 * BI + kk)]
                        res = yield acc + gout

                    acc = [Vec(res[n]) for n in range(NA7)]
                    if nsteps > fx.Int32(0):
                        acc = pv_only(acc, poffs, nsteps - fx.Int32(1))
                    acc = pv_only(acc, poffs, nsteps)
                    fx.barrier()
                    store_out(acc, pn0, PDV)
                    fx.barrier()
                else:
                    pn0 = fx.Int32(PDV) + (vw - fx.Int32(1)) * (PDV - 1)
                    poffs = pv_offsets(pn0, PDV - 1)
                    NA = NQT * (PDV - 1)
                    # Pieces jj + KTH c (c < NW6) of every key, KTH threads a key.
                    sb6 = [kk * 16 + jj // 2 * (BLK // 2) + (((jj % 2) * 2 + h) ^ swk) * 4 for h in range(2)]
                    go6 = jj * 4
                    LS6 = (KTH // 2) * (BLK // 2)
                    # Gathers run two steps ahead in two register sets, two steps a trip; each step's slot load
                    # issues before its gathers, so waiting on it two steps on leaves the younger gathers in flight.
                    ss = [slot_at(pos0 + k * BI + kk) for k in range(5)]
                    ws = [[gload(ss[k], go6, 4 * KTH, c) for c in range(NW6)] for k in range(3)]
                    for c in range_constexpr(NW6):
                        store_piece(ws[0], sb6, LS6, fx.Int32(0), c)

                    def vstep(itv, acc, words, slot_use):
                        """Step itv: keys of step itv + 1 into tile itv + 1, gathers of step itv + 3, PV(itv - 1)."""
                        prv = (itv + fx.Int32(2)) % fx.Int32(3)
                        nxt = (itv + fx.Int32(1)) % fx.Int32(3)
                        ppar = fx.Int32(1) - (itv & fx.Int32(1))
                        fx.barrier()
                        snew = slot_at(pos0 + itv * BI + 5 * BI + kk)
                        rocdl.sched_barrier(0)
                        gout = conv_loop_part(words, sb6, LS6, nxt * (TILE // 2), slot_use, go6, 4 * KTH)
                        rocdl.sched_barrier(0)
                        acc = pv_step(acc, poffs, prv * TILE, ppar)
                        return acc, gout, snew

                    init = [Vec.filled(4, 0.0, Float32) for _ in range(NA)] + ws[1] + ws[2] + ss[3:]
                    # Two steps a trip up to step nsteps - 2; the last two steps run PV only, as above.
                    for i2, st in range(fx.Int32(0), nm1 // 2, fx.Int32(1), init=init):
                        acc = [Vec(st[n]) for n in range(NA)]
                        wx = [st[NA + c] for c in range(NW6)]
                        wy = [st[NA + NW6 + c] for c in range(NW6)]
                        sx = fx.Int32(st[NA + 2 * NW6])
                        sy = fx.Int32(st[NA + 2 * NW6 + 1])
                        itv = fx.Int32(i2) * 2
                        acc, wx, sx = vstep(itv, acc, wx, sx)
                        acc, wy, sy = vstep(itv + fx.Int32(1), acc, wy, sy)
                        res = yield acc + wx + wy + [sx, sy]

                    acc = [Vec(res[n]) for n in range(NA)]
                    # An even step count leaves step nsteps - 2, whose keys of step nsteps - 1 are live.
                    if (nm1 & fx.Int32(1)) != fx.Int32(0):
                        acc, _, _ = vstep(
                            nm1 - fx.Int32(1),
                            acc,
                            [res[NA + c] for c in range(NW6)],
                            fx.Int32(res[NA + 2 * NW6]),
                        )
                    if nsteps > fx.Int32(0):
                        acc = pv_only(acc, poffs, nsteps - fx.Int32(1))
                    acc = pv_only(acc, poffs, nsteps)
                    fx.barrier()
                    store_out(acc, pn0, PDV - 1)
                    fx.barrier()

            ofp = fx.get_iter(out_t)
            if crow == fx.Int32(1):
                # The row's only chunk: its staged partial is the output, and the combine skips the row.
                for k in range_constexpr(NHEAD * DV // 8 // THREADS):
                    u = tid + fx.Int32(k * THREADS)
                    wv = Vec(staged(u)).bitcast(BFloat16)
                    if const_expr(vscale != 1.0):
                        wv = Vec(wv.to(Float32) * Vec.from_elements([fx.Float32(vscale)] * 8, Float32)).to(
                            BFloat16
                        )
                    fx.ptr_store(wv, fx.add_offset(ofp, (row * NHEAD) * DV + u * 8))
            else:
                flush_out()

        # The segments unrolled: a runtime loop would hoist each role's invariants out of it and spill.
        for k in range_constexpr(MAXSEG if SPANS else 1):
            if fx.Int32(k) < nseg:
                seg_body(k)

    def _pair(x, step):
        """The Float32 x of lane and of lane ^ step (8, 16 or 32), in some order: DPP row_ror:8, else a permlane swap."""
        if step == 8:
            return [x, _dpp(fx.Float32(x).bitcast(Int32), ROWROR8).bitcast(Float32)]
        return _swap(x, step == 32)

    def _mix(m, t, acc, step):
        """Merge the (max, sum, unnormalized acc) of lane and lane ^ step: the same bits in both."""
        mo = _pair(m, step)
        mn = mo[0].maximumf(mo[1])
        e = [fmath.exp2((x - mn) * LOG2E) for x in mo]
        to = _pair(t, step)
        ao = [_pair(fx.Float32(acc[i]), step) for i in range(CPT)]
        acc = Vec.from_elements([ao[i][0] * e[0] + ao[i][1] * e[1] for i in range(CPT)], Float32)
        return mn, to[0] * e[0] + to[1] * e[1], acc

    @flyc.kernel
    def comb_kernel(po_t, pl_t, mt_t, out_t, lse_t):
        tid = fx.thread_idx.x
        lane = tid % 64
        sl = tid // 64
        rh = fx.Int32(fx.block_idx.x)
        row = rh // NHEAD
        head = rh - row * NHEAD
        mt = Vec(fx.ptr_load(fx.add_offset(fx.get_iter(mt_t), row * 2), T.i32x2))
        cb = fx.Int32(mt[0])
        nl = fx.Int32(mt[1])
        # A row of one chunk was written by its chunk.
        if nl != fx.Int32(1):
            plp = fx.get_iter(pl_t)
            pop = fx.get_iter(po_t)
            negb = fx.Float32(NEGBIG)
            zerof = fx.Float32(0.0)
            # Wave sl takes columns sl DV / CSL ..; its lane group cg runs an online merge over chunks cg, cg + CSL, ..
            # and the groups meet in a fixed tree, so the merge is the same bits on every run.
            cg = lane // (64 // CSL)
            col = sl * (DV // CSL) + (lane % (64 // CSL)) * CPT
            mrun = negb
            tot = zerof
            acc = Vec.filled(CPT, 0.0, Float32)
            for c0 in range(fx.Int32(0), nl, fx.Int32(CSL * CUNR)):
                oks = []
                lvs = []
                ovs = []
                for k in range_constexpr(CUNR):
                    c = fx.Int32(c0) + fx.Int32(CSL * k) + cg
                    oks.append(c < nl)
                    off = (cb + (c < nl).select(c, fx.Int32(0))) * NHEAD + head
                    lvs.append(fx.ptr_load(fx.add_offset(plp, off)))
                    ovs.append(fx.ptr_load(fx.add_offset(pop, off * DV + col), T.bf16x8))
                lvs = [oks[k].select(fx.Float32(lvs[k]), negb) for k in range(CUNR)]
                mn = mrun
                for k in range_constexpr(CUNR):
                    mn = mn.maximumf(lvs[k])
                a0 = fmath.exp2((mrun - mn) * LOG2E)
                tot = tot * a0
                acc = Vec(acc * Vec.from_elements([a0] * CPT, Float32))
                for k in range_constexpr(CUNR):
                    w = oks[k].select(fmath.exp2((lvs[k] - mn) * LOG2E), zerof)
                    tot = tot + w
                    acc = Vec(
                        fx.fma(
                            Vec(ovs[k]).to(Float32),
                            Vec.from_elements([w] * CPT, Float32),
                            acc,
                        )
                    )
                mrun = mn
            for k in range_constexpr(CSL.bit_length() - 1):
                mrun, tot, acc = _mix(mrun, tot, acc, (64 // CSL) << k)
            live = mrun > fx.Float32(-1.0e29)
            lsef = mrun + fmath.log2(tot.maximumf(fx.Float32(1.0e-38))) * LN2
            mul = live.select(vscale / tot.maximumf(fx.Float32(1.0e-38)), zerof)
            if cg == fx.Int32(0):
                fx.ptr_store(
                    Vec(acc * Vec.from_elements([mul] * CPT, Float32)).to(BFloat16),
                    fx.add_offset(fx.get_iter(out_t), (row * NHEAD + head) * DV + col),
                )
            if tid == fx.Int32(0):
                fx.ptr_store(
                    Vec.from_elements([live.select(lsef, fx.Float32(float("-inf")))], Float32),
                    fx.add_offset(fx.get_iter(lse_t), row * NHEAD + head),
                )

    @flyc.jit
    def launch_all(q_t, kv_t, bt_t, ln_t, mt_t, po_t, pl_t, out_t, lse_t, stream: fx.Stream):
        part_kernel(q_t, kv_t, bt_t, ln_t, mt_t, po_t, pl_t, out_t, lse_t).launch(
            grid=(nblk, 1, 1), block=(THREADS, 1, 1), stream=stream
        )
        comb_kernel(po_t, pl_t, mt_t, out_t, lse_t).launch(
            grid=(rows * NHEAD, 1, 1), block=(64 * CSL, 1, 1), stream=stream
        )
        comb_kernel(po_t, pl_t, mt_t, out_t, lse_t).launch(
            grid=(rows * NHEAD, 1, 1), block=(64 * CSL, 1, 1), stream=stream
        )
        comb_kernel(po_t, pl_t, mt_t, out_t, lse_t).launch(
            grid=(rows * NHEAD, 1, 1), block=(64 * CSL, 1, 1), stream=stream
        )

    def launch(q, kv_cache, block_table, cu_seqlens_k, output, lse):
        po = torch.empty((NSLOT * NHEAD * DV,), dtype=torch.bfloat16, device=q.device)
        pl = torch.empty((NSLOT * NHEAD,), dtype=torch.float32, device=q.device)
        mt = torch.empty((rows * 2,), dtype=torch.int32, device=q.device)
        launch_all(
            q.view(-1),
            kv_cache.view(torch.int32).view(-1),
            block_table.view(-1),
            cu_seqlens_k.view(-1),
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
        block_table.numel(),
        q.device.index,
    )
    fn(q, kv_cache, block_table, cu_seqlens_k, output, lse)
