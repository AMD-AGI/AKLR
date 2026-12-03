"""FlyDSL MLA verify on a round-robin DCP shard: request b's QLEN queries run as RPR rows of NHEAD heads, each row
reading the prefix of kv_indices[kv_indptr[b]:] its query sees, as one CTA, an even split or a planned split.
Partials merge in chunk order: in the same launch up to MERGEKS chunks a row, else by a combine kernel."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _mrocdl
from flydsl._mlir.dialects import scf as _scf
from flydsl.compiler import from_c_void_p
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import BFloat16, Float8E4M3FN, Float16, Float32, Int32, Int64, T
from flydsl.expr.typing import Vector as Vec

NHEAD = 128
QLEN = 5  # causal queries a request
QHEADS = 128  # heads a query
FLAT = QLEN * QHEADS  # (query, head) pairs a request, query-major: q, o and lse's own order
RPR = (FLAT + NHEAD - 1) // NHEAD  # rows of NHEAD flat heads a request; the last is part padding
DQK = 576
DV = 512
BI = 32
# Bytes of a raw fp8 tile, piece-major: (key k, 16-byte piece c) at (c BI + k) 16.
TILE8 = DQK * BI
NQK = DQK // 64  # 32x32x64 logit MFMAs a step (32 keys by 32 heads)
NR = 5  # key tiles in the LDS ring
DMAD = NR - 2  # steps a tile's async DMA is issued ahead of its use
VTW = max(NR * TILE8, NHEAD * DV * 2) // 4  # LDS words of the key ring, which the staged partial aliases
NQT = NHEAD // 16
# Waves 0 .. NQW - 1 run the logits and softmax of TPW head tiles of 16 each, as one 32-head MFMA a K read; the
# others run the value GEMM of PDV value tiles of 16 dims for all heads, one step behind, wave w on SIMD w % 4.
TPW = 2
NQW = NQT // TPW
NWT = 12
THREADS = NWT * 64
PDV = 4  # value tiles of 16 dims a value wave
LPRIO = 3  # issue priority of the logit waves
PLA = 2  # value GEMM: head tiles' P reads in flight ahead of their MFMAs
PWORDS = 64 * 4  # Int32 words of one head tile's fp16 P
# The value waves NQW + 1 .. NWT - 2 DMA every key tile into LDS; waves NQW and NWT - 1 gather none.
NGW = NWT - NQW - 2  # gathering waves
PPW = DQK // 32 // NGW  # 1 KiB DMAs (two pieces of 32 keys) a gathering wave a step
NSR = 4  # slot-index ring entries of a gathering wave (one step's 32 table entries, twice)
assert NSR > NR - 2
assert PPW * NGW * 32 == DQK
MINSTEPS = 8  # fewest steps a chunk is planned with
CPT = DV // 64  # combine: value columns a lane
HG = 4  # combine: heads of a CTA, one wave each
CU = 8  # combine: chunks a merge round, their loads issued before any is consumed
CG = 4  # combine: chunks a load group, issued only if its first chunk is live
WIDEROWS = 32  # fewest rows merged a wave a head; fewer rows split each head over CSL waves
CSL = 4  # wide combine: column slices of a head, one wave each, and chunk groups of a wave
CUNR = 4  # wide combine: partial loads in flight a lane
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
NEGBIG = -1.0e30
MINIT = -1.0e20
TAU = 12.0  # rescale threshold (log2 units): P may reach 2^TAU between rescales
QLA = 3  # logit-GEMM tile reads in flight ahead of their MFMA
MAXSEG = 3  # row segments of a chunk compiled straight-line
SEGC = 8  # phantom steps a row segment is charged in the chunk split: its fixed start and flush cost
SPANROWS = 28  # fewest rows compiled with row-spanning chunks
SPANMIN = 2  # steps the row-spanning split must save to be used
SEGF = 9  # Int32 fields of a segment-table entry, padded to SEGQ 16-byte words
SEGQ = (SEGF + 3) // 4
ROWRED = (0xB1, 0x4E, 0x141, 0x140)  # DPP xor 1, xor 2, row mirror, row half mirror
ROWSHR = 0x110  # DPP row_shr:0
ROWROR8 = 0x128  # DPP row_ror:8
SC1 = 16  # cache-policy bits: device scope (write-through store, coherent load)
FLP = 32  # Int32 words a row's arrival word is spaced by: one 128-byte line each
WAIT_TICKS = (
    2000  # s_memrealtime ticks (100 MHz) a chunk waits for its row's partners, then hands its slice over
)
TAG_H1 = 0x9E3779B97F4A7C15 - (1 << 64)  # odd multipliers of the launch tag (signed i64)
TAG_H2 = 0x632BE59BD9B4E019
MERGEKS = 8  # most chunks a row merged in the partial launch
NXCD = 8  # XCDs of the device: block ids equal mod NXCD share one, and its L2


def _opq(x):
    """A wave-uniform Int32 through an opaque scalar move: LLVM cannot fold or hoist what it computes from it."""
    v = _llvm.inline_asm(T.i32, [fx.Int32(x).ir_value()], "v_mov_b32 $0, $1", "=v,v")
    return fx.Int32(rocdl.readfirstlane(T.i32, v))


def _if_else(cond, then_fn, else_fn, types):
    """scf.if with both branches computing values of the given types."""
    op = _scf.IfOp(cond if isinstance(cond, _ir.Value) else cond.ir_value(), types, has_else=True)
    with _ir.InsertionPoint(op.regions[0].blocks[0]):
        _scf.YieldOp([fx.Int32(x).ir_value() if not isinstance(x, _ir.Value) else x for x in then_fn()])
    if len(op.regions[1].blocks) == 0:
        op.regions[1].blocks.append(*[])
    with _ir.InsertionPoint(op.regions[1].blocks[0]):
        _scf.YieldOp([fx.Int32(x).ir_value() if not isinstance(x, _ir.Value) else x for x in else_fn()])
    return list(op.results)


def _bstore(val, rsrc, byte_off):
    """Write-through buffer store at a byte offset."""
    rocdl.raw_ptr_buffer_store(val, rsrc, fx.Int32(byte_off).ir_value(), fx.Int32(0).ir_value(),
                               aux=_ir.IntegerAttr.get(T.i32, SC1))  # fmt: skip


def _keep_branch():
    """An empty side-effecting asm: keeps LLVM from if-converting the enclosing branch into selects."""
    _llvm.inline_asm(None, [], "", "", has_side_effects=True)


@functools.cache
def _build(sm_scale, rows, width, dev, cp_rank, cpw, split):
    """Compile the partial and combine kernels for one row count, table width (a power of two at least kv_indices'
    entries) and split: 1 runs one CTA a row, k > 1 k even chunks a row, 0 the planner's split."""
    ncu = torch.cuda.get_device_properties(dev).multi_processor_count
    WHOLE = split == 1
    KS = split if split > 1 else 0
    PLAN = not split
    if PLAN:
        nblk = ncu
        while nblk <= rows:
            nblk += ncu
    else:
        nblk = rows * split
    NGRP = (rows + 63) // 64 if PLAN else 1
    MERGE = 0 < KS <= MERGEKS
    # KS >= 8: all threads publish the whole staged partial after the CTA staging barrier (per-wave publish there
    # lost ~1.5-2% to it).
    FULLPUB = MERGE and KS >= 8
    # Wide combine: an even split's whole row in one round of loads when it fits, else CUNR chunks a lane a round.
    WUNR = KS // CSL if KS % CSL == 0 and 0 < KS // CSL <= 2 * CUNR else CUNR

    @fx.struct
    class Shared:
        """LDS: NR key tiles rotating by step; P and the rescale factors (two parities each), 1 / sum per head,
        and the row-spanning split's per-row (virtual start, steps, live length, first entry) and segment table.
        """

        vt: fx.Array[Int32, VTW, 16]
        pb: fx.Array[Int32, 2 * NQT * PWORDS, 16]
        ab: fx.Array[Float32, 2 * NWT * 16, 16]
        ib: fx.Array[Float32, NHEAD, 16]
        ri: fx.Array[Int32, 4 * 64 * NGRP, 16]
        sg: fx.Array[Int32, SEGQ * 4 * MAXSEG, 16]
        sl: fx.Array[Int32, NGW * NSR * 64, 16]

    tmax = rows * ((width + BI - 1) // BI)
    # S = ceil(steps / (grid - rows)) always fits; hi - lo <= tot rows / (nblk (nblk - rows)) + 1 for any
    # tot <= tmax, so the bisection covers just that range.
    span = 2 + tmax * rows // (nblk * (nblk - rows)) if PLAN else 2
    NBIS = 1
    while (1 << NBIS) <= span:
        NBIS += 1
    NSLOT = (0 if WHOLE else nblk) + rows  # chunk b's segment of row r is slot r + b
    # Below SPANROWS rows the row-aligned split's imbalance costs less than a segment switch and its planning.
    SPANS = PLAN and rows >= SPANROWS

    smul = float(sm_scale) * LOG2E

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

    def _seen(G, L, qi):
        """Local rows query qi of a request (G global tokens, L local rows) reads."""
        pos = G - fx.Int32(QLEN) + qi - fx.Int32(cp_rank)
        sn = (pos < fx.Int32(0)).select(fx.Int32(0), pos // cpw + fx.Int32(1))
        return (sn > L).select(L, sn)

    def _plan(ln_p, g_p, lane):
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
            # Row rs: flat heads j NHEAD .. of request bq; it reads as many keys as its last query.
            bq = rs // RPR
            j = rs - bq * RPR
            rt = fx.Int32(fx.ptr_load(fx.add_offset(ln_p, bq)))
            L = fx.Int32(fx.ptr_load(fx.add_offset(ln_p, bq + fx.Int32(1)))) - rt
            G = fx.Int32(fx.ptr_load(fx.add_offset(g_p, bq + fx.Int32(1)))) - fx.Int32(
                fx.ptr_load(fx.add_offset(g_p, bq))
            )
            ql = (j * NHEAD + fx.Int32(NHEAD - 1)) // QHEADS
            ql = (ql > fx.Int32(QLEN - 1)).select(fx.Int32(QLEN - 1), ql)
            ln = _seen(G, L, ql)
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
    def part_kernel(q_t, kv_t, bt_t, ln_t, g_t, mt_t, po_t, pl_t, out_t, lse_t, qs_t, ks_t):
        tid = fx.thread_idx.x
        vscale = fx.Float32(fx.ptr_load(fx.get_iter(ks_t)))
        scale2 = fx.Float32(fx.ptr_load(fx.get_iter(qs_t))) * vscale * fx.Float32(smul)
        b = fx.Int32(fx.block_idx.x)
        if const_expr(not PLAN):
            # Each XCD runs a contiguous run of the CTAs in request-chunk-major order, so the RPR CTAs reading the
            # same keys share its L2.
            xx = b % NXCD
            xl = (
                xx * (nblk // NXCD)
                + (xx < fx.Int32(nblk % NXCD)).select(xx, fx.Int32(nblk % NXCD))
                + b // NXCD
            )
            xu = xl // RPR
            xj = xl - xu * RPR
            xq = xu // split
            b = (xq * RPR + xj) * split + (xu - xq * split)

        lds = fx.SharedAllocator().allocate(Shared).peek()
        vi = fx.recast_iter(Int32, lds.vt.ptr)
        vb8 = fx.recast_iter(Float8E4M3FN, lds.vt.ptr)
        pbp = lds.pb.ptr
        abp = lds.ab.ptr
        ibp = lds.ib.ptr

        lane = tid % 64
        wave = tid // 64
        uw = _uni(wave)
        lr = lane % 16
        lg = lane // 16

        if const_expr(PLAN):
            pl, blo, bhi, nr = _plan(fx.get_iter(ln_t), fx.get_iter(g_t), lane)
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
                """Segment k (per lane) of this chunk: its row, the row's first slot and slot count, this slot's place
                in the row, the slot, the key range in the row, its step count and the row's first table entry; the
                row-aligned split's segment when the row-spanning split is not used."""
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
            # nseg <= MAXSEG: the row-spanning split is used only when no MAXSEG + 1 rows share a chunk.
            if (uw == fx.Int32(0)) & (lane < nseg):
                w = seg_lane(lane) + [fx.Int32(0)] * (SEGQ * 4 - SEGF)
                for q in range_constexpr(SEGQ):
                    fx.ptr_store(
                        Vec.from_elements(w[4 * q : 4 * q + 4], Int32),
                        fx.add_offset(sgp, lane * (SEGQ * 4) + 4 * q),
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

        elif const_expr(KS):
            nseg = (b < fx.Int32(nblk)).select(fx.Int32(1), fx.Int32(0))

            def seg_info(kseg):
                """Chunk b % KS of row b // KS: an even share of the row's steps."""
                sr = b // KS
                sc = b - sr * KS
                sq = sr // RPR
                sj = sr - sq * RPR
                srt = fx.Int32(fx.ptr_load(fx.add_offset(fx.get_iter(ln_t), sq)))
                sL = fx.Int32(fx.ptr_load(fx.add_offset(fx.get_iter(ln_t), sq + fx.Int32(1)))) - srt
                sG = fx.Int32(fx.ptr_load(fx.add_offset(fx.get_iter(g_t), sq + fx.Int32(1)))) - fx.Int32(
                    fx.ptr_load(fx.add_offset(fx.get_iter(g_t), sq))
                )
                sql = (sj * NHEAD + fx.Int32(NHEAD - 1)) // QHEADS
                sql = (sql > fx.Int32(QLEN - 1)).select(fx.Int32(QLEN - 1), sql)
                slc = _seen(sG, sL, sql)
                slc = (slc > fx.Int32(width)).select(fx.Int32(width), slc)
                slc = (slc < fx.Int32(0)).select(fx.Int32(0), slc)
                sst = (slc + fx.Int32(BI - 1)) // BI
                sS = (sst + fx.Int32(KS - 1)) // KS
                sp0 = sc * sS * BI
                sen = sp0 + sS * BI
                sen = (sen > slc).select(slc, sen)
                ssn = sen - sp0
                ssn = (ssn < fx.Int32(0)).select(fx.Int32(0), ssn)
                ssteps = (ssn + fx.Int32(BI - 1)) // BI
                seg = (sr, sr * KS, fx.Int32(KS), sc, b, sp0, sen, ssteps, srt)
                return [_opq(x) for x in seg]

        elif const_expr(WHOLE):
            wq = b // RPR
            wj = b - wq * RPR
            wrt = fx.Int32(fx.ptr_load(fx.add_offset(fx.get_iter(ln_t), wq)))
            wL = fx.Int32(fx.ptr_load(fx.add_offset(fx.get_iter(ln_t), wq + fx.Int32(1)))) - wrt
            wG = fx.Int32(fx.ptr_load(fx.add_offset(fx.get_iter(g_t), wq + fx.Int32(1)))) - fx.Int32(
                fx.ptr_load(fx.add_offset(fx.get_iter(g_t), wq))
            )
            wql = (wj * NHEAD + fx.Int32(NHEAD - 1)) // QHEADS
            wql = (wql > fx.Int32(QLEN - 1)).select(fx.Int32(QLEN - 1), wql)
            wlc = _seen(wG, wL, wql)
            wlc = (wlc > fx.Int32(width)).select(fx.Int32(width), wlc)
            wlc = (wlc < fx.Int32(0)).select(fx.Int32(0), wlc)
            wsteps = (wlc + fx.Int32(BI - 1)) // BI
            # A runtime count (always 1): a folded branch lets LLVM hoist across the roles' bodies and spill.
            nseg = (b < fx.Int32(nblk)).select(fx.Int32(1), fx.Int32(0))

            def seg_info(kseg):
                """Row b, all its keys, written straight to the output."""
                seg = (b, b, fx.Int32(1), fx.Int32(0), b, fx.Int32(0), wlc, wsteps, wrt)
                return [_opq(x) for x in seg]

        else:
            nseg = (b < ocnum).select(fx.Int32(1), fx.Int32(0))

            def seg_info(kseg):
                """The chunk's one segment."""
                return aligned_seg()

        def merge_row(row, cbase, sc, rqb, rqj, ofp, flush_out, flush_own, po_rs, pl_rs):
            """Publish this chunk's partial, arrive on the row's word and merge this chunk's slice of the heads (the
            chunk completing the word also those of the chunks that gave up waiting), in chunk order."""
            zi = fx.Int32(0).ir_value()
            MB = 2 * KS
            AMASK = (1 << KS) - 1
            LOMASK = ((~((1 << MB) - 1)) & 0xFFFFFFFF) - (1 << 32)
            full = fx.Int32(AMASK)
            fl_bytes = rows * FLP * 4
            fl_rs = rocdl.get_buffer_rsrc(
                rocdl.make_buffer_ptr(fx.get_iter(mt_t), num_records_bytes=fl_bytes)
            )
            fline = row * (FLP * 4)
            # Lane 0 of wave 0 alone performs the atomics: every other lane's offset is out of range, so dropped.
            aoff = (lane == fx.Int32(0)).select(fline, fx.Int32(fl_bytes))
            fv0 = Vec(rocdl.raw_ptr_buffer_load(T.i32x2, fl_rs, fline.ir_value(), zi, aux=SC1))
            w_lo0 = fx.Int32(fv0[0])
            w_hi0 = fx.Int32(fv0[1])
            flush_out(sc)
            # Every partial and LSE store of the CTA has landed before its bit says so.
            rocdl.s_waitcnt(vmcnt=0)
            fx.barrier()
            mkp = lds.sl.ptr
            if uw == fx.Int32(0):
                w_lo = _uni(w_lo0)
                w_hi = _uni(w_hi0)
                did = _llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
                qptr = _llvm.call_intrinsic(_llvm.PointerType.get(4), "llvm.amdgcn.queue.ptr", [], [], [])
                qpi = _llvm.ptrtoint(T.i64, qptr)
                tag64 = _arith.addi(
                    _arith.muli(did, _arith.constant(T.i64, TAG_H1)),
                    _arith.muli(qpi, _arith.constant(T.i64, TAG_H2)),
                )
                tag_lo = fx.Int32(rocdl.readfirstlane(T.i32, _arith.trunci(T.i32, tag64))) << MB
                tag_hi = fx.Int32(
                    rocdl.readfirstlane(
                        T.i32, _arith.trunci(T.i32, _arith.shrui(tag64, _arith.constant(T.i64, 32 - MB)))
                    )
                )
                mybit = fx.Int32(1) << sc
                pub = Vec.from_elements([tag_lo | mybit, tag_hi], Int32).bitcast(Int64)[0]

                def split64(x):
                    lo_ = fx.Int32(rocdl.readfirstlane(T.i32, _arith.trunci(T.i32, x)))
                    hi_ = fx.Int32(
                        rocdl.readfirstlane(
                            T.i32, _arith.trunci(T.i32, _arith.shrui(x, _arith.constant(T.i64, 32)))
                        )
                    )
                    return lo_, hi_

                def ours(lo_, hi_):
                    """This launch's tag, at least one arrival, and abandons only of chunks that arrived."""
                    arr_ = lo_ & fx.Int32(AMASK)
                    ab_ = (lo_ >> KS) & fx.Int32(AMASK)
                    tag_ = ((lo_ & fx.Int32(LOMASK)) == tag_lo) & (hi_ == tag_hi)
                    return tag_ & (arr_ != fx.Int32(0)) & ((ab_ & arr_) == ab_)

                def atom_or(val):
                    return _llvm.call_intrinsic(
                        T.i64,
                        "llvm.amdgcn.raw.ptr.buffer.atomic.or.i64",
                        [val, fl_rs, aoff.ir_value(), zi, zi],
                        [],
                        [],
                    )

                def do_or():
                    o_lo, o_hi = split64(atom_or(pub.ir_value()))
                    return [o_lo.ir_value(), o_hi.ir_value()]

                def do_claim():
                    # A word an earlier launch left: claim it, or OR into the claim of a partner that won the race.
                    wold = Vec.from_elements([w_lo, w_hi], Int32).bitcast(Int64)[0]
                    r = rocdl.raw_ptr_buffer_atomic_cmpswap(T.i64, pub.ir_value(), wold.ir_value(), fl_rs,
                                                            aoff.ir_value(), zi)  # fmt: skip
                    r_lo, r_hi = split64(r)
                    won = (r_lo == w_lo) & (r_hi == w_hi)
                    return _if_else(won, lambda: [zi, zi], do_or, [T.i32, T.i32])

                tagok = ours(w_lo, w_hi)
                zero = (w_lo == fx.Int32(0)) & (w_hi == fx.Int32(0))
                o_lo, o_hi = (fx.Int32(x) for x in _if_else(tagok | zero, do_or, do_claim, [T.i32, T.i32]))
                otag = ours(o_lo, o_hi)
                arrived = otag.select(o_lo & fx.Int32(AMASK), fx.Int32(0)) | mybit
                aband = otag.select((o_lo >> KS) & fx.Int32(AMASK), fx.Int32(0))

                def completer():
                    # The word goes back to zero for the next launch; waiters take their bit's absence as complete.
                    _bstore(Vec.from_elements([fx.Int32(0), fx.Int32(0)], Int32).ir_value(), fl_rs, aoff)
                    return [(mybit | aband).ir_value()]

                def waiter():
                    t0 = _llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
                    wop = _scf.WhileOp([T.i32], [zi])
                    bb = wop.before.blocks.append(T.i32)
                    with _ir.InsertionPoint(bb):
                        st_ = bb.arguments[0]
                        _scf.ConditionOp(_arith.cmpi(_arith.CmpIPredicate.eq, st_, zi), [st_])
                    ab = wop.after.blocks.append(T.i32)
                    with _ir.InsertionPoint(ab):
                        c_lo, c_hi = split64(atom_or(_arith.constant(T.i64, 0)))
                        done = ((c_lo & mybit) == fx.Int32(0)) | ((c_lo & fx.Int32(AMASK)) == full)
                        now = _llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])
                        late = _arith.cmpi(
                            _arith.CmpIPredicate.sgt, _arith.subi(now, t0), _arith.constant(T.i64, WAIT_TICKS)
                        )
                        give = _arith.andi(
                            _arith.xori(done.ir_value(), _arith.constant(_ir.IntegerType.get_signless(1), 1)),
                            late,
                        )

                        def abandon():
                            if const_expr(not FULLPUB):
                                # Publish the own slice before the abandon bit says the completer may read it.
                                flush_own(sc)
                                rocdl.s_waitcnt(vmcnt=0)
                            cw = Vec.from_elements([c_lo, c_hi], Int32).bitcast(Int64)[0]
                            nw = Vec.from_elements([c_lo | (mybit << KS), c_hi], Int32).bitcast(Int64)[0]
                            r = rocdl.raw_ptr_buffer_atomic_cmpswap(T.i64, nw.ir_value(), cw.ir_value(), fl_rs,
                                                                    aoff.ir_value(), zi)  # fmt: skip
                            r_lo, r_hi = split64(r)
                            won = (r_lo == c_lo) & (r_hi == c_hi)
                            return [won.select(fx.Int32(2), fx.Int32(0)).ir_value()]

                        def keep():
                            return [done.select(fx.Int32(1), fx.Int32(0)).ir_value()]

                        _scf.YieldOp(_if_else(give, abandon, keep, [T.i32]))
                    return [(fx.Int32(wop.results[0]) == fx.Int32(1)).select(mybit, fx.Int32(0)).ir_value()]

                mres = fx.Int32(_if_else(arrived == full, completer, waiter, [T.i32])[0])
                if lane == fx.Int32(0):
                    fx.ptr_store(Vec.from_elements([mres], Int32), fx.add_offset(mkp, 0))
            fx.barrier()
            mask = _uni(fx.Int32(fx.ptr_load(fx.add_offset(mkp, 0))))
            obase = rqb * FLAT + rqj * NHEAD
            for s_ in range_constexpr(KS):
                if ((mask >> s_) & fx.Int32(1)) != fx.Int32(0):
                    merge_slice(s_, cbase, sc, obase, ofp, po_rs, pl_rs)

        def merge_slice(s_, cbase, own, obase, ofp, po_rs, pl_rs):
            """Heads s_ NHEAD / KS .. of the row from its KS published partials, in chunk order: 8 value columns a
            thread, every load issued before any is used."""
            zi = fx.Int32(0).ir_value()
            h0 = s_ * NHEAD // KS
            nh = (s_ + 1) * NHEAD // KS - h0
            NU = nh * (DV // 8)
            NIT = (NU + THREADS - 1) // THREADS
            items = []
            for k in range_constexpr(NIT):
                u = tid + fx.Int32(k * THREADS)
                ok = u < fx.Int32(NU)
                uc = ok.select(u, fx.Int32(0)) if (k + 1) * THREADS > NU else u
                h = fx.Int32(h0) + uc // (DV // 8)
                cg = uc % (DV // 8)
                lv = []
                gv = []
                for c in range_constexpr(KS):
                    rr = (cbase + fx.Int32(c)) * NHEAD + h
                    lv.append(
                        fx.Float32(rocdl.raw_ptr_buffer_load(T.f32, pl_rs, (rr * 4).ir_value(), zi, aux=SC1))
                    )
                # The CTA's own chunk is still staged in LDS (the bits it published): only the partners' are read.
                for c in range_constexpr(KS - 1):
                    pc = (fx.Int32(c) < own).select(fx.Int32(c), fx.Int32(c + 1))
                    rr = (cbase + pc) * NHEAD + h
                    gv.append(Vec(rocdl.raw_ptr_buffer_load(T.i32x4, po_rs, ((rr * DV + cg * 8) * 2).ir_value(), zi,
                                                            aux=SC1)))  # fmt: skip
                mv = Vec(fx.ptr_load(fx.add_offset(vi, h * (DV // 2) + (cg ^ ((h % 8) * 2)) * 4), T.i32x4))
                items.append((ok, h, cg, lv, gv, mv))
            rocdl.sched_barrier(0)
            for k in range_constexpr(NIT):
                ok, h, cg, lv, gv, mv = items[k]
                ov = []
                for c in range_constexpr(KS):
                    if const_expr(c == 0):
                        x = gv[0]
                    elif const_expr(c == KS - 1):
                        x = gv[KS - 2]
                    else:
                        x = Vec(_arith.select((fx.Int32(c) < own).ir_value(), gv[c].ir_value(), gv[c - 1].ir_value()))
                    ov.append(Vec(_arith.select((fx.Int32(c) == own).ir_value(), mv.ir_value(), x.ir_value())))
                mn = lv[0]
                for c in range_constexpr(1, KS):
                    mn = mn.maximumf(lv[c])
                tot = fx.Float32(0.0)
                acc = Vec.filled(8, 0.0, Float32)
                for c in range_constexpr(KS):
                    w = fmath.exp2((lv[c] - mn) * LOG2E)
                    tot = tot + w
                    acc = Vec(
                        fx.fma(ov[c].bitcast(Float16).to(Float32), Vec.from_elements([w] * 8, Float32), acc)
                    )
                live = mn > fx.Float32(-1.0e29)
                lsef = mn + fmath.log2(tot.maximumf(fx.Float32(1.0e-38))) * LN2
                mul = live.select(vscale / tot.maximumf(fx.Float32(1.0e-38)), fx.Float32(0.0))
                if ok:
                    fx.ptr_store(
                        Vec(acc * Vec.from_elements([mul] * 8, Float32)).to(BFloat16),
                        fx.add_offset(ofp, (obase + h) * DV + cg * 8),
                    )
                    if cg == fx.Int32(0):
                        fx.ptr_store(
                            Vec.from_elements([live.select(lsef, fx.Float32(float("-inf")))], Float32),
                            fx.add_offset(fx.get_iter(lse_t), obase + h),
                        )

        def seg_body(kseg):
            """Segment kseg: its partial, or for a row's only slot its output."""
            row, cbase, crow, sp, slot, pos0, end, nsteps, rowt = seg_info(kseg)
            rqb = row // RPR
            rqj = row - rqb * RPR
            # The previous segment's staged partial is consumed before this one's tiles overwrite it. The even
            # split and the whole-row path run one segment with no LDS written before it: the zero-fill (tile
            # NR - 1, P / alpha parity 1) is disjoint from the prologue DMAs and read only past the first loop
            # barrier, so no wave waits here for the slowest one's indptr loads.
            if const_expr(not (KS or WHOLE)):
                fx.barrier()
            if const_expr(not (WHOLE or MERGE)):
                if tid + sp == fx.Int32(0):
                    fx.ptr_store(
                        Vec.from_elements([cbase, crow], Int32),
                        fx.add_offset(fx.get_iter(mt_t), row * 2),
                    )

            # The pool comes as a raw pointer: it may span more than 2^31 words, past what a tensor argument's
            # 32-bit shape or a 32-bit element offset reaches, so a row's address is formed in 64 bits.
            kvbase = fx.Int64(fx.ptrtoint(kv_t))
            kvrow = fx.PointerType.get(fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=16)

            def kv_row(sidx):
                """Pool row sidx (an Int32 table entry, sign-extended as an element offset would be). A request
                with no row reads entry 0, which a framework may leave at -1 (vLLM fills its table with -1 under
                full CUDA graphs): a negative entry reads row 0, whose logits are masked, not the bytes before the
                pool."""
                row = fx.Int32(sidx)
                row = (row < fx.Int32(0)).select(fx.Int32(0), row)
                wide = fx.Int64(_arith.ExtSIOp(T.i64, row.ir_value()).result)
                return fx.inttoptr(kvrow, kvbase + wide * DQK)

            btp = fx.get_iter(bt_t)
            if const_expr(MERGE):
                po_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(po_t)))
                pl_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(pl_t)))
            kk = tid % BI
            # V read (ds_read_b64_tr_b8): lane 2j + h of group lg points at half h of key 4 lg + j % 4 + 16 (j // 4),
            # so lane l gets dim l % 16 of keys 4 lg + e, 16 + 4 lg + e: the P layout of the logit waves.
            jl = (lane % 16) // 2
            trb8 = (lg * 4 + jl % 4 + (jl // 4) * 16) * 16 + (lane % 2) * 8
            one_f = fx.Float32(1.0).ir_value()

            lastk = end - fx.Int32(1)
            lastk = (lastk < fx.Int32(0)).select(fx.Int32(0), lastk)

            def table_pos(spos):
                """Where the table entry of the key at spos is read: past the chunk's end, its last key's (its logit
                is masked); for a request reading no row entry 0, which exists, where the row's own start may lie past
                the table's end."""
                return (end > fx.Int32(0)).select(rowt + (spos < end).select(spos, lastk), fx.Int32(0))

            def slot_at(spos):
                """Table entry of the key at spos, or of the chunk's last key past its end (its logit is masked)."""
                return fx.ptr_load(fx.add_offset(btp, table_pos(spos)))

            # PV(-1) of the first step must add exactly zero: tile NR - 1's value blocks, P parity 1 and alpha
            # parity 1.
            zi4 = Vec.filled(4, 0, Int32)
            for z in range_constexpr((DV * BI // 16 + THREADS - 1) // THREADS):
                if const_expr((z + 1) * THREADS <= DV * BI // 16):
                    fx.ptr_store(zi4, fx.add_offset(vi, (NR - 1) * TILE8 // 4 + (tid + THREADS * z) * 4))
                else:
                    if tid + fx.Int32(THREADS * z) < fx.Int32(DV * BI // 16):
                        fx.ptr_store(zi4, fx.add_offset(vi, (NR - 1) * TILE8 // 4 + (tid + THREADS * z) * 4))
            if tid < fx.Int32(NQT * PWORDS // 4):
                fx.ptr_store(zi4, fx.add_offset(pbp, NQT * PWORDS + tid * 4))
            if tid < fx.Int32(NWT * 16):
                fx.ptr_store(
                    Vec.from_elements([fx.Float32(1.0)], Float32),
                    fx.add_offset(abp, NWT * 16 + tid),
                )
            tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans8_64b(), Float8E4M3FN)
            tr_layout = fx.make_layout(8, 1)

            def pv_offsets(n0, ndv):
                """Value tiles n0 .. n0 + ndv - 1 (n0 wave-uniform): the per-lane LDS byte offset of tile n0 and the
                tile count; tile n0 + d lies d BI 16 bytes further, an immediate of the read."""
                return (trb8 + n0 * (BI * 16), ndv)

            def pv_raw(off, base, d):
                """The raw fp8 A operand of value tile d past the offset: 8 fp8 values by one transposed read."""
                src = fx.make_view(fx.add_offset(fx.add_offset(vb8, off + base), d * (BI * 16)), tr_layout)
                dst = fx.make_rmem_tensor(tr_layout, Float8E4M3FN)
                fx.copy(tr_atom, src, dst)
                return Vec(dst.load()).bitcast(Int32)

            def pv_cvt(v, k):
                """fp16 pair k (0..3) of a raw value tile, converted exactly."""
                w = fx.Int32(v[k // 2]).ir_value()
                pk = Vec(rocdl.cvt_scalef32_pk_f16_fp8(T.vec(2, T.f16), w, one_f, k % 2 == 1))
                return fx.Int32(pk.bitcast(Int32)[0])

            def pv_step(acc, offs, base, ppar):
                """acc[ndv h + d] = alpha_h acc[ndv h + d] + V_d P_h for the previous step (tile at base, parity
                ppar). Head-tile major: every value tile read and converted once, then head tile h's P (read PLA
                tiles ahead) multiplies them all."""
                off0, ndv = offs
                acc = list(acc)
                raw = [pv_raw(off0, base, d) for d in range(ndv)]

                def pload(h):
                    return Vec(
                        fx.ptr_load(
                            fx.add_offset(pbp, ppar * (NQT * PWORDS) + h * PWORDS + lane * 4),
                            T.i32x4,
                        )
                    ).bitcast(Float16)

                ahs = [
                    fx.Float32(fx.ptr_load(fx.add_offset(abp, ppar * (NWT * 16) + 16 * h + lr)))
                    for h in range(NQT)
                ]
                phs = [pload(h) for h in range(PLA)]
                # Wave-uniform branches: most steps rescale no head of a tile.
                for h in range_constexpr(NQT):
                    ah = ahs[h]
                    aa = [acc[ndv * h + d] for d in range(ndv)]
                    rescale = fx.Int64(rocdl.ballot(T.i64, ah != fx.Float32(1.0)))
                    if rescale != fx.Int64(0):
                        _keep_branch()
                        a4 = Vec.from_elements([ah] * 4, Float32)
                        aa = [Vec(x * a4) for x in aa]
                    for d in range_constexpr(ndv):
                        acc[ndv * h + d] = aa[d]
                vbs = [
                    Vec.from_elements([pv_cvt(raw[d], k) for k in range(4)], Int32).bitcast(Float16)
                    for d in range(ndv)
                ]
                rocdl.sched_barrier(0)
                for h in range_constexpr(NQT):
                    if h + PLA < NQT:
                        phs.append(pload(h + PLA))
                    for d in range_constexpr(ndv):
                        acc[ndv * h + d] = Vec(
                            rocdl.mfma_f32_16x16x32_f16(T.f32x4, [vbs[d], phs[h], acc[ndv * h + d]])
                        )
                    rocdl.sched_barrier(0)
                return acc

            nm1 = (nsteps > fx.Int32(0)).select(nsteps - fx.Int32(1), fx.Int32(0))

            def pv_only(acc, poffs, itv):
                """Step itv of a value wave without conversion: PV(itv - 1) only."""
                fx.barrier()
                return pv_step(
                    acc,
                    poffs,
                    ((itv + fx.Int32(NR - 1)) % fx.Int32(NR)) * TILE8,
                    fx.Int32(1) - (itv & fx.Int32(1)),
                )

            def store_out(acc, n0, ndv):
                """Stage the normalized fp16 partial in LDS (row-major by head, 16-byte chunks XOR-swizzled by head):
                lane holds head 16h + lr, value dims 16 (n0 + d) + 4lg .. +4."""
                for h in range_constexpr(NQT):
                    ivh = fx.Float32(fx.ptr_load(fx.add_offset(ibp, 16 * h + lr)))
                    hrow = fx.Int32(16 * h) + lr
                    for d in range_constexpr(ndv):
                        vals = Vec.from_elements(
                            [fx.Float32(acc[ndv * h + d][e]) * ivh for e in range(4)],
                            Float32,
                        ).to(Float16)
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

            def own_range(sc):
                """First 16-byte chunk and chunk count of this chunk's own merge slice of the heads."""
                hs0 = sc * fx.Int32(NHEAD) // fx.Int32(KS)
                hs1 = (sc + fx.Int32(1)) * fx.Int32(NHEAD) // fx.Int32(KS)
                return hs0 * (DV // 8), (hs1 - hs0) * (DV // 8)

            def flush_own(sc):
                """Wave 0 copies the own slice (never read from global unless this chunk gives up its merge)."""
                obase = slot * (NHEAD * DV)
                lo, nown = own_range(sc)
                maxn = ((NHEAD + KS - 1) // KS) * (DV // 8)
                for k in range_constexpr((maxn + 63) // 64):
                    v = lane + fx.Int32(k * 64)
                    # Lanes past the slice repeat its last chunk: the same bytes to the same place.
                    u = lo + (v < nown).select(v, nown - fx.Int32(1))
                    _bstore(Vec(staged(u)).ir_value(), po_rs, (obase + u * 8) * 2)

            def stage_publish(n0, ndv):
                """After store_out: on MERGE builds the value wave copies its own staged column block (chunks 2 n0 ..
                2 (n0 + ndv) - 1 of every head) to the partial, skipping the own merge slice; else the staging
                barrier. The wave reads back only what it staged itself, so no barrier orders it."""
                if const_expr(not MERGE or FULLPUB):
                    fx.barrier()
                else:
                    CPH = 2 * ndv  # 16-byte chunks a head in this wave's block
                    HPI = 64 // CPH  # heads an instruction
                    obase = slot * (NHEAD * DV)
                    hs0 = sp * fx.Int32(NHEAD) // fx.Int32(KS)
                    hs1 = (sp + fx.Int32(1)) * fx.Int32(NHEAD) // fx.Int32(KS)
                    gi = lane // CPH
                    if const_expr(HPI == 8):
                        hoff = gi // 2 + (HPI // 2) * (gi % 2)
                    else:
                        hoff = gi
                    chk = n0 * 2 + lane % CPH
                    for k in range_constexpr(NHEAD // HPI):
                        h = fx.Int32(k * HPI) + hoff
                        outside = (h < hs0).select(fx.Int32(1), (h >= hs1).select(fx.Int32(1), fx.Int32(0)))
                        if outside != fx.Int32(0):
                            v = fx.ptr_load(fx.add_offset(vi, h * (DV // 2) + (chk ^ ((h % 8) * 2)) * 4), T.i32x4)
                            _bstore(Vec(v).ir_value(), po_rs, (obase + h * DV + chk * 8) * 2)

            def flush_out(sc=None):
                """Every thread copies 16-byte chunks of the staged partial to global, contiguous across lanes."""
                pop = fx.get_iter(po_t)
                obase = slot * (NHEAD * DV)
                if const_expr(FULLPUB):
                    for k in range_constexpr((NHEAD * DV // 8 + THREADS - 1) // THREADS):
                        u = tid + fx.Int32(k * THREADS)
                        if u < fx.Int32(NHEAD * DV // 8):
                            _bstore(Vec(staged(u)).ir_value(), po_rs, (obase + u * 8) * 2)
                elif const_expr(MERGE):
                    # Each value wave published its own column block (stage_publish); the own slice is merged from
                    # LDS and goes to global only if this chunk abandons (flush_own).
                    pass
                else:
                    for k in range_constexpr((NHEAD * DV // 8 + THREADS - 1) // THREADS):
                        u = tid + fx.Int32(k * THREADS)
                        if u < fx.Int32(NHEAD * DV // 8):
                            fx.ptr_store(
                                Vec(staged(u)).bitcast(Float16),
                                fx.add_offset(pop, obase + u * 8),
                            )

            if uw < fx.Int32(NQW):
                # The logit waves carry the step's critical chain: they issue ahead of their SIMD's value waves.
                rocdl.s_setprio(LPRIO)
                qp = fx.get_iter(q_t)
                # 32x32x64 logit MFMAs: lane l holds head uw 32 + l % 32 (and key l % 32 of the tile), dims
                # 64 m + 32 (l // 32) .. +32 of A and B alike, so the fp8 k order within an operand cancels.
                hl = lane % 32
                hc = lane // 32
                # The wave's 32 flat heads lie in one query; past FLAT it masks every key and stores nothing.
                fw = rqj * NHEAD + uw * 32
                valid_w = fw < fx.Int32(FLAT)
                qw = fw // QHEADS
                qw = (qw > fx.Int32(QLEN - 1)).select(fx.Int32(QLEN - 1), qw)
                lp = fx.get_iter(ln_t)
                gp = fx.get_iter(g_t)
                rq0 = fx.Int32(fx.ptr_load(fx.add_offset(lp, rqb)))
                Lq = fx.Int32(fx.ptr_load(fx.add_offset(lp, rqb + fx.Int32(1)))) - rq0
                Gq = fx.Int32(fx.ptr_load(fx.add_offset(gp, rqb + fx.Int32(1)))) - fx.Int32(
                    fx.ptr_load(fx.add_offset(gp, rqb))
                )
                seen_w = valid_w.select(_uni(_seen(Gq, Lq, qw)), fx.Int32(0))
                end_w = (end < seen_w).select(end, seen_w)
                qrow = rqb * FLAT + rqj * NHEAD
                qbase = valid_w.select((qrow + uw * 32 + hl) * (DQK // 4), fx.Int32(0))
                qv = []
                for m in range_constexpr(NQK):
                    qo = qbase + 16 * m + hc * 8
                    h0 = Vec(fx.ptr_load(fx.add_offset(qp, qo), T.i32x4))
                    h1 = Vec(fx.ptr_load(fx.add_offset(qp, qo + 4), T.i32x4))
                    qv.append(h0.shuffle(h1, [0, 1, 2, 3, 4, 5, 6, 7]))
                # The Q loads land before the loop, so the waitcnt pass emits no vmcnt waits inside it.
                rocdl.s_waitcnt(vmcnt=0)
                init = [fx.Float32(MINIT), fx.Float32(0.0)] + [Vec.filled(8, 0, Int32) for _ in range(QLA)]

                unit = fx.Int32(0x7F7F7F7F)  # E8M0 scale 1.0
                # Piece-major tile: pieces 4 m + 2 hc and the next (+512 bytes) of key hl.
                qkb = hl * 16 + hc * 1024

                def kread(tb, m):
                    """K read m: key hl of the tile at byte tb, dims 64 m + 32 hc .. +32."""
                    kb = qkb + tb + 2048 * m
                    h0 = Vec(fx.ptr_load(fx.add_offset(vi, kb // 4), T.i32x4))
                    h1 = Vec(fx.ptr_load(fx.add_offset(vi, (kb + 512) // 4), T.i32x4))
                    return h0.shuffle(h1, [0, 1, 2, 3, 4, 5, 6, 7])

                tq = uw * TPW + hl // 16
                pslot0 = tq * PWORDS + (hc * 16 + lr) * 4
                pslot1 = tq * PWORDS + ((hc + 2) * 16 + lr) * 4
                # Steps 0 .. nsteps - 1; the value waves' extra step (PV of the last) is matched by one barrier.
                for it, st in range(fx.Int32(0), nsteps, fx.Int32(1), init=init):
                    itv = fx.Int32(it)
                    bpos = pos0 + itv * BI
                    cur = itv % fx.Int32(NR)
                    par = itv & fx.Int32(1)

                    # One barrier a step: tile it is complete, P / alpha of step it - 2 are consumed, and every
                    # wave is done with tile it - 2, whose buffer this step's DMAs (of step it + DMAD) overwrite.
                    fx.barrier()
                    sa = Vec.filled(16, 0.0, Float32)
                    tb = cur * TILE8
                    # Tile it's first QLA reads were issued at the end of step it - 1 (tile it landed before barrier
                    # it - 1: the gather waves wait one unit deeper); step 0 reads them here, a uniform branch.
                    kvs = [Vec(st[2 + i]) for i in range(QLA)]
                    if itv == fx.Int32(0):
                        _keep_branch()
                        kvs = [kread(tb, i) for i in range(QLA)]
                    rocdl.sched_barrier(0)
                    for i in range_constexpr(NQK):
                        sa = Vec(
                            rocdl.mfma_scale_f32_32x32x64_f8f6f4(
                                T.vec(16, T.f32), [kvs[i], qv[i], sa, 0, 0, 0, unit, 0, unit]
                            )
                        )
                        if i + QLA < NQK:
                            kvs.append(kread(tb, i + QLA))
                        rocdl.sched_barrier(0)
                    # Raw logits of head hl, keys 8 (r // 4) + 4 hc + r % 4; the scale is applied by the max (exact:
                    # scale2 > 0) and folded into the exponent.
                    sv = [fx.Float32(sa[r]) for r in range(16)]
                    # Only the chunk's last step can hold keys past its end: a uniform branch. They are masked with
                    # -inf, which weighs them 0 at any logit scale (the step holds a key of its own, so the max stays
                    # finite).
                    if bpos + fx.Int32(BI) > end_w:
                        _keep_branch()
                        kb = bpos + 4 * hc
                        sv = [
                            (kb + fx.Int32(8 * (r // 4) + r % 4) < end_w).select(
                                sv[r], fx.Float32(float("-inf"))
                            )
                            for r in range(16)
                        ]
                    # The running sum stays a per-lane partial, reduced after the loop; the cross-lane max runs only
                    # when a ballot on the lane-local maxima finds a head that gained more than TAU.
                    mr = fx.Float32(st[0])
                    sr = fx.Float32(st[1])
                    m = sv[0]
                    for e in range_constexpr(1, 16):
                        m = m.maximumf(sv[e])
                    mloc = m * scale2
                    fires = fx.Int64(rocdl.ballot(T.i64, mloc > mr + fx.Float32(TAU))) != fx.Int64(0)
                    mnew = mr
                    alpha = fx.Float32(1.0)
                    srs = sr
                    if fires:
                        _keep_branch()
                        o = _swap(mloc, True)
                        mnew = mr.maximumf(o[0].maximumf(o[1]))
                        alpha = fmath.exp2(mr - mnew, fastmath="afn")
                        srs = sr * alpha
                    fx.ptr_store(
                        Vec.from_elements([alpha], Float32),
                        fx.add_offset(abp, par * (NWT * 16) + uw * 32 + hl),
                    )
                    pv = [fmath.exp2(fx.fma(sv[r], scale2, -mnew), fastmath="afn") for r in range(16)]
                    pa = Vec.from_elements(pv[0:4] + pv[8:12], Float32).to(Float16)
                    pb = Vec.from_elements(pv[4:8] + pv[12:16], Float32).to(Float16)
                    pbase = par * (NQT * PWORDS)
                    fx.ptr_store(pa.bitcast(Int32), fx.add_offset(pbp, pbase + pslot0))
                    fx.ptr_store(pb.bitcast(Int32), fx.add_offset(pbp, pbase + pslot1))
                    # The sum of the fp16 weights the value GEMM multiplies, so that o's numerator and
                    # denominator round alike (a dominant key's weight cancels exactly).
                    ra = Vec(pa.to(Float32))
                    rb = Vec(pb.to(Float32))
                    ssum = fx.Float32(ra[0]) + fx.Float32(rb[0])
                    for e in range_constexpr(1, 8):
                        ssum = ssum + (fx.Float32(ra[e]) + fx.Float32(rb[e]))
                    rocdl.sched_barrier(0)
                    # Prefetch the next tile's first K reads across the barrier (the last step rereads its own).
                    nxt = (itv + fx.Int32(1) < nsteps).select(itv + fx.Int32(1), itv)
                    kn = [kread((nxt % fx.Int32(NR)) * TILE8, i) for i in range(QLA)]
                    res = yield [mnew, srs + ssum] + kn

                # No K read in flight when the ring becomes the staged partial.
                rocdl.s_waitcnt(lgkmcnt=0)
                fx.barrier()
                mrun = fx.Float32(res[0])
                o = _swap(fx.Float32(res[1]), True)
                srun = o[0] + o[1]
                nonempty = srun > fx.Float32(0.0)
                inv = nonempty.select(fx.Float32(1.0) / srun, fx.Float32(0.0))
                lsev = nonempty.select(
                    (mrun + fmath.log2(srun.maximumf(fx.Float32(1.0e-38)))) * LN2,
                    fx.Float32(NEGBIG),
                )
                hq = uw * 32 + hl
                fx.ptr_store(Vec.from_elements([inv], Float32), fx.add_offset(ibp, hq))
                lse_off = qrow + hq
                if (lane < fx.Int32(32)) & valid_w:
                    if crow == fx.Int32(1):
                        fx.ptr_store(
                            Vec.from_elements(
                                [nonempty.select(lsev, fx.Float32(float("-inf")))],
                                Float32,
                            ),
                            fx.add_offset(fx.get_iter(lse_t), lse_off),
                        )
                    else:
                        if const_expr(MERGE):
                            _bstore(fx.Float32(lsev).ir_value(), pl_rs, (slot * NHEAD + hq) * 4)
                        else:
                            fx.ptr_store(
                                Vec.from_elements([lsev], Float32),
                                fx.add_offset(fx.get_iter(pl_t), slot * NHEAD + hq),
                            )
                fx.barrier()
                # The value waves stage the partial in LDS between these two barriers; the asm keeps them distinct.
                _keep_branch()
                if const_expr(not MERGE or FULLPUB):
                    fx.barrier()
            else:
                vw = uw - fx.Int32(NQW)

                def plain_body(pn0, ndv):
                    """A value wave that gathers nothing: PV(it - 1) over value tiles pn0 .. pn0 + ndv - 1."""
                    poffs = pv_offsets(pn0, ndv)
                    NA7 = NQT * ndv
                    init = [Vec.filled(4, 0.0, Float32) for _ in range(NA7)]
                    # Steps nsteps - 1 and nsteps run PV only, after the loop, as on the other value waves.
                    for it, st in range(fx.Int32(0), nm1, fx.Int32(1), init=init):
                        acc = [Vec(st[n]) for n in range(NA7)]
                        itv = fx.Int32(it)
                        prv = (itv + fx.Int32(NR - 1)) % fx.Int32(NR)
                        ppar = fx.Int32(1) - (itv & fx.Int32(1))
                        fx.barrier()
                        acc = pv_step(acc, poffs, prv * TILE8, ppar)
                        res = yield acc

                    acc = [Vec(res[n]) for n in range(NA7)]
                    if nsteps > fx.Int32(0):
                        acc = pv_only(acc, poffs, nsteps - fx.Int32(1))
                    acc = pv_only(acc, poffs, nsteps)
                    fx.barrier()
                    store_out(acc, pn0, ndv)
                    stage_publish(pn0, ndv)

                def gather_body(pn0, ndv):
                    """A gathering value wave: PV(it - 1) over value tiles pn0 .. pn0 + ndv - 1."""
                    poffs = pv_offsets(pn0, ndv)
                    NA = NQT * ndv
                    # Async DMAs straight into the tile: lane l fetches piece 2 p + l // 32 of key l % 32, so one DMA
                    # fills pieces 2 p, 2 p + 1 of the piece-major tile (1 KiB at byte 1024 p); this wave takes PPW
                    # piece pairs. Step s's group issues at step s - DMAD, one async group a step.
                    hh = lane // 32
                    pp0 = (vw - fx.Int32(1)) * PPW

                    def dma(sidx, s):
                        """Group of step s (wave-uniform) from pool row sidx (past nsteps each lane reads the
                        chunk's last key: one row)."""
                        gb = fx.add_offset(kv_row(sidx), hh * 4 + pp0 * 8)
                        lb = (s % fx.Int32(NR)) * (TILE8 // 4) + pp0 * 256
                        for i in range_constexpr(PPW):
                            _mrocdl.load_async_to_lds(
                                fx.to_llvm_ptr(fx.add_offset(gb, 8 * i)),
                                fx.to_llvm_ptr(fx.add_offset(vi, lb + 256 * i)),
                                16,
                                0,
                            )

                    # The table entries of step t reach this wave's slot ring (lane l: key l % 32) by a 4-byte DMA
                    # issued with the group of step t - DMAD, which reads them back one unit later.
                    slp = lds.sl.ptr
                    srb = (vw - fx.Int32(1)) * (NSR * 64)

                    def sdma(t):
                        spos = pos0 + t * BI + kk
                        _mrocdl.load_async_to_lds(
                            fx.to_llvm_ptr(fx.add_offset(btp, table_pos(spos))),
                            fx.to_llvm_ptr(fx.add_offset(slp, srb + (t % fx.Int32(NSR)) * 64)),
                            4,
                            0,
                        )

                    # Memory ops issue in units: group g, then the slot DMA of step g + DMAD. Waiting for unit s
                    # leaves DMAD - 1 younger units in flight. An explicit vmcnt, not async marks: their intrinsics
                    # lack nocallback, which makes LLVM reserve AGPRs and halve the VGPR budget.
                    VMW = (PPW + 1) * (DMAD - 2)
                    ss = [slot_at(pos0 + k * BI + kk) for k in range(DMAD)]
                    for k in range_constexpr(DMAD):
                        dma(ss[k], fx.Int32(k))
                        sdma(fx.Int32(k + DMAD))

                    init = [Vec.filled(4, 0.0, Float32) for _ in range(NA)]
                    for it, st in range(fx.Int32(0), nsteps, fx.Int32(1), init=init):
                        acc = [Vec(st[n]) for n in range(NA)]
                        itv = fx.Int32(it)
                        prv = (itv + fx.Int32(NR - 1)) % fx.Int32(NR)
                        ppar = fx.Int32(1) - (itv & fx.Int32(1))
                        rocdl.s_waitcnt(vmcnt=VMW)
                        # Unit it's slot entry is read before the barrier, which frees the tile its group overwrites.
                        tn = itv + fx.Int32(DMAD)
                        sidx = fx.Int32(
                            fx.ptr_load(fx.add_offset(slp, srb + (tn % fx.Int32(NSR)) * 64 + lane))
                        )
                        rocdl.sched_barrier(0)
                        fx.barrier()
                        rocdl.sched_barrier(0)
                        dma(sidx, tn)
                        sdma(tn + fx.Int32(DMAD))
                        rocdl.sched_barrier(0)
                        acc = pv_step(acc, poffs, prv * TILE8, ppar)
                        res = yield acc

                    acc = [Vec(res[n]) for n in range(NA)]
                    acc = pv_only(acc, poffs, nsteps)
                    # The trailing groups land before the staged partial overwrites the ring.
                    rocdl.s_waitcnt(vmcnt=0)
                    fx.barrier()
                    store_out(acc, pn0, ndv)
                    stage_publish(pn0, ndv)

                if vw == fx.Int32(0):
                    plain_body(fx.Int32(0), PDV)
                elif vw == fx.Int32(NWT - NQW - 1):
                    plain_body(fx.Int32(DV // 16 - PDV), PDV)
                else:
                    gather_body(vw * PDV, PDV)

            ofp = fx.get_iter(out_t)
            if const_expr(MERGE):
                merge_row(row, cbase, sp, rqb, rqj, ofp, flush_out, flush_own, po_rs, pl_rs)
            else:
                if crow == fx.Int32(1):
                    # The row's only chunk: its staged partial is the output, and the combine skips the row.
                    nvalid = fx.Int32(FLAT) - rqj * NHEAD
                    nvalid = (nvalid > fx.Int32(NHEAD)).select(fx.Int32(NHEAD), nvalid)
                    if const_expr(WHOLE):
                        out_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(ofp))
                    for k in range_constexpr((NHEAD * DV // 8 + THREADS - 1) // THREADS):
                        u = tid + fx.Int32(k * THREADS)
                        if u < nvalid * (DV // 8):
                            wv = Vec(staged(u)).bitcast(Float16)
                            wv = Vec(wv.to(Float32) * Vec.from_elements([vscale] * 8, Float32)).to(BFloat16)
                            if const_expr(WHOLE):
                                # Write-through: the output is not reread, so it need not sit in L2 dirty.
                                _bstore(Vec(wv).bitcast(Int32).ir_value(), out_rs,
                                        ((rqb * FLAT + rqj * NHEAD) * DV + u * 8) * 2)  # fmt: skip
                            else:
                                fx.ptr_store(wv, fx.add_offset(ofp, (rqb * FLAT + rqj * NHEAD) * DV + u * 8))
                else:
                    flush_out()

        # The segments unrolled: a runtime loop would hoist each role's invariants out of it and spill.
        for k in range_constexpr(MAXSEG if SPANS else 1):
            if fx.Int32(k) < nseg:
                seg_body(k)

    def _pair(x, step):
        """The Float32 x of lane and of lane ^ step (8, 16 or 32), in some order: DPP row_ror:8, else a permlane
        swap."""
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
    def comb_wide(po_t, pl_t, mt_t, out_t, lse_t, ks_t):
        tid = fx.thread_idx.x
        lane = tid % 64
        sl = tid // 64
        rh = fx.Int32(fx.block_idx.x)
        row = rh // NHEAD
        head = rh - row * NHEAD
        rqb = row // RPR
        hv = (row - rqb * RPR) * NHEAD + head
        fo = rqb * FLAT + hv
        mt = Vec(fx.ptr_load(fx.add_offset(fx.get_iter(mt_t), row * 2), T.i32x2))
        cb = fx.Int32(mt[0])
        nl = fx.Int32(mt[1])
        # A row of one chunk was written by its chunk; flat heads past FLAT are padding.
        if (nl != fx.Int32(1)) & (hv < fx.Int32(FLAT)):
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
            for c0 in range(fx.Int32(0), nl, fx.Int32(CSL * WUNR)):
                oks = []
                lvs = []
                ovs = []
                for k in range_constexpr(WUNR):
                    c = fx.Int32(c0) + fx.Int32(CSL * k) + cg
                    oks.append(c < nl)
                    off = (cb + (c < nl).select(c, fx.Int32(0))) * NHEAD + head
                    lvs.append(fx.ptr_load(fx.add_offset(plp, off)))
                    ovs.append(fx.ptr_load(fx.add_offset(pop, off * DV + col), T.f16x8))
                lvs = [oks[k].select(fx.Float32(lvs[k]), negb) for k in range(WUNR)]
                mn = mrun
                for k in range_constexpr(WUNR):
                    mn = mn.maximumf(lvs[k])
                a0 = fmath.exp2((mrun - mn) * LOG2E)
                tot = tot * a0
                acc = Vec(acc * Vec.from_elements([a0] * CPT, Float32))
                for k in range_constexpr(WUNR):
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
            vscale = fx.Float32(fx.ptr_load(fx.get_iter(ks_t)))
            live = mrun > fx.Float32(-1.0e29)
            lsef = mrun + fmath.log2(tot.maximumf(fx.Float32(1.0e-38))) * LN2
            mul = live.select(vscale / tot.maximumf(fx.Float32(1.0e-38)), zerof)
            if cg == fx.Int32(0):
                fx.ptr_store(
                    Vec(acc * Vec.from_elements([mul] * CPT, Float32)).to(BFloat16),
                    fx.add_offset(fx.get_iter(out_t), fo * DV + col),
                )
            if tid == fx.Int32(0):
                fx.ptr_store(
                    Vec.from_elements([live.select(lsef, fx.Float32(float("-inf")))], Float32),
                    fx.add_offset(fx.get_iter(lse_t), fo),
                )

    @flyc.kernel
    def comb_kernel(po_t, pl_t, mt_t, out_t, lse_t, ks_t):
        tid = fx.thread_idx.x
        lane = tid % 64
        wv = _uni(tid // 64)
        g = fx.Int32(fx.block_idx.x)
        row = g // (NHEAD // HG)
        head = (g - row * (NHEAD // HG)) * HG + wv
        rqb = row // RPR
        hv = (row - rqb * RPR) * NHEAD + head
        fo = rqb * FLAT + hv
        mt = Vec(fx.ptr_load(fx.add_offset(fx.get_iter(mt_t), row * 2), T.i32x2))
        cb = fx.Int32(mt[0])
        nl = fx.Int32(mt[1])
        # A row of one chunk was written by its chunk; flat heads past FLAT are padding.
        if (nl != fx.Int32(1)) & (hv < fx.Int32(FLAT)):
            plp = fx.get_iter(pl_t)
            pop = fx.get_iter(po_t)
            negb = fx.Float32(NEGBIG)
            zerof = fx.Float32(0.0)
            # One wave a head, 8 value columns a lane: an online merge over the row's chunks in chunk order, CU
            # chunks' loads in flight (groups of CG past the row's chunk count issue none).
            col = lane * CPT
            mrun = negb
            tot = zerof
            acc = Vec.filled(CPT, 0.0, Float32)
            for c0 in range(fx.Int32(0), nl, fx.Int32(CU)):
                oks = []
                lvs = []
                ovs = []
                for q in range_constexpr(CU // CG):
                    lq = [negb] * CG
                    oq = [Vec.filled(CPT, 0.0, Float16)] * CG
                    if fx.Int32(c0) + fx.Int32(CG * q) < nl:
                        lq = []
                        oq = []
                        for k in range_constexpr(CG):
                            c = fx.Int32(c0) + fx.Int32(CG * q + k)
                            ok = c < nl
                            off = (cb + ok.select(c, fx.Int32(c0))) * NHEAD + head
                            lq.append(ok.select(fx.Float32(fx.ptr_load(fx.add_offset(plp, off))), negb))
                            oq.append(Vec(fx.ptr_load(fx.add_offset(pop, off * DV + col), T.f16x8)))
                    for k in range_constexpr(CG):
                        oks.append(fx.Int32(c0) + fx.Int32(CG * q + k) < nl)
                        lvs.append(lq[k])
                        ovs.append(oq[k])
                mn = mrun
                for k in range_constexpr(CU):
                    mn = mn.maximumf(lvs[k])
                a0 = fmath.exp2((mrun - mn) * LOG2E)
                tot = tot * a0
                acc = Vec(acc * Vec.from_elements([a0] * CPT, Float32))
                for k in range_constexpr(CU):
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
            vscale = fx.Float32(fx.ptr_load(fx.get_iter(ks_t)))
            live = mrun > fx.Float32(-1.0e29)
            lsef = mrun + fmath.log2(tot.maximumf(fx.Float32(1.0e-38))) * LN2
            mul = live.select(vscale / tot.maximumf(fx.Float32(1.0e-38)), zerof)
            fx.ptr_store(
                Vec(acc * Vec.from_elements([mul] * CPT, Float32)).to(BFloat16),
                fx.add_offset(fx.get_iter(out_t), fo * DV + col),
            )
            if lane == fx.Int32(0):
                fx.ptr_store(
                    Vec.from_elements([live.select(lsef, fx.Float32(float("-inf")))], Float32),
                    fx.add_offset(fx.get_iter(lse_t), fo),
                )

    @flyc.jit
    def launch_all(q_t, kv_t, bt_t, ln_t, g_t, mt_t, po_t, pl_t, out_t, lse_t, qs_t, ks_t, stream: fx.Stream):
        part_kernel(q_t, kv_t, bt_t, ln_t, g_t, mt_t, po_t, pl_t, out_t, lse_t, qs_t, ks_t).launch(
            grid=(nblk, 1, 1), block=(THREADS, 1, 1), stream=stream
        )
        if const_expr(WHOLE or MERGE):
            pass
        elif const_expr(rows >= WIDEROWS):
            comb_kernel(po_t, pl_t, mt_t, out_t, lse_t, ks_t).launch(
                grid=(rows * (NHEAD // HG), 1, 1), block=(64 * HG, 1, 1), stream=stream
            )
        else:
            comb_wide(po_t, pl_t, mt_t, out_t, lse_t, ks_t).launch(
                grid=(rows * NHEAD, 1, 1), block=(64 * CSL, 1, 1), stream=stream
            )

    def launch(q, kv_buffer, kv_indices, kv_indptr, g_kv_indptr, q_scale, kv_scale, o, lse):
        po = torch.empty((NSLOT * NHEAD * DV,), dtype=torch.float16, device=q.device)
        pl = torch.empty((NSLOT * NHEAD,), dtype=torch.float32, device=q.device)
        # In-launch merge: uncleared arrival words, counted only under this launch's tag; else (first chunk, count).
        mt = torch.empty((rows * (FLP if MERGE else 2),), dtype=torch.int32, device=q.device)
        launch_all(
            q.view(torch.int32).view(-1),
            from_c_void_p(Int32, kv_buffer.data_ptr(), assumed_align=16),
            kv_indices.view(-1),
            kv_indptr.view(-1),
            g_kv_indptr.view(-1),
            mt,
            po,
            pl,
            o.view(-1),
            lse.view(-1),
            q_scale.view(-1),
            kv_scale.view(-1),
            fx.Stream(torch.cuda.current_stream()),
        )

    return launch


def run(*, q, kv_buffer, kv_indptr, kv_indices, g_kv_indptr, q_scale, kv_scale, sm_scale, cp_rank, cp_world_size, o,
        lse, split):  # fmt: skip
    """Write the round-robin MLA verify of this request batch into o and lse."""
    # one build per power of two of kv_indices' entries, which bounds the split search and each row's length: a table
    # length first seen while serving compiles only past every one seen before
    width = 1 << max(kv_indices.numel() - 1, 1).bit_length()
    fn = _build(
        float(sm_scale), q.shape[0] * RPR, width, q.device.index, int(cp_rank), int(cp_world_size), split
    )
    fn(q, kv_buffer, kv_indices, kv_indptr, g_kv_indptr, q_scale, kv_scale, o, lse)
