"""FlyDSL causal MLA decode of a round-robin context-parallel shard (aiter's mla_decode_fwd_cprr) over fp8 rows:
every CTA plans each query's rows on the device and takes one chunk of one query's keys for half of the heads, its
logit and value waves a step apart over LDS tiles; f16 partials merge in chunk order, in-launch from FOLDROWS rows."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import scf as _scf
from flydsl.compiler import from_c_void_p
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import BFloat16, Float16, Float32, Int32, Int64, T
from flydsl.expr.typing import Vector as Vec

NHEAD = 128
HS = 2  # CTAs a chunk, each half of the heads
HC = NHEAD // HS
DQK = 576
DV = 512
BI = 32
# A key tile holds BI raw fp8 rows pitched RP bytes (the rows one K or V^T read touches start in distinct banks);
# three tiles rotate by step. The partial's f16 staging reuses the same LDS.
RP = DQK + 16
RPW = RP // 4
TILEW = BI * RPW
VTW = max(3 * TILEW, HC * DV // 2)
NQT = HC // 16
GEP_DYNAMIC = -(2**31)  # llvm.GEPOp's marker for an index taken from the dynamic operands
# Waves 0 .. NQW - 1 run the logits and softmax of TPW head tiles each (one K read feeds TPW MFMAs); the
# others run the value GEMM of VTILES value tiles of 16 dims for all heads, one step behind.
TPW = 2
NQW = NQT // TPW
NWT = 8
THREADS = NWT * 64
PWORDS = 64 * 4  # Int32 words of one head tile's f16 P
# Value waves NQW.. take VTILES tiles and gather VPAIRS piece pairs of every key: the two on the logit waves' SIMDs
# gather none (fp8 QK leaves them MFMA slack), and the two gathering SIMDs hold the same tile count.
VTILES = (6, 6, 5, 5, 5, 5)
VPAIRS = (5, 4, 0, 0, 5, 4)
assert sum(VTILES) == DV // 16 and 2 * sum(VPAIRS) == DQK // 16
CPT = DV // 64
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
NEGBIG = -1.0e30
MINIT = -1.0e20
TAU = 8.0  # rescale threshold (log2 units): P may reach 2^TAU between rescales
PLA = 4  # value-GEMM tile reads in flight ahead of their MFMA
QLA = 3  # logit-GEMM tile reads in flight ahead of their MFMA
SC1 = 16  # cache-policy bit of a write-through store: the kernel's end has no dirty lines of it to flush
VOLATILE = -(1 << 31)  # cache-policy bit of a volatile load (the sign bit of the i32 aux)
F16X2_ONES = 0x3C003C00  # the f16 pair (1, 1)
ROWRED = (0xB1, 0x4E, 0x141, 0x140)  # DPP xor 1, xor 2, row mirror, row half mirror
ROWSHR = 0x110  # DPP row_shr:0
ROWROR8 = 0x128  # DPP row_ror:8
MINSTEPS = 8  # the shortest chunk in steps
CSL = 2  # combine: column slices of a head, one wave each, which are also the chunk groups of a wave
MAXCH = 32  # most chunks a row: a group's arrival mask is one 32-bit word
WAIT_TICKS = 2000  # s_memrealtime ticks (100 MHz) a chunk waits for its group before handing off its share
TAG_H1 = 0x9E3779B97F4A7C15 - (1 << 64)  # odd multipliers of the launch tag (signed i64)
TAG_H2 = 0x632BE59BD9B4E019
FLINE = 32  # Int32 words between two groups' arrival words: one 128-byte line each
FOLDROWS = 12  # from this many rows the merge runs in the partial kernel; fewer rows run a separate combine
UCOLS = 64  # merge: value columns of a merge unit (8 lanes of 8)


def _keep_branch():
    """An empty side-effecting asm: keeps LLVM from if-converting the enclosing branch into selects."""
    _llvm.inline_asm(None, [], "", "", has_side_effects=True)


def _if_else(cond, then_fn, else_fn, types):
    """scf.if on cond whose branches yield the ir values then_fn() and else_fn() return, of the given types."""
    op = _scf.IfOp(cond.ir_value(), types, has_else=True)
    if len(op.regions[1].blocks) == 0:
        op.regions[1].blocks.append()
    for k, fn in enumerate((then_fn, else_fn)):
        with _ir.InsertionPoint(op.regions[k].blocks[0]):
            _scf.YieldOp(fn())
    return list(op.results)


def _lds_ptr(addr_i32):
    """!llvm.ptr<3> for an LDS byte address."""
    pt = fx.PointerType.get(fx.Int32.ir_type, address_space=fx.AddressSpace.Shared, alignment=4)
    p = fx.to_llvm_ptr(fx.inttoptr(pt, fx.Int64(fx.Uint32(addr_i32))))
    return p._value if hasattr(p, "_value") else p


def _gep(base, byte_off):
    """base + byte_off (a Python int or an Int32) as an LDS pointer."""
    if isinstance(byte_off, int):
        idx = []
        const = [byte_off]
    else:
        idx = [fx.Int32(byte_off).ir_value()]
        const = [GEP_DYNAMIC]
    return _llvm.GEPOp(base.type, base, idx, const, T.i8, None).result


@functools.cache
def _build(sm_scale, rows, width, dev, cp_rank, cp_world, qlen):
    """Compile the partial and combine kernels for rows queries, qlen a request, on one rank and for a table width: a
    power of two at least kv_indices' entries."""
    ncu = torch.cuda.get_device_properties(dev).multi_processor_count
    nblk = ncu
    NGRP = (rows + 63) // 64
    nplan = nblk // HS
    RCH = -(-nplan // rows)  # chunks a row of an even split
    CUNR = -(-RCH // CSL)  # combine: partial loads in flight a lane, an even split's row in one trip

    @fx.struct
    class Shared:
        """LDS: three key tiles rotating by step; P and the rescale factors (two parities each), 1 / sum per head."""

        vt: fx.Array[Int32, VTW, 16]
        pb: fx.Array[Int32, 2 * NWT * PWORDS, 16]
        ab: fx.Array[Float32, 2 * NWT * 16, 16]
        ib: fx.Array[Float32, NHEAD, 16]

    tmax = rows * ((width + BI - 1) // BI)
    # S = ceil(steps / (grid - rows)) always fits; hi - lo <= tot rows / (nblk (nblk - rows)) + 1 for any
    # tot <= tmax, so the bisection covers just that range.
    span = 2 + tmax * rows // (nplan * (nplan - rows))
    NBIS = 1
    while (1 << NBIS) <= span:
        NBIS += 1
    NSLOT = nblk  # chunk b's partial is slot b
    # Arrival words: one 64-bit word per (row, head half) group, each on its own line, then an abandon word per CTA.
    AOFF = rows * HS * FLINE
    FWN = AOFF + 2 * nblk
    FWB = FWN * 4
    MCBX = -(-RCH // 4) * 4  # merge: chunks a lane loads before consuming any, enough for an even split's row
    FOLD = rows >= FOLDROWS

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

    def _wmax(x):
        """Max of the non-negative Int32 x over the 64 lanes of the wave, as a scalar: DPP within each 16-lane row,
        then the four rows' maxima read out."""
        for ctrl in ROWRED:
            y = _dpp(x, ctrl)
            x = (y > x).select(y, x)
        r = [_lane(x, 16 * k) for k in range(4)]
        m = r[0]
        for k in range(1, 4):
            m = (r[k] > m).select(r[k], m)
        return m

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

    def _plan(kip, gip, lane):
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
            rb = rs // fx.Int32(qlen)
            qi = rs - rb * fx.Int32(qlen)
            rt = fx.Int32(fx.ptr_load(fx.add_offset(kip, rb)))
            loc = fx.Int32(fx.ptr_load(fx.add_offset(kip, rb + fx.Int32(1)))) - rt
            gl = fx.Int32(fx.ptr_load(fx.add_offset(gip, rb + fx.Int32(1)))) - fx.Int32(
                fx.ptr_load(fx.add_offset(gip, rb))
            )
            gpos = gl - fx.Int32(qlen + cp_rank) + qi
            gpc = (gpos < fx.Int32(0)).select(fx.Int32(0), gpos)
            ln = gpc // fx.Int32(cp_world) + fx.Int32(1)
            ln = (ln > loc).select(loc, ln)
            ln = (gpos < fx.Int32(0)).select(fx.Int32(0), ln)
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

        lo = (tot + fx.Int32(nplan - 1)) // nplan
        lo = (lo < fx.Int32(MINSTEPS)).select(fx.Int32(MINSTEPS), lo)
        hi = (tot + fx.Int32(nplan - rows - 1)) // (nplan - rows)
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
        return _wsum(n) <= fx.Int32(nplan)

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
    def part_kernel(q_t, kv_t, bt_t, kip_t, gip_t, mt_t, po_t, pl_t, out_t, lse_t, qs_t, ks_t, fw_t):
        tid = fx.thread_idx.x
        bx = fx.Int32(fx.block_idx.x)
        # This CTA's chunk and first head.
        b = bx // HS
        hb = (bx % HS) * HC
        # The logit scale (log2 units) and the value scale, read from the device scalars.
        vscale = fx.Float32(fx.ptr_load(fx.get_iter(ks_t)))
        scale2 = fx.Float32(fx.ptr_load(fx.get_iter(qs_t))) * vscale * fx.Float32(smul)

        lds = fx.SharedAllocator().allocate(Shared).peek()
        vi = lds.vt.ptr
        vt_llvm = _lds_ptr(fx.Int32(fx.ptrtoint(vi)))
        pbp = lds.pb.ptr
        abp = lds.ab.ptr
        ibp = lds.ib.ptr

        lane = tid % 64
        wave = tid // 64
        uw = _uni(wave)
        lr = lane % 16
        lg = lane // 16

        # The row-aligned split: the fewest steps S whose chunks of S steps, each in one row, fit the grid.
        pl, blo, bhi, nr = _plan(fx.get_iter(kip_t), fx.get_iter(gip_t), lane)
        for _, bs in range(fx.Int32(0), nr, fx.Int32(1), init=[blo, bhi]):
            lo_ = fx.Int32(bs[0])
            hi_ = fx.Int32(bs[1])
            mid = (lo_ + hi_) // 2
            fit = _fits(pl, mid)
            bres = yield [fit.select(lo_, mid + fx.Int32(1)), fit.select(mid, hi_)]
        S = fx.Int32(bres[1])
        if const_expr(FOLD):
            # No row takes more than MAXCH chunks, so a group's arrivals fit one mask word.
            mst = fx.Int32(0)
            for g in range_constexpr(NGRP):
                st_ = (pl[0][g] + fx.Int32(BI - 1)) // BI
                mst = (st_ > mst).select(st_, mst)
            mst = _wmax(mst)
            smin = (mst + fx.Int32(MAXCH - 1)) // MAXCH
            S = (S < smin).select(smin, S)
        orow, ocbase, ocrow, oln, och, ocnum, orowt = _place(pl, S, b, lane)

        def aligned_seg():
            """This CTA's chunk: (row, the row's first chunk, its chunk count, place in the row, partial slot, key start,
            key end, steps, the row's first table entry)."""
            osp = b - ocbase
            op0 = osp * och
            oen = op0 + och
            oen = (oen > oln).select(oln, oen)
            osn = oen - op0
            osn = (osn < fx.Int32(0)).select(fx.Int32(0), osn)
            osteps = (osn + fx.Int32(BI - 1)) // BI
            return orow, ocbase, ocrow, osp, b, op0, oen, osteps, orowt

        def _call(rt, name, args):
            """An LLVM intrinsic call's result."""
            return _llvm.call_intrinsic(rt, name, args, [], [])

        def split64(x):
            """The low and high Int32 words of the i64 x."""
            lo_ = fx.Int32(_arith.trunci(T.i32, x))
            hi_ = fx.Int32(_arith.trunci(T.i32, _arith.shrui(x, _arith.constant(T.i64, 32))))
            return lo_, hi_

        def usplit64(x):
            """split64 of a wave-uniform x, as scalars."""
            lo_, hi_ = split64(x)
            return _uni(lo_), _uni(hi_)

        def launch_tag():
            """The launch's tag, dispatch id * TAG_H1 + queue address * TAG_H2, as its low and high words made odd: the
            high word (so never zero) marks the arrival words, both words an abandon mark."""
            did = _call(T.i64, "llvm.amdgcn.dispatch.id", [])
            qptr = _call(_llvm.PointerType.get(4), "llvm.amdgcn.queue.ptr", [])
            qpi = _llvm.ptrtoint(T.i64, qptr)
            tag64 = _arith.addi(
                _arith.muli(did, _arith.constant(T.i64, TAG_H1)),
                _arith.muli(qpi, _arith.constant(T.i64, TAG_H2)),
            )
            tlo, thi = usplit64(tag64)
            return tlo | fx.Int32(1), thi | fx.Int32(1)

        def fold(row, cbase, crow, sp):
            """Publish this chunk's partial on its group's arrival word (the row's chunks of this head half), then merge
            its share of the group's units once all have published, each over the row's chunks in order. A chunk whose
            bounded wait runs out marks its share abandoned, and the chunk completing the group merges it."""
            hbi = bx % fx.Int32(HS)
            grp = row * fx.Int32(HS) + hbi
            zi = fx.Int32(0).ir_value()
            fw_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(fw_t), num_records_bytes=FWB))
            # lane 0 alone performs the word's atomics: every other lane's offset is out of range, so it is dropped
            woff = (lane == fx.Int32(0)).select(grp * (FLINE * 4), fx.Int32(FWB))
            fv0 = Vec(rocdl.raw_ptr_buffer_load(T.i32x2, fw_rs, woff.ir_value(), zi, aux=SC1))
            rocdl.s_waitcnt(vmcnt=0)  # every wave's partial stores land before the arrival says so
            fx.barrier()
            if uw == fx.Int32(0):
                mlo, thi = launch_tag()
                mybit = fx.Int32(1) << sp
                full = ((fx.Int32(1) << (crow - fx.Int32(1))) - fx.Int32(1)) * fx.Int32(2) + fx.Int32(1)
                pub = Vec.from_elements([mybit, thi], Int32).bitcast(Int64)[0]
                w_lo = _uni(fx.Int32(fv0[0]))
                w_hi = _uni(fx.Int32(fv0[1]))

                def ours(lo_, hi_):
                    return (hi_ == thi) & (lo_ != fx.Int32(0))

                def atom_or(val, off):
                    return _call(
                        T.i64,
                        "llvm.amdgcn.raw.ptr.buffer.atomic.or.i64",
                        [val, fw_rs, off.ir_value(), zi, zi],
                    )

                def do_or():
                    o_lo, o_hi = usplit64(atom_or(pub.ir_value(), woff))
                    return [o_lo.ir_value(), o_hi.ir_value()]

                def do_claim():
                    """Claim a word an earlier launch left for this launch, as if it were zero; a failed claim returns
                    the word a partner claimed, which this chunk then ORs into."""
                    wold = Vec.from_elements([w_lo, w_hi], Int32).bitcast(Int64)[0]
                    r = rocdl.raw_ptr_buffer_atomic_cmpswap(
                        T.i64, pub.ir_value(), wold.ir_value(), fw_rs, woff.ir_value(), zi
                    )
                    r_lo, r_hi = usplit64(r)
                    won = (r_lo == w_lo) & (r_hi == w_hi)
                    return _if_else(won, lambda: [zi, zi], do_or, [T.i32, T.i32])

                zero = (w_lo == fx.Int32(0)) & (w_hi == fx.Int32(0))
                owned = ours(w_lo, w_hi) | zero
                o_lo, o_hi = (fx.Int32(x) for x in _if_else(owned, do_or, do_claim, [T.i32, T.i32]))
                arrived = ours(o_lo, o_hi).select(o_lo, fx.Int32(0)) | mybit

                def done_of(c_lo, c_hi):
                    """The group is complete: the word is full, or this chunk's bit is gone (the completer zeroed it)."""
                    return ((c_lo & mybit) == fx.Int32(0)) | (ours(c_lo, c_hi) & (c_lo == full))

                def completer():
                    """Every chunk has published: the word goes back to zero, which the next launch ORs into without a
                    claim, and the waiters take their bit's absence as complete."""
                    rocdl.raw_ptr_buffer_store(
                        Vec.from_elements([fx.Int32(0), fx.Int32(0)], Int32).ir_value(),
                        fw_rs,
                        woff.ir_value(),
                        zi,
                        aux=_ir.IntegerAttr.get(T.i32, SC1),
                    )
                    return [fx.Int32(1).ir_value(), fx.Int32(1).ir_value()]

                def waiter():
                    """Poll the word by volatile coherent loads (polling by atomics queues the waiters behind each
                    other) until the group completes or WAIT_TICKS pass."""
                    t0 = _call(T.i64, "llvm.amdgcn.s.memrealtime", [])
                    wop = _scf.WhileOp([T.i32], [zi])
                    bb = wop.before.blocks.append(T.i32)
                    with _ir.InsertionPoint(bb):
                        st_ = bb.arguments[0]
                        _scf.ConditionOp(_arith.cmpi(_arith.CmpIPredicate.eq, st_, zi), [st_])
                    ab = wop.after.blocks.append(T.i32)
                    with _ir.InsertionPoint(ab):
                        cv = Vec(
                            rocdl.raw_ptr_buffer_load(T.i32x2, fw_rs, woff.ir_value(), zi, aux=SC1 | VOLATILE)
                        )
                        c_lo = _uni(fx.Int32(cv[0]))
                        c_hi = _uni(fx.Int32(cv[1]))
                        done = done_of(c_lo, c_hi)
                        now = _call(T.i64, "llvm.amdgcn.s.memrealtime", [])
                        late = _arith.cmpi(
                            _arith.CmpIPredicate.sgt, _arith.subi(now, t0), _arith.constant(T.i64, WAIT_TICKS)
                        )
                        nst = _arith.select(
                            done.ir_value(),
                            fx.Int32(1).ir_value(),
                            _arith.select(late, fx.Int32(2).ir_value(), zi),
                        )
                        _scf.YieldOp([nst])
                    res = fx.Int32(wop.results[0])

                    def give_up():
                        """Mark this chunk's share abandoned, then look once more: a group completed meanwhile may not
                        have seen the mark, so the share is merged here too (the same bits)."""
                        mark = Vec.from_elements([mlo, thi], Int32).bitcast(Int64)[0]
                        aoff = (lane == fx.Int32(0)).select((fx.Int32(AOFF) + bx * 2) * 4, fx.Int32(FWB))
                        _call(
                            T.i64,
                            "llvm.amdgcn.raw.ptr.buffer.atomic.swap.i64",
                            [mark.ir_value(), fw_rs, aoff.ir_value(), zi, zi],
                        )
                        rocdl.s_waitcnt(vmcnt=0)
                        c_lo, c_hi = usplit64(atom_or(_arith.constant(T.i64, 0), woff))
                        return [done_of(c_lo, c_hi).select(fx.Int32(1), fx.Int32(0)).ir_value()]

                    m = _if_else(res == fx.Int32(2), give_up, lambda: [res.ir_value()], [T.i32])
                    return [m[0], zi]

                dec = _if_else(arrived == full, completer, waiter, [T.i32, T.i32])
                fx.ptr_store(
                    Vec.from_elements([fx.Int32(dec[0]), fx.Int32(dec[1])], Int32), fx.add_offset(pbp, 0)
                )
            fx.barrier()
            dv = Vec(fx.ptr_load(fx.add_offset(pbp, 0), T.i32x2))
            mode = _uni(fx.Int32(dv[0]))
            isc = _uni(fx.Int32(dv[1]))

            po_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(po_t)))
            pl_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(pl_t)))
            ofp = fx.get_iter(out_t)
            lsp = fx.get_iter(lse_t)
            negb = fx.Float32(NEGBIG)
            zerof = fx.Float32(0.0)
            UPH = DV // UCOLS  # units a head
            NU = HC * UPH
            LPU = UCOLS // CPT  # lanes a unit

            def merge_unit(u):
                """Unit u of the group: head u // UPH of the half, columns UCOLS (u % UPH) ..; this lane's CPT of them,
                an online merge over the row's chunks, MCBX chunks' loads issued before any is consumed."""
                h = u // fx.Int32(UPH)
                e = u - h * fx.Int32(UPH)
                col = e * fx.Int32(UCOLS) + (tid % fx.Int32(LPU)) * CPT
                mrun = negb
                tot = zerof
                acc = Vec.filled(CPT, 0.0, Float32)
                for c0 in range(fx.Int32(0), crow, fx.Int32(MCBX)):
                    oks = []
                    lvs = []
                    ovs = []
                    for k in range_constexpr(MCBX):
                        c = fx.Int32(c0) + fx.Int32(k)
                        ok = c < crow
                        off = (cbase + ok.select(c, fx.Int32(0))) * NHEAD + hb + h
                        oks.append(ok)
                        lvs.append(rocdl.raw_ptr_buffer_load(T.i32, pl_rs, (off * 4).ir_value(), zi, aux=SC1))
                        pof = ((off * DV + col) * 2).ir_value()
                        ovs.append(rocdl.raw_ptr_buffer_load(T.i32x4, po_rs, pof, zi, aux=SC1))
                    lvs = [oks[k].select(fx.Int32(lvs[k]).bitcast(Float32), negb) for k in range(MCBX)]
                    mn = mrun
                    for k in range_constexpr(MCBX):
                        mn = mn.maximumf(lvs[k])
                    a0 = fmath.exp2((mrun - mn) * LOG2E)
                    tot = tot * a0
                    acc = Vec(acc * Vec.from_elements([a0] * CPT, Float32))
                    for k in range_constexpr(MCBX):
                        w = oks[k].select(fmath.exp2((lvs[k] - mn) * LOG2E), zerof)
                        tot = tot + w
                        acc = Vec(
                            fx.fma(
                                Vec(ovs[k]).bitcast(Float16).to(Float32),
                                Vec.from_elements([w] * CPT, Float32),
                                acc,
                            )
                        )
                    mrun = mn
                live = mrun > fx.Float32(-1.0e29)
                lsef = mrun + fmath.log2(tot.maximumf(fx.Float32(1.0e-38))) * LN2
                mul = live.select(vscale / tot.maximumf(fx.Float32(1.0e-38)), zerof)
                gh = row * NHEAD + hb + h
                fx.ptr_store(
                    Vec(acc * Vec.from_elements([mul] * CPT, Float32)).to(BFloat16),
                    fx.add_offset(ofp, gh * DV + col),
                )
                if (tid % fx.Int32(LPU) == fx.Int32(0)) & (e == fx.Int32(0)):
                    fx.ptr_store(
                        Vec.from_elements([live.select(lsef, fx.Float32(float("-inf")))], Float32),
                        fx.add_offset(lsp, gh),
                    )

            def merge_share(j):
                """Chunk j's share of the group's units, THREADS // LPU units a pass."""
                u0 = j * fx.Int32(NU) // crow
                u1 = (j + fx.Int32(1)) * fx.Int32(NU) // crow
                for u in range(u0 + tid // fx.Int32(LPU), u1, fx.Int32(THREADS // LPU)):
                    merge_unit(fx.Int32(u))

            if mode != fx.Int32(0):
                merge_share(sp)
            if isc != fx.Int32(0):
                # the completer then merges the shares of the chunks that gave up waiting, as their abandon words show
                if uw == fx.Int32(0):
                    mlo, thi = launch_tag()
                    inr = lane < crow
                    aoff = inr.select(
                        (fx.Int32(AOFF) + ((cbase + lane) * fx.Int32(HS) + hbi) * 2) * 4, fx.Int32(FWB)
                    )
                    a = _call(
                        T.i64,
                        "llvm.amdgcn.raw.ptr.buffer.atomic.or.i64",
                        [_arith.constant(T.i64, 0), fw_rs, aoff.ir_value(), zi, zi],
                    )
                    a_lo, a_hi = split64(a)
                    gone = inr & (a_lo == mlo) & (a_hi == thi)
                    abw = _uni(fx.Int32(_arith.trunci(T.i32, rocdl.ballot(T.i64, gone))))
                    fx.ptr_store(Vec.from_elements([abw, abw], Int32), fx.add_offset(pbp, 4))
                fx.barrier()
                abm = _uni(fx.Int32(Vec(fx.ptr_load(fx.add_offset(pbp, 4), T.i32x2))[0]))
                for j in range(fx.Int32(0), crow, fx.Int32(1)):
                    if ((abm >> fx.Int32(j)) & fx.Int32(1)) != fx.Int32(0):
                        merge_share(fx.Int32(j))

        def seg_body():
            """The chunk's partial, or for a row's only chunk its output."""
            row, cbase, crow, sp, slot, pos0, end, nsteps, rowt = aligned_seg()
            # one CTA of a chunk's head split publishes the row's chunks
            if tid + sp + hb == fx.Int32(0):
                fx.ptr_store(
                    Vec.from_elements([cbase, crow], Int32),
                    fx.add_offset(fx.get_iter(mt_t), row * 2),
                )

            # The pool comes as a raw pointer: it may span more than 2^31 words, past what a tensor argument's
            # 32-bit shape or a 32-bit element offset reaches, so a row's address is formed in 64 bits.
            kvbase = fx.Int64(fx.ptrtoint(kv_t))
            kvrow = fx.PointerType.get(fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=16)

            def kv_row(sidx):
                """Pool row sidx (an Int32 table entry, sign-extended as an element offset would be)."""
                wide = fx.Int64(_arith.ExtSIOp(T.i64, fx.Int32(sidx).ir_value()).result)
                return fx.inttoptr(kvrow, kvbase + wide * DQK)

            btp = fx.get_iter(bt_t)
            kk = tid % BI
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

            def gload(sidx, goff, gstr, c):
                """Piece c of this thread's 16-byte fp8 pieces of pool row sidx: int32 offset goff + gstr c."""
                return fx.ptr_load(fx.add_offset(kv_row(sidx), goff + c * gstr), T.i32x4)

            def store_piece(words, sb, lstr, ioff, c):
                """Store piece c (16 raw fp8 bytes, words[c]) at int32 offset sb + lstr c + ioff."""
                fx.ptr_store(Vec(words[c]), fx.add_offset(vi, sb + ioff + c * lstr))

            def conv_loop_part(words, sb, lstr, ioff, sidx, goff, gstr):
                """Store every piece, reissuing each piece's load for the key of pool row sidx into the freed
                registers, one piece at a time."""
                out = []
                for c in range_constexpr(len(words)):
                    store_piece(words, sb, lstr, ioff, c)
                    out.append(gload(sidx, goff, gstr, c))
                    rocdl.sched_barrier(0)
                return out

            # PV(-1) of the first step must add exactly zero: tile 2's value bytes, P parity 1 and alpha parity 1.
            zi4 = Vec.filled(4, 0, Int32)
            for z in range_constexpr(2):
                zt = tid + fx.Int32(THREADS * z)
                fx.ptr_store(zi4, fx.add_offset(vi, 2 * TILEW + (zt // 32) * RPW + (zt % 32) * 4))
            fx.ptr_store(zi4, fx.add_offset(pbp, NWT * PWORDS + tid * 4))
            if tid < fx.Int32(NWT * 16):
                fx.ptr_store(
                    Vec.from_elements([fx.Float32(1.0)], Float32),
                    fx.add_offset(abp, NWT * 16 + tid),
                )
            # V^T by ds_read_b64_tr_b8: a lane's 8 keys 8 lg .. 8 lg + 7 of dim lr of a 16-dim value tile.
            vofs = (8 * lg + lr // 2) * RP + 8 * (lr % 2)

            def pv_offsets(n0, ndv):
                """Per-lane LDS byte offsets of value tiles n0 .. n0 + ndv - 1 (n0 wave-uniform) within a tile."""
                return [vofs + (n0 + fx.Int32(d)) * 16 for d in range(ndv)]

            def pv_read(off, base):
                """V^T operand at byte off of the tile at byte base: 8 fp8 widened exactly to f16."""
                vr = Vec(rocdl.ds_read_tr8_b64(T.vec(2, T.i32), _gep(vt_llvm, base + off)).result)
                f = []
                for w2 in range_constexpr(2):
                    w = fx.Int32(vr[w2]).ir_value()
                    for sel in (False, True):
                        pk = Vec(rocdl.cvt_scalef32_pk_f16_fp8(T.vec(2, T.f16), w, one_f, sel))
                        f.append(fx.Int32(pk.bitcast(Int32)[0]))
                return Vec.from_elements(f, Int32).bitcast(Float16)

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
                    ).bitcast(Float16)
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
                        acc[ndv * h + d] = Vec(rocdl.mfma_f32_16x16x32_f16(T.f32x4, [vb[d], ph, aa[d]]))
                return acc

            nm1 = (nsteps > fx.Int32(0)).select(nsteps - fx.Int32(1), fx.Int32(0))

            def pv_only(acc, poffs, itv):
                """Step itv of a value wave without key stores: PV(itv - 1) only."""
                fx.barrier()
                return pv_step(
                    acc,
                    poffs,
                    ((itv + fx.Int32(2)) % fx.Int32(3)) * (TILEW * 4),
                    fx.Int32(1) - (itv & fx.Int32(1)),
                )

            def store_out(acc, n0, ndv):
                """Stage the normalized partial in LDS (row-major by head, 16-byte chunks XOR-swizzled by head): lane holds
                head 16h + lr, value dims 16 (n0 + d) + 4lg .. +4. A row's only chunk stages its bf16 output (kv_scale
                already in), any other an f16 partial (11 bits: the combine's one rounding to bf16 dominates)."""
                only = crow == fx.Int32(1)
                for h in range_constexpr(NQT):
                    ivh = fx.Float32(fx.ptr_load(fx.add_offset(ibp, 16 * h + lr)))
                    hrow = fx.Int32(16 * h) + lr
                    for d in range_constexpr(ndv):
                        vals = Vec.from_elements(
                            [fx.Float32(acc[ndv * h + d][e]) * ivh for e in range(4)],
                            Float32,
                        )
                        wb = vals.to(BFloat16).bitcast(Int32)
                        wh = vals.to(Float16).bitcast(Int32)
                        wv = Vec.from_elements(
                            [only.select(fx.Int32(wb[k]), fx.Int32(wh[k])) for k in range(2)], Int32
                        )
                        chk = (n0 + fx.Int32(d)) * 2 + lg // 2
                        off = hrow * (DV // 2) + (chk ^ ((lr % 8) * 2)) * 4 + (lg % 2) * 2
                        fx.ptr_store(wv, fx.add_offset(vi, off))

            def staged(u):
                """16-byte chunk u of the staged partial, in head-major order."""
                hrow = u // (DV // 8)
                chk = u % (DV // 8)
                return fx.ptr_load(
                    fx.add_offset(vi, hrow * (DV // 2) + (chk ^ ((hrow % 8) * 2)) * 4),
                    T.i32x4,
                )

            def flush_out():
                """Every thread copies 16-byte chunks of the staged partial to global, contiguous across lanes, as
                buffer stores of cache policy SC1."""
                po_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(po_t)))
                obase = slot * (NHEAD * DV) + hb * DV
                for k in range_constexpr(HC * DV // 8 // THREADS):
                    u = tid + fx.Int32(k * THREADS)
                    rocdl.raw_ptr_buffer_store(
                        Vec(staged(u)).ir_value(),
                        po_rs,
                        ((obase + u * 8) * 2).ir_value(),
                        fx.Int32(0).ir_value(),
                        aux=_ir.IntegerAttr.get(T.i32, SC1),
                    )

            if uw < fx.Int32(NQW):
                qp = fx.get_iter(q_t)
                # q stays fp8: per head tile the B operands of 4 wide-K MFMAs (32 dims a lane) and the rope pair.
                qv = []
                for j in range_constexpr(TPW):
                    qbase = (row * NHEAD + hb + (uw * TPW + j) * 16 + lr) * (DQK // 4) + 8 * lg
                    ws = []
                    for bb in range_constexpr(4):
                        lo = Vec(fx.ptr_load(fx.add_offset(qp, qbase + 32 * bb), T.i32x4))
                        hi = Vec(fx.ptr_load(fx.add_offset(qp, qbase + 32 * bb + 4), T.i32x4))
                        ws.append(
                            Vec.from_elements([fx.Int32(x[i]) for x in (lo, hi) for i in range(4)], Int32)
                        )
                    rq = Vec(fx.ptr_load(fx.add_offset(qp, qbase - 4 * lg + DV // 4), T.i32x4)).bitcast(Int64)
                    ws.append([rq[0], rq[1]])
                    qv.append(ws)
                # The Q loads land before the loop, so the waitcnt pass emits no vmcnt waits inside it.
                rocdl.s_waitcnt(vmcnt=0)
                init = []
                for j in range_constexpr(TPW):
                    init = init + [fx.Float32(MINIT), fx.Float32(0.0)]
                one_e8 = fx.Int32(0x7F7F7F7F).ir_value()  # unit E8M0 scale in every byte
                ones2 = Vec.from_elements([fx.Int32(F16X2_ONES)], Int32).bitcast(Float16).ir_value()
                # QK tile t's MFMA row m reads key 8 (m // 4) + 4 t + m % 4, so that C element e of lane group lg is
                # key 8 lg + 4 t + e: a lane's 8 weights are P's keys 8 lg .. 8 lg + 7 for the value GEMM.
                rrow = [8 * (lr // 4) + 4 * t + lr % 4 for t in range(2)]
                kofs = [rrow[t] * RPW + 8 * lg for t in range(2)]
                rofs = [rrow[t] * RPW + DV // 4 + 4 * lg for t in range(2)]

                def kread(kbase, u):
                    """A operand of QK unit u = 5 t + bb of the tile at word kbase: 128 latent dims (bb < 4) or the
                    64 rope dims (bb = 4) of the keys of tile t."""
                    t, bb = divmod(u, 5)
                    if const_expr(bb < 4):
                        lo = Vec(fx.ptr_load(fx.add_offset(vi, kbase + kofs[t] + 32 * bb), T.i32x4))
                        hi = Vec(fx.ptr_load(fx.add_offset(vi, kbase + kofs[t] + 32 * bb + 4), T.i32x4))
                        return Vec.from_elements([fx.Int32(x[i]) for x in (lo, hi) for i in range(4)], Int32)
                    return Vec(fx.ptr_load(fx.add_offset(vi, kbase + rofs[t]), T.i32x4)).bitcast(Int64)

                # Steps 0 .. nsteps - 1; the value waves' extra step (PV of the last) is matched by one barrier.
                for it, st in range(fx.Int32(0), nsteps, fx.Int32(1), init=init):
                    itv = fx.Int32(it)
                    bpos = pos0 + itv * BI
                    cur = itv % fx.Int32(3)
                    par = itv & fx.Int32(1)

                    # One barrier a step: tile it is complete, P / alpha of step it - 2 are consumed, and every
                    # wave is done with tile it - 2, whose buffer this step's stores overwrite.
                    fx.barrier()
                    sa = [[Vec.filled(4, 0.0, Float32), Vec.filled(4, 0.0, Float32)] for _ in range(TPW)]
                    kbase = cur * TILEW
                    kvs = [kread(kbase, v) for v in range(QLA)]
                    rocdl.sched_barrier(0)
                    for u in range_constexpr(10):
                        t, bb = divmod(u, 5)
                        for j in range_constexpr(TPW):
                            if const_expr(bb < 4):
                                sa[j][t] = Vec(
                                    rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                                        T.f32x4, [kvs[u], qv[j][bb], sa[j][t], 0, 0, 0, one_e8, 0, one_e8]
                                    )
                                )
                            else:
                                for h in range_constexpr(2):
                                    sa[j][t] = Vec(
                                        rocdl.mfma_f32_16x16x32_fp8_fp8(
                                            T.f32x4, [kvs[u][h], qv[j][4][h], sa[j][t]]
                                        )
                                    )
                        if u + QLA < 10:
                            kvs.append(kread(kbase, u + QLA))
                        rocdl.sched_barrier(0)
                    # Raw logits; the scale is applied by the max (exact: scale2 > 0) and folded into the exponent.
                    sv = [fx.Float32(sa[j][t][e]) for j in range(TPW) for t in range(2) for e in range(4)]
                    # Only the chunk's last step can hold keys past its end: a uniform branch. They are masked with
                    # -inf, which weighs them 0 at any logit scale (the step holds a key of its own, so the max stays
                    # finite).
                    if bpos + fx.Int32(BI) > end:
                        _keep_branch()
                        kb = bpos + 8 * lg
                        sv = [
                            (kb + fx.Int32(i % 8) < end).select(sv[i], fx.Float32(float("-inf")))
                            for i in range(8 * TPW)
                        ]
                    # The running sum stays a per-lane partial, reduced after the loop; the cross-lane max runs only
                    # when a ballot on the lane-local maxima finds a head that gained more than TAU.
                    mr = [fx.Float32(st[2 * j]) for j in range(TPW)]
                    rr = [fx.Float32(st[2 * j + 1]) for j in range(TPW)]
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
                    rrs = list(rr)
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
                        rrs = [rr[j] * alph[j] for j in range(TPW)]
                    nst = []
                    for j in range_constexpr(TPW):
                        tq = uw * TPW + j
                        alpha = alph[j]
                        fx.ptr_store(
                            Vec.from_elements([alpha], Float32),
                            fx.add_offset(abp, par * (NWT * 16) + tq * 16 + lr),
                        )
                        s2 = Vec.from_elements([scale2, scale2], Float32)
                        nm2 = Vec.from_elements([-mnew[j], -mnew[j]], Float32)
                        pv = []
                        for e in range_constexpr(4):
                            sv2 = Vec.from_elements([sv[8 * j + 2 * e], sv[8 * j + 2 * e + 1]], Float32)
                            x2 = Vec(fx.fma(sv2, s2, nm2))
                            pv = pv + [fmath.exp2(fx.Float32(x2[i]), fastmath="afn") for i in range(2)]
                        pf8 = Vec.from_elements(pv, Float32).to(Float16)
                        fx.ptr_store(
                            pf8.bitcast(Int32),
                            fx.add_offset(pbp, par * (NWT * PWORDS) + tq * PWORDS + lane * 4),
                        )
                        # The sum of the weights the value GEMM uses (f16), so normalizing cancels their rounding; the
                        # LSE takes it too (it differs from the f32 sum by f16 rounding, far below the LSE tolerance).
                        # Summed by packed dot products with (1, 1) into the running sum: products by one are exact.
                        pw = Vec(pf8).bitcast(Int32)
                        rsum = fx.Float32(rrs[j]).ir_value()
                        for k in range_constexpr(4):
                            ph = Vec.from_elements([fx.Int32(pw[k])], Int32).bitcast(Float16).ir_value()
                            rsum = rocdl.fdot2(T.f32, ph, ones2, rsum).result
                        nst = nst + [mnew[j], fx.Float32(rsum)]
                    res = yield nst

                fx.barrier()
                for j in range_constexpr(TPW):
                    mrun = fx.Float32(res[2 * j])
                    o = _swap(fx.Float32(res[2 * j + 1]), False)
                    rrun = o[0] + o[1]
                    o = _swap(rrun, True)
                    rrun = o[0] + o[1]
                    nonempty = rrun > fx.Float32(0.0)
                    # A row's only chunk writes the output: kv_scale joins before its one rounding to bf16.
                    inv = nonempty.select(
                        (crow == fx.Int32(1)).select(vscale, fx.Float32(1.0)) / rrun, fx.Float32(0.0)
                    )
                    lsev = nonempty.select(
                        (mrun + fmath.log2(rrun.maximumf(fx.Float32(1.0e-38)))) * LN2,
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
                                fx.add_offset(fx.get_iter(lse_t), row * NHEAD + hb + hq),
                            )
                        else:
                            # write-through, as the partial: other CTAs merge it in this launch
                            pl_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(pl_t)))
                            rocdl.raw_ptr_buffer_store(
                                lsev.ir_value(),
                                pl_rs,
                                ((slot * NHEAD + hb + hq) * 4).ir_value(),
                                fx.Int32(0).ir_value(),
                                aux=_ir.IntegerAttr.get(T.i32, SC1),
                            )
                fx.barrier()
                # The value waves stage the partial in LDS between these two barriers; the asm keeps them distinct.
                _keep_branch()
                fx.barrier()
            else:
                # Value waves run PV(it - 1), a branch each: constant tile and piece offsets beat selected ones.
                def value_wave(pn0, ndv, p0, nw):
                    """A value wave: ndv value tiles from pn0, and pieces p0 .. p0 + 2 nw - 1 of every key (none when nw
                    is 0)."""
                    poffs = pv_offsets(pn0, ndv)
                    NA = NQT * ndv
                    # Pieces p0 + j + 2 c (c < nw, j = lane // BI) of every key: one contiguous span of the row.
                    go6 = (p0 + lane // BI) * 4
                    sb6 = kk * RPW + go6
                    LS6 = 8
                    # Gathers run two steps ahead in two register sets, two steps a trip; each step's slot load
                    # issues before its gathers, so waiting on it two steps on leaves the younger gathers in flight.
                    ss = [slot_at(pos0 + k * BI + kk) for k in range(5)]
                    ws = [[gload(ss[k], go6, LS6, c) for c in range(nw)] for k in range(3)]
                    for c in range_constexpr(nw):
                        store_piece(ws[0], sb6, LS6, fx.Int32(0), c)

                    def vstep(itv, acc, words, slot_use):
                        """Step itv: PV(itv - 1), then keys of step itv + 1 into tile itv + 1 and gathers of
                        step itv + 3."""
                        prv = (itv + fx.Int32(2)) % fx.Int32(3)
                        nxt = (itv + fx.Int32(1)) % fx.Int32(3)
                        ppar = fx.Int32(1) - (itv & fx.Int32(1))
                        fx.barrier()
                        snew = slot_at(pos0 + itv * BI + 5 * BI + kk)
                        rocdl.sched_barrier(0)
                        acc = pv_step(acc, poffs, prv * (TILEW * 4), ppar)
                        rocdl.sched_barrier(0)
                        gout = conv_loop_part(words, sb6, LS6, nxt * TILEW, slot_use, go6, LS6)
                        return acc, gout, snew

                    init = [Vec.filled(4, 0.0, Float32) for _ in range(NA)] + ws[1] + ws[2] + ss[3:]
                    # Two steps a trip up to step nsteps - 2; the last two steps run PV only, as above.
                    for i2, st in range(fx.Int32(0), nm1 // 2, fx.Int32(1), init=init):
                        acc = [Vec(st[n]) for n in range(NA)]
                        wx = [st[NA + c] for c in range(nw)]
                        wy = [st[NA + nw + c] for c in range(nw)]
                        sx = fx.Int32(st[NA + 2 * nw])
                        sy = fx.Int32(st[NA + 2 * nw + 1])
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
                            [res[NA + c] for c in range(nw)],
                            fx.Int32(res[NA + 2 * nw]),
                        )
                    if nsteps > fx.Int32(0):
                        acc = pv_only(acc, poffs, nsteps - fx.Int32(1))
                    acc = pv_only(acc, poffs, nsteps)
                    fx.barrier()
                    store_out(acc, pn0, ndv)
                    fx.barrier()

                def vwave(i):
                    """Value wave NQW + i."""
                    value_wave(fx.Int32(sum(VTILES[:i])), VTILES[i], 2 * sum(VPAIRS[:i]), VPAIRS[i])

                if uw == fx.Int32(NQW):
                    vwave(0)
                else:
                    if uw == fx.Int32(NQW + 4):
                        vwave(4)
                    else:
                        if uw == fx.Int32(NQW + 1):
                            vwave(1)
                        else:
                            if uw == fx.Int32(NQW + 5):
                                vwave(5)
                            else:
                                first = uw == fx.Int32(NQW + 2)
                                pn0 = first.select(fx.Int32(sum(VTILES[:2])), fx.Int32(sum(VTILES[:3])))
                                value_wave(pn0, VTILES[2], 0, 0)

            ofp = fx.get_iter(out_t)
            if crow == fx.Int32(1):
                # The row's only chunk: its staged partial is the output, and the combine skips the row.
                for k in range_constexpr(HC * DV // 8 // THREADS):
                    u = tid + fx.Int32(k * THREADS)
                    wv = Vec(staged(u)).bitcast(BFloat16)
                    fx.ptr_store(wv, fx.add_offset(ofp, (row * NHEAD + hb) * DV + u * 8))
            else:
                flush_out()
                if const_expr(FOLD):
                    fold(row, cbase, crow, sp)

        # CTAs past the last chunk have nothing to do.
        if b < ocnum:
            seg_body()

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
    def comb_kernel(po_t, pl_t, mt_t, out_t, lse_t, ks_t):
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
                    ovs.append(fx.ptr_load(fx.add_offset(pop, off * DV + col), T.f16x8))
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
            vscale = fx.Float32(fx.ptr_load(fx.get_iter(ks_t)))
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
    def launch_all(
        q_t, kv_t, bt_t, kip_t, gip_t, mt_t, po_t, pl_t, out_t, lse_t, qs_t, ks_t, fw_t, stream: fx.Stream
    ):
        part_kernel(q_t, kv_t, bt_t, kip_t, gip_t, mt_t, po_t, pl_t, out_t, lse_t, qs_t, ks_t, fw_t).launch(
            grid=(nblk, 1, 1), block=(THREADS, 1, 1), stream=stream
        )
        if const_expr(not FOLD):
            comb_kernel(po_t, pl_t, mt_t, out_t, lse_t, ks_t).launch(
                grid=(rows * NHEAD, 1, 1), block=(64 * CSL, 1, 1), stream=stream
            )

    def launch(q, kv_buffer, kv_indices, kv_indptr, g_kv_indptr, q_scale, kv_scale, o, lse):
        po = torch.empty((NSLOT * NHEAD * DV,), dtype=torch.float16, device=q.device)
        pl = torch.empty((NSLOT * NHEAD,), dtype=torch.float32, device=q.device)
        mt = torch.empty((rows * 2,), dtype=torch.int32, device=q.device)
        fw = torch.empty((FWN,), dtype=torch.int32, device=q.device)  # uncleared: words count by launch tag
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
            fw,
            fx.Stream(torch.cuda.current_stream()),
        )

    return launch


def run(*, q, kv_buffer, kv_indptr, kv_indices, g_kv_indptr, q_scale, kv_scale, sm_scale, cp_rank, cp_world_size, o,
        lse):  # fmt: skip
    """Write the causal MLA decode of this request batch's queries into o and lse."""
    # one build per power of two of kv_indices' entries, which bounds the split search and each row's length: a table
    # length first seen while serving compiles only past every one seen before
    width = 1 << max(kv_indices.numel() - 1, 1).bit_length()
    batch, qlen = q.shape[:2]
    fn = _build(float(sm_scale), batch * qlen, width, q.device.index, int(cp_rank), int(cp_world_size), qlen)
    fn(q, kv_buffer, kv_indices, kv_indptr, g_kv_indptr, q_scale, kv_scale, o, lse)
