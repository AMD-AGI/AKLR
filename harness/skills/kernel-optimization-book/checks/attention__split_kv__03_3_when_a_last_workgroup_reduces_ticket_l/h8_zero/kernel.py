"""Sparse MLA decode (DSA, kv_b_proj absorbed) in FlyDSL: each workgroup gathers its share of a token's top-k
KV rows into a wave-private LDS ring by buffer-to-LDS DMA, weighs them with fp8 MFMAs and an online softmax,
and the top-k splits merge in the same launch through arrival words tagged with the launch's dispatch."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, scf
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import BFloat16, Float32, Int32, Int64, T
from flydsl.expr.typing import Vector as Vec

NH = 8
D = 576
DV = 512
TOPK = 2048
KW = 32  # keys per wave per chunk
RP = D + 16  # LDS pitch of a ring row: the rows one K or V^T read touches start in distinct bank groups
WSLOT = KW * RP  # bytes of one wave's slot
DMA_BYTES = 64 * 16  # one wave's buffer-to-LDS DMA: a dwordx4 per lane
NDMA = -(-WSLOT // DMA_BYTES)  # DMAs per lane per chunk (the last one partial)
NLAST = (WSLOT - DMA_BYTES * (NDMA - 1)) // 16  # lanes of the last DMA inside the slot
NHALF = -(-(KW // 2 * RP) // DMA_BYTES)  # DMAs that fill the first half of a slot
VB = 16  # P.V tiles whose V^T reads are gathered before their MFMAs
LOG2E = 1.4426950408889634
P_LOG2_SCALE = 8.0  # P is scaled by 2^P_LOG2_SCALE before its fp8 conversion
NEG_INF = float("-inf")
FLAG_PITCH = 32  # int32 words per (token, wave): each arrival word on its own cache line
MBITS = 8  # low bits of an arrival word: the mask of the splits that arrived; the tag sits above
MMASK = (1 << MBITS) - 1
TAG_H1 = 0x9E3779B97F4A7C15 - (1 << 64)  # odd multipliers of the launch tag (signed i64)
TAG_H2 = 0x632BE59BD9B4E019
HP = DV + 4  # f32 pitch of a head's row in the LDS wave merge: heads in distinct banks
SC1 = 16  # cache-policy bit: device-scope (write-through store, coherent load)
GEP_DYNAMIC = -(2**31)  # llvm.GEPOp's marker for an index taken from the dynamic operands


def _config(n_tokens):
    """(splits of the top-k per token, waves per workgroup): about one workgroup per CU."""
    if n_tokens <= 32:
        return 8, 4
    if n_tokens <= 128:
        return 2, 4
    return 1, 4


def _lds_ptr(addr_i32):
    """!llvm.ptr<3> for an LDS byte address."""
    pt = fx.PointerType.get(fx.Int32.ir_type, address_space=fx.AddressSpace.Shared, alignment=4)
    p = fx.to_llvm_ptr(fx.inttoptr(pt, fx.Int64(fx.Uint32(addr_i32))))
    return p._value if hasattr(p, "_value") else p


def _gep(base, byte_off):
    if isinstance(byte_off, int):
        idx = []
        const = [byte_off]
    else:
        idx = [fx.Int32(byte_off).ir_value()]
        const = [GEP_DYNAMIC]
    return llvm.GEPOp(base.type, base, idx, const, T.i8, None).result


def _bstore(vec, rsrc, byte_off, aux):
    """Buffer store of a vector at a byte offset with the given cache-policy bits."""
    rocdl.raw_ptr_buffer_store(
        vec.ir_value(),
        rsrc,
        fx.Int32(byte_off).ir_value(),
        fx.Int32(0).ir_value(),
        aux=ir.IntegerAttr.get(T.i32, aux),
    )


def _if_yield(cond, then_fn, vals):
    """scf.if on a wave-uniform i1: then_fn returns new values for the ir.Values `vals`; else keeps them."""
    op = scf.IfOp(cond, [v.type for v in vals], has_else=True)
    with ir.InsertionPoint(op.regions[0].blocks[0]):
        scf.YieldOp(list(then_fn()))
    if len(op.regions[1].blocks) == 0:
        op.regions[1].blocks.append(*[])
    with ir.InsertionPoint(op.regions[1].blocks[0]):
        scf.YieldOp(list(vals))
    return list(op.results)


def _exp2(x):
    return fx.Float32(rocdl.exp2(T.f32, fx.Float32(x).ir_value()))


@functools.cache
def _build(n_tokens):
    S, WAVES = _config(n_tokens)
    THREADS = 64 * WAVES
    SLOT = WAVES * WSLOT  # bytes of one ring slot (all waves)
    KWG = TOPK // S  # keys per workgroup
    KPW = KWG // WAVES  # keys per wave
    NC = KPW // KW  # chunks per wave
    NR = KPW // 64  # index registers per lane
    TPH = THREADS // NH  # merge threads per head
    DPT = DV // TPH  # output columns per merge thread

    SORT = S <= 2  # each wave reorders its keys by pool bucket, so every CU sweeps the pool in the same order
    NB = 64 if S == 1 else 16  # pool buckets of the address sort
    LNB = NB.bit_length() - 1
    BALLOT = S <= 2  # key validity from a ballot per index register instead of ds_bpermute per chunk
    RLADDR = S == 2  # DMA offsets from v_readlane instead of ds_bpermute
    BATCH = S == 1  # a chunk's ds_bpermutes all in flight before the first is used
    VPRE = 28 if S == 2 else 16  # V^T reads issued before the softmax in a chunk that releases no ring slot
    XMAJ = S == 8  # split-fastest workgroup order: a token's splits run on distinct XCDs
    KV_AUX = SC1 if S <= 2 else 0  # cache policy of the KV gather DMAs
    PLC = S == 2  # a (token, head)'s split maxima and sums side by side: one merge load
    PEEL0 = S == 2  # chunk 0 out of the loop: O^T and l are still zero, so its rescale is the wave max alone
    SPLITW = S == 8  # the last chunk's scores in two halves, the first on the rows its first DMAs fill

    @fx.struct
    class Shared:
        ring: fx.Array[Int32, 2 * SLOT // 4, 128]
        ml: fx.Array[Float32, 2 * WAVES * NH, 16]
        if SORT:
            srt: fx.Array[Int32, WAVES * KPW, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def producer(
        q_t, kv_t, ix_t, out_t, po_t, pl_t, fl_t, scale2: fx.Float32, pool_bytes: fx.Int32, bshift: fx.Int32
    ):
        tid = fx.thread_idx.x
        bid = fx.Int32(fx.block_idx.x)
        if const_expr(XMAJ):
            token = bid // S
            split = bid % S
        else:
            token = bid % n_tokens
            split = bid // n_tokens
        wave = tid // 64
        lane = tid % 64
        lr = lane % 16
        lg = lane // 16

        sh = fx.SharedAllocator().allocate(Shared).peek()
        ring = sh.ring.ptr
        mlp = sh.ml.ptr
        ring_addr = fx.Int32(fx.ptrtoint(ring))
        ring_llvm = _lds_ptr(ring_addr)

        # this wave's indices in registers, one key per lane, in order
        ixp = fx.get_iter(ix_t)
        wbase = token * TOPK + split * KWG + wave * KPW
        R = [fx.Int32(fx.ptr_load(fx.add_offset(ixp, wbase + 64 * mm + lane))) for mm in range(NR)]

        qp = fx.get_iter(q_t)
        hok = lr < NH
        qbase = (token * NH + lr % NH) * (D // 4) + 4 * lg
        z = fx.Int32(0)
        q8s = []  # B operands of the main QK MFMAs
        for b in range_constexpr(4):
            lo = Vec(fx.ptr_load(fx.add_offset(qp, qbase + 4 * lg + 32 * b), T.i32x4))
            hi = Vec(fx.ptr_load(fx.add_offset(qp, qbase + 4 * lg + 32 * b + 4), T.i32x4))
            ws = [hok.select(fx.Int32(x[i]), z) for x in (lo, hi) for i in range(4)]
            q8s.append(Vec.from_elements(ws, Int32))
        v = Vec(fx.ptr_load(fx.add_offset(qp, qbase + DV // 4), T.i32x4))  # the RoPE tail
        w = [hok.select(fx.Int32(v[i]), z) for i in range(4)]
        qlo = Vec.from_elements(w[:2], Int32).bitcast(Int64)[0]
        qhi = Vec.from_elements(w[2:], Int32).bitcast(Int64)[0]
        one_e8 = fx.Int32(0x7F7F7F7F).ir_value()  # unit E8M0 scale in every byte

        kv_buf = rocdl.make_buffer_ptr(fx.get_iter(kv_t), num_records_bytes=pool_bytes)
        rsrc = rocdl.get_buffer_rsrc(kv_buf)

        def pick(c):
            """The index register holding chunk c (two chunks per register)."""
            if const_expr(isinstance(c, int)):
                return R[c // 2]
            sel = R[0]
            hc = c // 2
            for mm in range_constexpr(1, NR):
                sel = (hc == fx.Int32(mm)).select(R[mm], sel)
            return sel

        def addrs(c):
            """Buffer offsets of this lane's DMAs of chunk c: they fill the slot in byte order."""
            sel = pick(c)
            half = c % 2
            offs = []
            ris = []
            if const_expr(BATCH):
                for i in range_constexpr(NDMA):
                    key = (lane * 16 + DMA_BYTES * i) // RP
                    ris.append(
                        fx.Int32(
                            rocdl.ds_bpermute(
                                T.i32, fx.Int32((key + half * KW) * 4).ir_value(), sel.ir_value()
                            )
                        )
                    )
                rocdl.sched_barrier(0)
            for i in range_constexpr(NDMA):
                b = lane * 16 + DMA_BYTES * i
                key = b // RP
                col = b - key * RP
                if const_expr(BATCH):
                    ri = ris[i]
                else:
                    ri = fx.Int32(
                        rocdl.ds_bpermute(T.i32, fx.Int32((key + half * KW) * 4).ir_value(), sel.ir_value())
                    )
                ri = (ri < fx.Int32(0)).select(fx.Int32(0), ri)
                # a lane on a row's pad reads past the pool: the buffer returns zeros and fetches nothing
                offs.append((col < fx.Int32(D)).select(ri * D + col, fx.Int32(pool_bytes)))
            return offs

        def addrs_rl(c):
            """addrs() with each of the chunk's keys taken by v_readlane (uniform), not by ds_bpermute."""
            sel = pick(c)
            half = c % 2
            hb = fx.Int32(rocdl.readfirstlane(T.i32, (half * KW).ir_value()))
            ks = []
            for k in range_constexpr(KW):
                v = fx.Int32(rocdl.readlane(T.i32, sel.ir_value(), (hb + k).ir_value()))
                ks.append((v < fx.Int32(0)).select(fx.Int32(0), v) * D)

            offs = []
            for i in range_constexpr(NDMA):
                b = lane * 16 + DMA_BYTES * i
                key = b // RP
                col = b - key * RP
                klo = (DMA_BYTES * i) // RP
                khi = min((DMA_BYTES * (i + 1) - 16) // RP, KW - 1)
                ri = ks[klo]
                for k in range_constexpr(klo + 1, khi + 1):
                    ri = (key >= fx.Int32(k)).select(ks[k], ri)
                offs.append((col < fx.Int32(D)).select(ri + col, fx.Int32(pool_bytes)))
            return offs

        def dma(offs, slot):
            base = ring_addr + slot * SLOT + wave * WSLOT
            base_s = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(base).ir_value()))
            lptr = _lds_ptr(base_s)

            def one(i):
                rocdl.raw_ptr_buffer_load_lds(
                    rsrc,
                    _gep(lptr, DMA_BYTES * i),
                    fx.Int32(16),
                    fx.Int32(offs[i]),
                    fx.Int32(0),
                    fx.Int32(0),
                    aux=KV_AUX,
                )

            for i in range_constexpr(NDMA - 1):
                one(i)
            if lane < fx.Int32(NLAST):
                one(NDMA - 1)

        acc0 = [Vec.filled(4, 0.0, Float32) for _ in range(DV // 16)]
        m0 = fx.Float32(NEG_INF)
        l0 = fx.Float32(0.0)
        zero4 = Vec.filled(4, 0.0, Float32)

        # the slot row each QK M-tile row reads, so that a lane group holds its keys in order; with SPLITW
        # each tile reads one half of the slot, the second rotated so that V^T rows stay in distinct banks
        if const_expr(SPLITW):
            rrow = [lr, 16 + (lr + 8) % 16]
        else:
            rrow = [8 * (lr // 4) + 4 * t + lr % 4 for t in range(2)]

        def keyof(t, e):
            """The slot row (key of the chunk) of score element e of tile t in this lane's group."""
            if const_expr(SPLITW):
                return 4 * lg + e if t == 0 else 16 + (4 * lg + e + 8) % 16
            return 8 * lg + 4 * t + e

        def compute(c, slot, acc, m, l, rel=None, first=False, splitw=False):
            """One chunk; rel, if given, issues the DMA that reuses the chunk's ring slot once it is read."""
            acc = list(acc)
            vpre_n = VPRE if rel is None else DV // 16
            sb = slot * SLOT + wave * WSLOT  # byte offset of this wave's slot in the ring
            if const_expr(BALLOT):
                kb = (c % 2) * KW + 8 * lg  # this lane group's first key of the register
                hc = c // 2
                wv = INV[0]
                for mm in range_constexpr(1, NR):
                    wv = arith.select((hc == fx.Int32(mm)).ir_value(), INV[mm], wv)
                ivb = fx.Int32(
                    arith.trunci(T.i32, arith.shrui(wv, arith.extui(T.i64, fx.Int32(kb).ir_value())))
                )
            else:
                sel = pick(c)
                ivs = [
                    fx.Int32(
                        rocdl.ds_bpermute(
                            T.i32,
                            fx.Int32(((c % 2) * KW + keyof(j // 4, j % 4)) * 4).ir_value(),
                            sel.ir_value(),
                        )
                    )
                    for j in range(8)
                ]
            sv = []
            sas = [[zero4, zero4], [zero4, zero4]]

            def qk_main(t, b):
                rb = (sb + rrow[t] * RP + 32 * lg) // 4 + 32 * b
                lo = Vec(fx.ptr_load(fx.add_offset(ring, rb), T.i32x4))
                hi = Vec(fx.ptr_load(fx.add_offset(ring, rb + 4), T.i32x4))
                a8 = Vec.from_elements([fx.Int32(x[i]) for x in (lo, hi) for i in range(4)], Int32)
                sas[t][0] = Vec(
                    rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                        T.f32x4, [a8, q8s[b], sas[t][0], 0, 0, 0, one_e8, 0, one_e8]
                    )
                )

            def qk_rope(t):
                rb = (sb + rrow[t] * RP + 16 * lg) // 4 + DV // 4
                a2 = Vec(fx.ptr_load(fx.add_offset(ring, rb), T.i32x4)).bitcast(Int64)
                sas[t][1] = Vec(rocdl.mfma_f32_16x16x32_fp8_fp8(T.f32x4, [a2[0], qlo, sas[t][1]]))
                sas[t][1] = Vec(rocdl.mfma_f32_16x16x32_fp8_fp8(T.f32x4, [a2[1], qhi, sas[t][1]]))

            if const_expr(splitw):
                for t in range_constexpr(2):
                    if const_expr(t == 1):  # the second half lands while tile 0's MFMAs run
                        rocdl.sched_barrier(0)
                        rocdl.s_waitcnt(vmcnt=0)
                        rocdl.sched_barrier(0)
                    for b in range_constexpr(4):
                        qk_main(t, b)
            else:
                for b in range_constexpr(4):
                    for t in range_constexpr(2):
                        qk_main(t, b)
            for t in range_constexpr(2):
                qk_rope(t)
            for t in range_constexpr(2):
                sa = sas[t][0] + sas[t][1]
                for e in range_constexpr(4):
                    j = 4 * t + e
                    s = fx.Float32(sa[e]) * scale2
                    if const_expr(BALLOT):
                        dead = (ivb & fx.Int32(1 << j)) != fx.Int32(0)
                    else:
                        dead = ivs[j] < fx.Int32(0)
                    sv.append(dead.select(fx.Float32(NEG_INF), s))
            if const_expr(SPLITW):
                vkey = (lr // 2 < 4).select(4 * lg + lr // 2, 16 + (4 * lg + lr // 2 + 4) % 16)
            else:
                vkey = 8 * lg + lr // 2
            vptr = _gep(ring_llvm, sb + vkey * RP + 8 * (lr % 2))

            def vread(n):
                vr = rocdl.ds_read_tr8_b64(T.vec(2, T.i32), _gep(vptr, 16 * n)).result
                return Vec(vr).bitcast(Int64)[0]

            vpre = [vread(n) for n in range(vpre_n)]  # land under the softmax
            mb = sv[0]
            for j in range_constexpr(1, 8):
                mb = mb.maximumf(sv[j])
            # lazy rescale: the running max moves, and O^T and l are rescaled, only in a chunk that beats
            # it (a wave-uniform branch); otherwise the rescale would multiply by exactly one
            if const_expr(not first):
                big = mb > m
                need = arith.cmpi(
                    arith.CmpIPredicate.ne, rocdl.ballot(T.i64, big.ir_value()), arith.constant(T.i64, 0)
                )

            def rescale():
                mb2 = mb.maximumf(mb.shuffle_xor(16, 64))
                mb2 = mb2.maximumf(mb2.shuffle_xor(32, 64))
                mnew = m.maximumf(mb2)
                ms_ = (mnew == fx.Float32(NEG_INF)).select(fx.Float32(0.0), mnew)
                al = _exp2(m - ms_)
                a4 = Vec.from_elements([al, al, al, al], Float32)
                return [(acc[n] * a4).ir_value() for n in range(DV // 16)] + [
                    mnew.ir_value(),
                    (l * al).ir_value(),
                ]

            if const_expr(first):
                mb2 = mb.maximumf(mb.shuffle_xor(16, 64))
                m = mb2.maximumf(mb2.shuffle_xor(32, 64))
            else:
                res = _if_yield(need, rescale, [a.ir_value() for a in acc] + [m.ir_value(), l.ir_value()])
                acc = [Vec(r) for r in res[: DV // 16]]
                m = fx.Float32(res[DV // 16])
                l = fx.Float32(res[DV // 16 + 1])
            msafe = (m == fx.Float32(NEG_INF)).select(fx.Float32(0.0), m)
            # P scaled by 2^8 before its e4m3 conversion (max 256 < 448), so weights far below the max keep
            # their bits; l sums the same scaled values, and every merge divides by l, so the factor cancels
            pv = [_exp2(sv[j] - (msafe - fx.Float32(P_LOG2_SCALE))) for j in range(8)]
            poison = llvm.mlir_poison(T.i32)
            w0 = rocdl.cvt_pk_fp8_f32(T.i32, pv[0].ir_value(), pv[1].ir_value(), poison, False)
            w0 = rocdl.cvt_pk_fp8_f32(T.i32, pv[2].ir_value(), pv[3].ir_value(), w0, True)
            w1 = rocdl.cvt_pk_fp8_f32(T.i32, pv[4].ir_value(), pv[5].ir_value(), poison, False)
            w1 = rocdl.cvt_pk_fp8_f32(T.i32, pv[6].ir_value(), pv[7].ir_value(), w1, True)
            pb = Vec.from_elements([fx.Int32(w0), fx.Int32(w1)], Int32).bitcast(Int64)[0]
            ps = pv[0]
            for j in range_constexpr(1, 8):
                ps = ps + pv[j]
            l = l + ps  # this lane's keys only; reduced across the lane groups after the last chunk
            for n0 in range_constexpr(0, DV // 16, VB):
                vas = []
                for n in range_constexpr(n0, n0 + VB):
                    vas.append(vpre[n] if n < vpre_n else vread(n))
                if const_expr(rel is not None and n0 + VB == DV // 16):
                    # every read of the slot has landed: its next DMA goes out before the last P.V MFMAs
                    rocdl.sched_barrier(0)
                    rocdl.s_waitcnt(lgkmcnt=0)
                    rel()
                    rocdl.sched_barrier(0)
                for n in range_constexpr(n0, n0 + VB):
                    acc[n] = Vec(rocdl.mfma_f32_16x16x32_fp8_fp8(T.f32x4, [vas[n - n0], pb, acc[n]]))
            return acc, m, l

        def sort_keys():
            """Stable counting sort of this wave's keys by pool bucket, chunk 0's keys (in flight) first:
            peers from a ballot per bucket bit, counts through an LDS histogram in ring slot 1 (free until
            chunk 1's DMA), their bucket-major prefix from a ballot per bit of the per-lane totals."""
            srtp = sh.srt.ptr
            sbase = wave * KPW
            hb = (SLOT + wave * WSLOT) // 4  # this wave's slot-1 region, as an int32 index into the ring
            E = NB * NR
            EPL = E // 64
            zero = fx.Int32(0).ir_value()
            VW = min(4, EPL)
            z4 = Vec.from_elements([fx.Int32(0)] * VW, Int32)
            for e in range_constexpr(0, EPL, VW):
                fx.ptr_store(z4, fx.add_offset(ring, hb + lane * EPL + e))
            bks = []
            ranks = []
            for mm in range_constexpr(NR):
                rp = (R[mm] < fx.Int32(0)).select(fx.Int32(0), R[mm])
                bk = rp >> bshift  # bucket: buckets are a power-of-two number of slots wide
                # peers: the lanes whose every bucket bit equals this lane's, over the two halves of the wave
                plo = None
                phi = None
                for j in range_constexpr(LNB):
                    tb = (bk << (31 - j)) >> 31  # bit j sign-extended over the word
                    bal = rocdl.ballot(T.i64, (tb != fx.Int32(0)).ir_value())
                    blo = fx.Int32(arith.trunci(T.i32, bal))
                    bhi = fx.Int32(arith.trunci(T.i32, arith.shrui(bal, arith.constant(T.i64, 32))))
                    elo = ~(blo ^ tb)
                    ehi = ~(bhi ^ tb)
                    plo = elo if plo is None else (plo & elo)
                    phi = ehi if phi is None else (phi & ehi)
                if const_expr(mm == 0):
                    plo = fx.Int32(0)  # chunk 0's keys are no one's peers
                lo = plo.ir_value()
                hi = phi.ir_value()
                rank = fx.Int32(rocdl.mbcnt_hi(T.i32, hi, rocdl.mbcnt_lo(T.i32, lo, zero)))
                cnt = fx.Int32(llvm.intr_ctpop(lo)) + fx.Int32(llvm.intr_ctpop(hi))
                hidx = bk * NR + mm
                if const_expr(mm == 0):
                    hidx = (lane < fx.Int32(KW)).select(fx.Int32(E), hidx)  # chunk 0's keys: a dummy entry
                fx.ptr_store(Vec.from_elements([cnt], Int32), fx.add_offset(ring, hb + hidx))
                bks.append(bk)
                ranks.append(rank)
            hv = []
            for e in range_constexpr(0, EPL, VW):
                if const_expr(VW == 1):
                    hv.append(fx.Int32(fx.ptr_load(fx.add_offset(ring, hb + lane * EPL + e))))
                else:
                    v4 = Vec(fx.ptr_load(fx.add_offset(ring, hb + lane * EPL + e), T.vec(VW, T.i32)))
                    hv += [fx.Int32(v4[i]) for i in range(VW)]
            ex = []
            tot = fx.Int32(0)
            for e in range_constexpr(EPL):
                ex.append(tot)
                tot = tot + hv[e]
            base = fx.Int32(KW)
            for j in range_constexpr(KPW.bit_length()):
                bal = rocdl.ballot(T.i64, (((tot >> j) & fx.Int32(1)) != fx.Int32(0)).ir_value())
                lo = arith.trunci(T.i32, bal)
                hi = arith.trunci(T.i32, arith.shrui(bal, arith.constant(T.i64, 32)))
                base = base + (fx.Int32(rocdl.mbcnt_hi(T.i32, hi, rocdl.mbcnt_lo(T.i32, lo, zero))) << j)
            for e in range_constexpr(0, EPL, VW):
                fx.ptr_store(
                    Vec.from_elements([base + ex[e + i] for i in range(VW)], Int32),
                    fx.add_offset(ring, hb + lane * EPL + e),
                )
            pos = []
            for mm in range_constexpr(NR):
                off = fx.Int32(fx.ptr_load(fx.add_offset(ring, hb + bks[mm] * NR + mm)))
                p = off + ranks[mm]
                if const_expr(mm == 0):
                    p = (lane < fx.Int32(KW)).select(lane, p)
                pos.append(p)
            for mm in range_constexpr(NR):
                fx.ptr_store(Vec.from_elements([R[mm]], Int32), fx.add_offset(srtp, sbase + pos[mm]))
            for mm in range_constexpr(NR):
                R[mm] = fx.Int32(fx.ptr_load(fx.add_offset(srtp, sbase + 64 * mm + lane)))

        # ring: chunks 0 and 1 in flight, then compute chunk c while c+1 lands and c+2 is issued
        dma(addrs(0), fx.Int32(0))
        if const_expr(SORT):
            sort_keys()
        INV = [rocdl.ballot(T.i64, (R[mm] < fx.Int32(0)).ir_value()) for mm in range(NR)] if BALLOT else []
        acc, m, l = acc0, m0, l0
        dma(addrs(1), fx.Int32(1))
        if const_expr(NC > 2):
            c0 = 0
            if const_expr(PEEL0):
                nxt0 = addrs_rl(fx.Int32(2)) if RLADDR else addrs(fx.Int32(2))
                rocdl.s_waitcnt(vmcnt=NDMA)
                rel0 = functools.partial(dma, nxt0, fx.Int32(0))
                acc, m, l = compute(fx.Int32(0), fx.Int32(0), acc, m, l, rel0, first=True)
                c0 = 1
            for c in range(c0, NC - 2):
                cc = fx.Int32(c)
                slot = cc % 2
                nxt = addrs_rl(cc + 2) if RLADDR else addrs(cc + 2)
                rocdl.s_waitcnt(vmcnt=NDMA)
                acc, m, l = compute(cc, slot, acc, m, l, functools.partial(dma, nxt, slot))
            rocdl.s_waitcnt(vmcnt=NDMA)
            acc, m, l = compute(fx.Int32(NC - 2), fx.Int32(NC % 2), acc, m, l)
        else:
            rocdl.s_waitcnt(vmcnt=NDMA)
            acc, m, l = compute(fx.Int32(0), fx.Int32(0), acc, m, l)
            # pin chunk 0's O^T so that its P.V MFMAs run under chunk 1's landing, not past the final wait
            acc = [
                Vec(llvm.inline_asm(T.f32x4, [a.ir_value()], "", "=v,0", has_side_effects=True)) for a in acc
            ]
        rocdl.sched_barrier(0)
        if const_expr(SPLITW):
            rocdl.s_waitcnt(vmcnt=NDMA - NHALF)
            rocdl.sched_barrier(0)
        else:
            rocdl.s_waitcnt(vmcnt=0)
        acc, m, l = compute(fx.Int32(NC - 1), fx.Int32((NC - 1) % 2), acc, m, l, splitw=SPLITW)
        l = l + l.shuffle_xor(16, 64)  # each lane summed its own keys: reduce over the lane groups
        l = l + l.shuffle_xor(32, 64)

        # merge the waves in LDS: tiles 2p and 2p+1 packed into one store by a row_shr DPP move that only the
        # upper half of each row takes (a padding head's lane carries the next tile of real head lr-NH), so
        # every lane stores real words with no exec branch
        obase = wave * (WSLOT // 4) + (lr % NH) * HP + 4 * lg + 16 * (lr // NH)
        for p in range_constexpr(DV // 32):
            ws = []
            for r in range_constexpr(4):
                a0 = fx.Int32(arith.bitcast(T.i32, fx.Float32(acc[2 * p][r]).ir_value()))
                a1 = fx.Int32(arith.bitcast(T.i32, fx.Float32(acc[2 * p + 1][r]).ir_value()))
                ws.append(
                    fx.Int32(
                        rocdl.update_dpp(T.i32, a0.ir_value(), a1.ir_value(), 0x110 + NH, 0xF, 0xC, False)
                    )
                )
            fx.ptr_store(Vec.from_elements(ws, Int32), fx.add_offset(ring, obase + 32 * p))
        if lr < NH:
            if lg == fx.Int32(0):
                fx.ptr_store(Vec.from_elements([m], Float32), fx.add_offset(mlp, lr * WAVES + wave))
                fx.ptr_store(
                    Vec.from_elements([l], Float32), fx.add_offset(mlp, WAVES * NH + lr * WAVES + wave)
                )
        fx.barrier()

        h = tid // TPH
        cl = tid % TPH
        # lane-contiguous columns: each column group of a thread sits next to its neighbour lane's
        cols = [8 * cl + 8 * TPH * q8 + 4 * hh for q8 in range(DPT // 8) for hh in range(2)]
        # every read of the merge goes out at once, the waves' maxima and sums first, ahead of the weight math
        mv = Vec(fx.ptr_load(fx.add_offset(mlp, h * WAVES), T.vec(WAVES, T.f32)))
        lv = Vec(fx.ptr_load(fx.add_offset(mlp, WAVES * NH + h * WAVES), T.vec(WAVES, T.f32)))
        rocdl.sched_barrier(0)
        pvs = [
            [
                Vec(fx.ptr_load(fx.add_offset(ring, w * (WSLOT // 4) + h * HP + cols[q4]), T.f32x4))
                for w in range(WAVES)
            ]
            for q4 in range(DPT // 4)
        ]
        rocdl.sched_barrier(0)
        mw = [fx.Float32(mv[w]) for w in range(WAVES)]
        lw = [fx.Float32(lv[w]) for w in range(WAVES)]
        mt = mw[0]
        for w in range_constexpr(1, WAVES):
            mt = mt.maximumf(mw[w])
        mts = (mt == fx.Float32(NEG_INF)).select(fx.Float32(0.0), mt)
        wt = [_exp2(mw[w] - mts) for w in range(WAVES)]
        lt = wt[0] * lw[0]
        for w in range_constexpr(1, WAVES):
            lt = lt + wt[w] * lw[w]
        live = lt > fx.Float32(0.0)
        inv = live.select(fx.Float32(1.0) / lt, fx.Float32(0.0))
        o = []
        for q4 in range_constexpr(DPT // 4):
            accv = zero4
            for w in range_constexpr(WAVES):
                accv = Vec(fx.fma(pvs[q4][w], Vec.from_elements([wt[w]] * 4, Float32), accv))
            o.append(accv * Vec.from_elements([inv] * 4, Float32))
        own = [  # this thread's bf16 output words (its partial, when the top-k is split)
            Vec.from_elements([fx.Float32(o[2 * q8 + e // 4][e % 4]) for e in range(8)], Float32)
            .to(BFloat16)
            .bitcast(Int32)
            for q8 in range(DPT // 8)
        ]
        obm = (token * NH + h) * DV
        if const_expr(S == 1):
            # write-through stores, here and in the split merge: no dirty lines for the kernel's end to flush
            out_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(out_t)))
            for q8 in range_constexpr(DPT // 8):
                _bstore(own[q8], out_rs, (obm + cols[2 * q8]) * 2, SC1)
        else:
            po_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(po_t)))
            pl_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(pl_t)))
            fl_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(fl_t)))
            zi = fx.Int32(0).ir_value()
            row = (token * S + split) * NH + h
            lse = live.select(mt, fx.Float32(NEG_INF))
            lse2 = live.select(lt, fx.Float32(0.0))
            full = fx.Int32((1 << S) - 1)
            # the launch's tag: dispatch id * H1 + queue address * H2; the word keeps its low 64 - MBITS bits,
            # which depend on every one of those bits of both inputs, and the odd H1 makes one queue repeat a
            # tag only after 2^56 dispatches
            did = llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
            qptr = llvm.call_intrinsic(llvm.PointerType.get(4), "llvm.amdgcn.queue.ptr", [], [], [])
            qpi = llvm.ptrtoint(T.i64, qptr)
            tag64 = arith.addi(
                arith.muli(did, arith.constant(T.i64, TAG_H1)), arith.muli(qpi, arith.constant(T.i64, TAG_H2))
            )
            tag_lo = fx.Int32(rocdl.readfirstlane(T.i32, arith.trunci(T.i32, tag64))) << MBITS
            tag_hi = arith.trunci(T.i32, arith.shrui(tag64, arith.constant(T.i64, 32 - MBITS)))
            tag_hi = fx.Int32(rocdl.readfirstlane(T.i32, tag_hi))
            mybit = fx.Int32(1) << split
            pub = Vec.from_elements([tag_lo | mybit, tag_hi], Int32).bitcast(Int64)[0]
            # a look at this wave's arrival word goes out ahead of the partial stores, not after their ack
            fline = (token * WAVES + wave) * FLAG_PITCH
            fl_bytes = n_tokens * WAVES * FLAG_PITCH * 4
            fl_at = rocdl.get_buffer_rsrc(
                rocdl.make_buffer_ptr(fx.get_iter(fl_t), num_records_bytes=fl_bytes)
            )
            # lane 0 alone performs the atomics: every other lane's offset is out of range, so it is dropped
            aoff = (lane == fx.Int32(0)).select(fx.Int32(fline * 4), fx.Int32(fl_bytes))
            fv0 = Vec(rocdl.raw_ptr_buffer_load(T.i32x2, fl_rs, fx.Int32(fline * 4).ir_value(), zi, aux=SC1))
            rocdl.sched_barrier(0)
            for q8 in range_constexpr(DPT // 8):
                _bstore(own[q8], po_rs, (row * DV + cols[2 * q8]) * 2, SC1)
            # one lane per head stores its running max and sum, every other lane out of range: unconditional,
            # so the wait before publishing counts no branch
            pl_n = n_tokens * S * NH * 8
            pl_st = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(pl_t), num_records_bytes=pl_n))
            pl_off = (((token * NH + h) * S + split) if PLC else row) * 8
            _bstore(
                Vec.from_elements([lse, lse2], Float32),
                pl_st,
                (tid % TPH == fx.Int32(0)).select(pl_off, fx.Int32(pl_n)),
                SC1,
            )
            rocdl.sched_barrier(0)
            w_lo = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(fv0[0]).ir_value()))
            w_hi = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(fv0[1]).ir_value()))
            tagok = ((w_lo & fx.Int32(~MMASK)) == tag_lo) & (w_hi == tag_hi)
            have = tagok.select(w_lo & fx.Int32(MMASK), fx.Int32(0))
            fast = (have | mybit) == full

            def merge():
                ms = []
                ls = []
                if const_expr(PLC):
                    v = Vec(
                        rocdl.raw_ptr_buffer_load(
                            T.f32x4, pl_rs, fx.Int32((token * NH + h) * S * 8).ir_value(), zi, aux=SC1
                        )
                    )
                    ms += [fx.Float32(v[0]), fx.Float32(v[2])]
                    ls += [fx.Float32(v[1]), fx.Float32(v[3])]
                else:
                    for s_ in range_constexpr(S):
                        r_ = (token * S + s_) * NH + h
                        v = Vec(
                            rocdl.raw_ptr_buffer_load(
                                T.f32x2, pl_rs, fx.Int32(r_ * 8).ir_value(), zi, aux=SC1
                            )
                        )
                        ms.append(fx.Float32(v[0]))
                        ls.append(fx.Float32(v[1]))
                parts = []
                for s_ in range_constexpr(S):
                    r_ = (token * S + s_) * NH + h
                    parts.append(
                        [
                            Vec(
                                rocdl.raw_ptr_buffer_load(
                                    T.i32x4,
                                    po_rs,
                                    fx.Int32((r_ * DV + cols[2 * q8]) * 2).ir_value(),
                                    zi,
                                    aux=SC1,
                                )
                            )
                            for q8 in range(DPT // 8)
                        ]
                    )
                rocdl.sched_barrier(0)  # every load of the merge in one batch, before the first wait
                # the merger's own max and sum may not have landed (the fast path does not wait): take them
                # from registers; its own partial words this very thread stored, so their loads return them
                for s_ in range_constexpr(S):
                    mine = split == fx.Int32(s_)
                    ms[s_] = mine.select(lse, ms[s_])
                    ls[s_] = mine.select(lse2, ls[s_])
                mt2 = ms[0]
                for s_ in range_constexpr(1, S):
                    mt2 = mt2.maximumf(ms[s_])
                mts2 = (mt2 == fx.Float32(NEG_INF)).select(fx.Float32(0.0), mt2)
                wt2 = [_exp2(ms[s_] - mts2) * ls[s_] for s_ in range(S)]
                lt2 = wt2[0]
                for s_ in range_constexpr(1, S):
                    lt2 = lt2 + wt2[s_]
                live2 = lt2 > fx.Float32(0.0)
                inv2 = live2.select(fx.Float32(1.0) / lt2, fx.Float32(0.0))
                zero8 = Vec.filled(8, 0.0, Float32)
                oo = [zero8 for _ in range(DPT // 8)]
                for s_ in range_constexpr(S):
                    ws = Vec.from_elements([wt2[s_] * inv2] * 8, Float32)
                    for q8 in range_constexpr(DPT // 8):
                        pf = parts[s_][q8].bitcast(BFloat16).to(Float32)
                        oo[q8] = Vec(fx.fma(pf, ws, oo[q8]))
                out_rs = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(fx.get_iter(out_t)))
                for q8 in range_constexpr(DPT // 8):
                    _bstore(oo[q8].to(BFloat16).bitcast(Int32), out_rs, (obm + cols[2 * q8]) * 2, SC1)
                # kbcheck variant: the merging split stores the arrival word back to zero (E51's change)
                _bstore(Vec.from_elements([fx.Int32(0), fx.Int32(0)], Int32), fl_at, aoff, SC1)

            def arrive_or():
                """Set this split's bit (the word carries the tag); the split completing the mask merges."""
                old = llvm.call_intrinsic(
                    T.i64,
                    "llvm.amdgcn.raw.ptr.buffer.atomic.or.i64",
                    [pub.ir_value(), fl_at, aoff.ir_value(), zi, zi],
                    [],
                    [],
                )
                o_lo = fx.Int32(rocdl.readfirstlane(T.i32, arith.trunci(T.i32, old)))
                if ((o_lo & fx.Int32(MMASK)) | mybit) == full:
                    merge()

            if fast:
                # every partner already published: this wave merges without publishing (so no other can)
                merge()
            else:
                rocdl.s_waitcnt(vmcnt=0)  # the partials have landed before this split's bit says so
                # kbcheck variant: a zero word (stored back by the last launch's merger) is ORed into, no claim
                if tagok | ((w_lo == fx.Int32(0)) & (w_hi == fx.Int32(0))):
                    arrive_or()
                else:
                    # a word an earlier launch left: claim it for this launch; a failed claim returns the word
                    # a partner claimed, and with two splits its bit lets this wave merge without publishing
                    wold = Vec.from_elements([w_lo, w_hi], Int32).bitcast(Int64)[0]
                    r = rocdl.raw_ptr_buffer_atomic_cmpswap(
                        T.i64, pub.ir_value(), wold.ir_value(), fl_at, aoff.ir_value(), zi
                    )
                    r_lo = fx.Int32(rocdl.readfirstlane(T.i32, arith.trunci(T.i32, r)))
                    r_hi = fx.Int32(
                        rocdl.readfirstlane(
                            T.i32, arith.trunci(T.i32, arith.shrui(r, arith.constant(T.i64, 32)))
                        )
                    )
                    claimed = (r_lo != w_lo) | (r_hi != w_hi)
                    if const_expr(S == 2):
                        r_tagok = ((r_lo & fx.Int32(~MMASK)) == tag_lo) & (r_hi == tag_hi)
                        if r_tagok & (((r_lo & fx.Int32(MMASK)) | mybit) == full):
                            merge()
                        elif claimed:
                            arrive_or()
                    elif claimed:
                        arrive_or()

    @flyc.jit
    def launch(
        q_t,
        kv_t,
        ix_t,
        out_t,
        po_t,
        pl_t,
        fl_t,
        scale2: fx.Float32,
        pool_bytes: fx.Int32,
        bshift: fx.Int32,
        stream: fx.Stream,
    ):
        producer(q_t, kv_t, ix_t, out_t, po_t, pl_t, fl_t, scale2, pool_bytes, bshift).launch(
            grid=(n_tokens * S, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch, S, WAVES, NB


def run(*, q, kv_cache, topk_indices, sm_scale, output):
    n_tokens = q.shape[0]
    n_slots = kv_cache.shape[0]
    # compiled per token count only: the scale, the pool's size and the address sort's bucket shift are arguments
    launch, S, WAVES, NB = _build(n_tokens)
    bshift = max(0, (-(-n_slots // NB) - 1).bit_length())  # log2 of the bucket width, rounded up
    if S > 1:
        po = torch.empty((n_tokens * S * NH * DV,), dtype=torch.bfloat16, device=q.device)
        pl = torch.empty((n_tokens * S * NH * 2,), dtype=torch.float32, device=q.device)
    else:
        po = output.view(-1)
        pl = output.view(-1)
    # one arrival word per (token, wave), never zeroed: a word counts only when it carries this launch's tag
    if S > 1:
        fl = torch.empty((n_tokens * WAVES * FLAG_PITCH,), dtype=torch.int32, device=q.device)
    else:
        fl = topk_indices.view(-1)
    launch(
        q.view(torch.int32).view(-1),
        kv_cache.view(torch.int32).view(-1),
        topk_indices.view(-1),
        output.view(-1),
        po,
        pl,
        fl,
        float(sm_scale) * LOG2E,
        n_slots * D,
        bshift,
        fx.Stream(torch.cuda.current_stream(q.device)),
    )
