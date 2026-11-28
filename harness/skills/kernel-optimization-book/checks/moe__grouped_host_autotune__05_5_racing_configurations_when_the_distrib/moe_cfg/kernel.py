"""MXFP4 fused MoE for 256 experts, top-1, model_dim 4096, inter_dim 512 in FlyDSL.

Decode (<= 384 rows) runs persistent stage 1 + persistent stage 2, after a quant pass above 16
rows (_plan_dec); no kernel waits on another workgroup. Larger batches use three kernels:
Prep: workgroup 0 sorts the routed rows by expert in LDS (histogram, scan, scatter) and writes
the tile list (expert, first sorted row, row count); the other workgroups quantize the bf16
activations to MXFP4 (e8m0 per 32) in row order.
Stage 1: per (tile, gate/up n-block), the gate/up GEMM of the gathered rows against the
16x16-preshuffled w1 with scaled MFMAs, software-pipelined through registers and LDS;
silu(gate) * up is rounded to bf16 and quantized to MXFP4 in sorted-row order.
Stage 2: per (tile, column group), the down GEMM against w2 with the tile's activations held
in LDS, scaled by the routing weight and stored as bf16 into the row's output (top-1: one
writer per row, no atomics).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm
from flydsl._mlir.dialects import rocdl as rocdl_ods
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from . import buffer_ops

_D = 4096
_I = 512
_E = 256
_LDS_BYTES = 4096
_ALIGN = 256


def _raw(v):
    if not isinstance(v, ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


def _rsrc(addr):
    return buffer_ops.create_buffer_resource_from_addr(_raw(fx.Int64(addr)))


def _ld4(rsrc, off):
    return fx.Vector(rocdl.raw_ptr_buffer_load(T.i32x4, rsrc, fx.Int32(off), fx.Int32(0)))


def _ld1(rsrc, off):
    return fx.Int32(rocdl.raw_ptr_buffer_load(T.i32, rsrc, fx.Int32(off), fx.Int32(0)))


def _st(rsrc, off, value):
    rocdl_ods.raw_ptr_buffer_store(_raw(value), rsrc, _raw(fx.Int32(off)), _raw(fx.Int32(0)))


def _st16(rsrc, off, value):
    _st(rsrc, off, arith.trunci(T.i16, _raw(fx.Int32(value))))


def _uniform(x):
    return fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(x))))


def _lds(base, off):
    ptr_ty = fx.PointerType.get(T.i8, fx.AddressSpace.Shared)
    return fx.to_llvm_ptr(fx.inttoptr(ptr_ty, fx.Int64(base + off)))


def _lds_ld(base, off):
    return fx.Int32(llvm.LoadOp(T.i32, _lds(base, off)).res)


def _lds_st(base, off, value):
    llvm.StoreOp(_raw(fx.Int32(value)), _lds(base, off))


def _lds_add(base, off, value):
    return fx.Int32(llvm.AtomicRMWOp(
        llvm.AtomicBinOp.add, _lds(base, off), _raw(fx.Int32(value)),
        llvm.AtomicOrdering.monotonic, syncscope="workgroup").res)


def _umax(a, b):
    return (fx.Uint32(a) > fx.Uint32(b)).select(a, b)


def _e8m0(amax_bits):
    """Biased e8m0 exponent of the reference's MXFP4 scale for an |amax| bit pattern."""
    am = amax_bits.bitcast(fx.Float32)
    am = (am > fx.Float32(1e-10)).select(am, fx.Float32(1e-10))
    bits = am.bitcast(fx.Int32)
    return ((bits >> 23) & 255) - 2 + ((bits & 0x7FFFFF) > 0x400000).select(fx.Int32(1), fx.Int32(0))


def _pack_fp4(vals, scale):
    """Eight floats to one dword of fp4 (element j in nibble j)."""
    q = fx.Int32(0)
    for j in range_constexpr(len(vals) // 2):
        q = fx.Int32(rocdl.cvt_scalef32_pk_fp4_f32(
            T.i32, _raw(q), _raw(vals[2 * j]), _raw(vals[2 * j + 1]), _raw(scale), j))
    return q


def _bf16_bits(x):
    return fx.Int32(fx.BFloat16(x).bitcast(fx.Uint16))


def _xor_lane(x, lane, mask):
    return fx.Int32(rocdl.ds_bpermute(T.i32, _raw((lane ^ mask) * 4), _raw(x)))


def _quant8(v):
    """Eight bf16 (one i32x4 of packed pairs, 4 lanes per 32-value group) to (fp4 dword, e8m0)."""
    v2i16 = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    m = None
    for k in range_constexpr(4):
        a = llvm.BitcastOp(v2i16, _raw(v[k] & 0x7FFF7FFF)).result
        m = a if m is None else arith.maxui(m, a)
    m = fx.Int32(llvm.BitcastOp(T.i32, m).result)
    peak = _umax(m << 16, m & fx.Int32(-65536))
    # quad_perm [1,0,3,2] and [2,3,0,1]
    for ctrl in (0xB1, 0x4E):
        peak = _umax(peak, fx.Int32(rocdl.update_dpp(T.i32, _raw(peak), _raw(peak), ctrl, 0xF, 0xF, True)))
    ex = _e8m0(peak)
    scale = (ex << 23).bitcast(fx.Float32)
    v2bf16 = ir.VectorType.get([2], ir.BF16Type.get())
    q = fx.Int32(0)
    for k in range_constexpr(4):
        q = fx.Int32(rocdl.cvt_scalef32_pk_fp4_bf16(T.i32, _raw(q), llvm.BitcastOp(v2bf16, _raw(v[k])).result,
                                                    _raw(scale), k))
    return q, ex


_XCD = 8
_XC = 16  # check override: 1 is the identity order (no XCD remap); set before the first call


def _xcd_block(bid):
    """Workgroups go round-robin over the XCDs; give each XCD runs of _XC consecutive virtual ids so
    tiles sharing an expert's weights share one L2. The grid must be a multiple of _XCD * _XC."""
    return bid // (_XCD * _XC) * (_XCD * _XC) + bid % _XCD * _XC + bid // _XCD % _XC


def _max_tiles(rows, bm):
    return (rows + bm - 1) // bm + min(_E, rows)


def _load_ids(ids, chunk, tid, rows, nthreads):
    """16 (row, expert) pairs per thread from a 16 * nthreads row chunk; rows past the end read row 0."""
    vecs = []
    for j in range_constexpr(4):
        first = chunk + (j * nthreads + tid) * 4
        vecs.append((first, _ld4(ids, (first < rows).select(first, fx.Int32(0)) * 4)))
    return [(first + k, v[k] & 255) for first, v in vecs for k in range_constexpr(4)]


@functools.cache
def _prep_kernel(R, BM, PT):
    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, _LDS_BYTES, 16]

    @flyc.kernel(known_block_size=[PT, 1, 1])
    def prep(X: fx.Int64, IDS: fx.Int64, XQ: fx.Int64, XS: fx.Int64,
             STOK: fx.Int64, TILES: fx.Int64):
        tid = fx.Int32(gpu.thread_id("x"))
        bid = fx.Int32(gpu.block_id("x"))
        if bid == 0:
            base = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(Smem).peek().raw.ptr))
            ids = _rsrc(IDS)
            stok = _rsrc(STOK)
            tiles = _rsrc(TILES)
            # threads >= 256 mirror expert tid & 255 and never write per-expert state
            ex = tid & 255
            mine = tid < 256
            # LDS words: [0,256) counts, [256,512) cursors, [512,768) row scan, [768,1024) tile scan
            if mine:
                _lds_st(base, ex * 4, 0)
            gpu.barrier()
            for chunk in range(0, R, PT * 16):
                for idx, eid in _load_ids(ids, chunk, tid, R, PT):
                    _lds_add(base, eid * 4, (idx < R).select(fx.Int32(1), fx.Int32(0)))
            gpu.barrier()
            c = _lds_ld(base, ex * 4)
            nt = (c + (BM - 1)) // BM
            v = c
            w = nt
            if mine:
                _lds_st(base, 2048 + ex * 4, v)
                _lds_st(base, 3072 + ex * 4, w)
            gpu.barrier()
            for d in range_constexpr(8):
                src = (ex >= (1 << d)).select(ex - (1 << d), ex)
                keep = (ex >= (1 << d)).select(fx.Int32(1), fx.Int32(0))
                pv = _lds_ld(base, 2048 + src * 4) * keep
                pw = _lds_ld(base, 3072 + src * 4) * keep
                gpu.barrier()
                v = v + pv
                w = w + pw
                if mine:
                    _lds_st(base, 2048 + ex * 4, v)
                    _lds_st(base, 3072 + ex * 4, w)
                gpu.barrier()
            roff = v - c
            toff = w - nt
            if mine:
                _lds_st(base, 1024 + ex * 4, roff)
                for j in range(nt):
                    rem = c - j * BM
                    n = (rem < BM).select(rem, fx.Int32(BM))
                    rec = fx.Vector.from_elements([ex, roff + j * BM, n, fx.Int32(0)], fx.Int32)
                    _st(tiles, 16 + (toff + j) * 16, rec)
            if tid == 255:
                _st(tiles, 0, w)
            gpu.barrier()
            for chunk in range(0, R, PT * 16):
                for idx, eid in _load_ids(ids, chunk, tid, R, PT):
                    p = _lds_add(base, 1024 + eid * 4, (idx < R).select(fx.Int32(1), fx.Int32(0)))
                    if idx < R:
                        _st(stok, p * 4, idx)
        else:
            # one 16 B chunk (8 values) per lane, 4 lanes per 32-value group, 4 chunks per thread
            x = _rsrc(X)
            xq = _rsrc(XQ)
            xs = _rsrc(XS)
            lane = tid % 64
            first = (bid - 1) * (PT * 4) + tid
            loads = []
            for j in range_constexpr(4):
                i = first + j * PT
                loads.append(_ld4(x, (i < R * 512).select(i, fx.Int32(0)) * 16))
            for j in range_constexpr(4):
                i = first + j * PT
                packed, ex = _quant8(loads[j])
                if i < R * 512:
                    _st(xq, i * 4, packed)
                    if i % 4 == 0:
                        row = i // 512
                        g = (i // 4) % 128
                        _st(xs, row * (_D // 32) + (g >> 4) * 16 + (g & 3) * 4 + ((g >> 2) & 3),
                            arith.trunci(T.i8, _raw(ex)))

    return prep


@flyc.jit
def _silu_mul_quant_store(accs, TM, TN, nrows, lane, l16, lg, start, cnt, oq, osc):
    """Stage-1 epilogue: gate tiles [0, TN/2), up tiles [TN/2, TN); MXFP4 rows in sorted order."""
    for m in range_constexpr(TM):
        r = m * 16 + l16
        pos = start + r
        for gi in range_constexpr(TN // 4):
            hs = []
            peak = fx.Int32(0)
            for half in range_constexpr(2):
                t = gi * 2 + half
                ga = accs[t * TM + m]
                ua = accs[(t + TN // 2) * TM + m]
                for j in range_constexpr(4):
                    gv = ga[j]
                    ep = fx.Float32(rocdl.exp2(T.f32, _raw(gv * fx.Float32(-1.4426950408889634))))
                    sig = fx.Float32(rocdl.rcp(T.f32, _raw(fx.Float32(1.0) + ep)))
                    h = fx.Float32(fx.BFloat16(gv * sig * ua[j]))
                    hs.append(h)
                    peak = _umax(peak, h.bitcast(fx.Int32) & 0x7FFFFFFF)
            peak = _umax(peak, _xor_lane(peak, lane, 16))
            peak = _umax(peak, _xor_lane(peak, lane, 32))
            ex = _e8m0(peak)
            scale = (ex << 23).bitcast(fx.Float32)
            qa = _pack_fp4(hs[0:4], scale)
            qb = _pack_fp4(hs[4:8], scale)
            col = nrows[gi * 2]
            if r < cnt:
                _st16(oq, pos * (_I // 2) + (col >> 1) + lg * 2, qa)
                _st16(oq, pos * (_I // 2) + (col >> 1) + 8 + lg * 2, qb)
                if lg == 0:
                    G = col >> 5
                    _st(osc, pos * (_I // 32) + (G & 3) * 4 + ((G >> 2) & 3),
                        arith.trunci(T.i8, _raw(ex)))


@functools.cache
def _up_kernel(R, BM, PD, NBW=1):
    """Stage-1 GEMM, tile BM x 256 (128 gate + 128 up columns), 256 K per stage.

    B fragments and scales are prefetched PD stages ahead in registers; the A tile goes
    global -> registers -> a double-buffered LDS tile ([BM][128 B], 16 B chunks xor-swizzled by
    row & 7); the tile's activation scales are staged in LDS once.
    """
    K = _D
    N = 2 * _I
    BN = 256
    TN = 4
    TM = BM // 16
    NIT = K // 256
    NNB = N // BN
    A_BYTES = BM * 128
    AJ = BM // 32
    # one row of scales per tile row, padded by 4 bytes so a fragment's 16 rows hit distinct banks
    AS_STR = K // 32 + 4
    AS_BASE = 2 * A_BYTES
    LDS_BYTES = AS_BASE + BM * AS_STR
    UNR = PD + 1
    NG = NNB // NBW
    S = NBW * NIT
    assert BM % 32 == 0 and PD >= 1 and NIT % UNR == 0 and NNB % NBW == 0

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    @flyc.kernel(known_block_size=[256, 1, 1])
    def up(AQ: fx.Int64, AS: fx.Int64, W: fx.Int64, WS: fx.Int64, STOK: fx.Int64,
           TILES: fx.Int64, OQ: fx.Int64, OS: fx.Int64):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % 64
        wave = _uniform(tid // 64)
        bid = _xcd_block(fx.Int32(gpu.block_id("x")))
        nb0 = bid % NG * NBW
        tile = bid // NG
        tl = _rsrc(TILES)
        if tile < _uniform(_ld1(tl, 0)):
            rec = _ld4(tl, 16 + tile * 16)
            e = _uniform(rec[0])
            start = _uniform(rec[1])
            cnt = _uniform(rec[2])
            stok = _rsrc(STOK)
            aq = _rsrc(AQ)
            asc = _rsrc(AS)
            w = _rsrc(W)
            ws = _rsrc(WS)
            lbase = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(Smem).peek().raw.ptr))
            l16 = lane % 16
            lg = lane // 16

            def row_of(r):
                return _ld1(stok, (start + (r < cnt).select(r, fx.Int32(0))) * 4)

            def nrows_of(nb):
                g0 = nb * 128 + wave * 32
                return [g0, g0 + 16, g0 + _I, g0 + _I + 16]

            nrows = nrows_of(0)
            b_off = [e * (N * K // 2) + (n >> 4) * (K * 8) + lane * 16 for n in nrows]
            bs_off = [e * (N * K // 32) + (n >> 5) * K + lg * 64 + l16 * 4 for n in nrows]
            crow = tid // 8
            cch = tid % 8
            a_off = []
            a_lds = []
            for j in range_constexpr(AJ):
                rr = crow + 32 * j
                row = row_of(rr)
                a_off.append(row * (K // 2) + cch * 16)
                a_lds.append(rr * 128 + ((cch ^ (rr & 7)) * 16))
                sv = _ld4(asc, row * (K // 32) + cch * 16)
                for i in range_constexpr(4):
                    _lds_st(lbase, AS_BASE + rr * AS_STR + cch * 16 + i * 4, sv[i])
            as_rd = [AS_BASE + (m * 16 + l16) * AS_STR + lg * 4 for m in range_constexpr(TM)]
            a_rd = [m * 2048 + l16 * 128 for m in range_constexpr(TM)]
            NBV = 2 * TN
            NQ = NBV + TN

            # stage s covers column block nb0 + s // NIT, K step s % NIT
            def load_b(s):
                it = s % NIT
                nb = nb0 + s // NIT
                bo = nb * (128 // 16 * K * 8) + it * 2048
                so = nb * (128 // 32 * K) + it * 256
                return ([_ld4(w, o + bo + u * 1024) for u in range_constexpr(2) for o in b_off]
                        + [_ld1(ws, o + so) for o in bs_off])

            def load_a(s):
                return [_ld4(aq, o + (s % NIT) * 128) for o in a_off]

            def store_a(it, regs):
                buf = lbase + (it & 1) * A_BYTES
                for j in range_constexpr(AJ):
                    llvm.StoreOp(_raw(regs[j]), _lds(buf, a_lds[j]), alignment=16)

            def compute(s, accs, bq):
                buf = lbase + (s & 1) * A_BYTES
                it = s % NIT
                shift = (it & 1) * 16
                ass = [_lds_ld(lbase, o + (it >> 1) * 16) >> shift for o in as_rd]
                out = list(accs)
                for u in range_constexpr(2):
                    sw = ((u * 4 + lg) ^ (l16 & 7)) * 16
                    avs = [fx.Vector(llvm.LoadOp(T.i32x4, _lds(buf, o + sw), alignment=16).res)
                           for o in a_rd]
                    for t in range_constexpr(TN):
                        for m in range_constexpr(TM):
                            out[t * TM + m] = fx.Vector(rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                                T.f32x4, [bq[u * TN + t], avs[m], out[t * TM + m], 4, 4,
                                          u * 2 + (t & 1), bq[NBV + t], u, ass[m]]))
                return out

            def clamp(it):
                return (it < S).select(it, fx.Int32(S - 1))

            # queues: B/scales for stages s .. s+PD-1, A registers for stages s+1 .. s+PD
            store_a(fx.Int32(0), load_a(fx.Int32(0)))
            bq = []
            for s in range_constexpr(PD):
                bq += load_b(fx.Int32(min(s, S - 1)))
            aqs = []
            for s in range_constexpr(1, PD + 1):
                aqs += load_a(fx.Int32(min(s, S - 1)))
            gpu.barrier()
            NA = TN * TM
            zero = [_raw(fx.Vector.filled(4, 0.0, fx.Float32)) for _ in range_constexpr(NA)]
            pipe = [_raw(x) for x in bq] + [_raw(x) for x in aqs]
            for j in range_constexpr(NBW):
                # unrolled by PD + 1 so the queues rotate statically (no copies of in-flight loads)
                for iv, state in range(j * (NIT // UNR), (j + 1) * (NIT // UNR), 1, init=zero + pipe):
                    cur = [fx.Vector(x) for x in state[:NA]]
                    q = list(state[NA:NA + PD * NQ])
                    ar = [fx.Vector(x) for x in state[NA + PD * NQ:]]
                    for p in range_constexpr(UNR):
                        it = fx.Int32(iv) * UNR + p
                        bcur = [fx.Vector(x) for x in q[:NBV]] + [fx.Int32(x) for x in q[NBV:NQ]]
                        nb_ = load_b(clamp(it + PD))
                        na_ = load_a(clamp(it + PD + 1))
                        rocdl.sched_barrier(0)
                        cur = compute(it, cur, bcur)
                        store_a(it + 1, ar[:AJ])
                        ar = ar[AJ:] + na_
                        q = q[NQ:] + [_raw(x) for x in nb_]
                        gpu.barrier()
                    results = yield [_raw(a) for a in cur] + [_raw(x) for x in q] + [_raw(x) for x in ar]
                accs = [fx.Vector(x) for x in results[:NA]]
                pipe = list(results[NA:])
                _silu_mul_quant_store(accs, TM, TN, nrows_of(nb0 + j), lane, l16, lg, start, cnt,
                                      _rsrc(OQ), _rsrc(OS))

    return up


@functools.cache
def _down_kernel(R, BM, PD, NSPLIT):
    """Stage-2 GEMM, one tile of BM rows against NNB/NSPLIT blocks of 256 columns.

    The A tile and its scales stay in LDS; B is prefetched PD stages ahead across column blocks,
    so the epilogue of one block overlaps the loads of the next.
    """
    K = _I
    N = _D
    BN = 256
    TN = 4
    TM = BM // 16
    NIT = K // 256
    NPB = N // BN // NSPLIT
    S = NPB * NIT
    UNR = PD + 1
    A_BYTES = BM * 128
    AJ = BM // 32
    AS_STR = K // 32 + 4
    AS_BASE = 2 * A_BYTES
    OSTRIDE = BN * 2 + 16
    O_BASE = (AS_BASE + BM * AS_STR + 15) // 16 * 16
    LDS_BYTES = O_BASE + BM * OSTRIDE
    LPR = BN * 2 // 16
    RPP = 256 // LPR
    assert BM % 32 == 0 and UNR % NIT == 0 and S % UNR == 0

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    @flyc.kernel(known_block_size=[256, 1, 1])
    def down(AQ: fx.Int64, AS: fx.Int64, W: fx.Int64, WS: fx.Int64, STOK: fx.Int64,
             TILES: fx.Int64, OUT: fx.Int64, RW: fx.Int64):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % 64
        wave = _uniform(tid // 64)
        bid = _xcd_block(fx.Int32(gpu.block_id("x")))
        tile = bid // NSPLIT
        nb0 = (bid % NSPLIT) * NPB
        tl = _rsrc(TILES)
        if tile < _uniform(_ld1(tl, 0)):
            rec = _ld4(tl, 16 + tile * 16)
            e = _uniform(rec[0])
            start = _uniform(rec[1])
            cnt = _uniform(rec[2])
            stok = _rsrc(STOK)
            aq = _rsrc(AQ)
            asc = _rsrc(AS)
            w = _rsrc(W)
            ws = _rsrc(WS)
            rw = _rsrc(RW)
            out = _rsrc(OUT)
            lbase = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(Smem).peek().raw.ptr))
            l16 = lane % 16
            lg = lane // 16

            def pos_of(r):
                return start + (r < cnt).select(r, fx.Int32(0))

            nrows = [nb0 * BN + wave * 64 + 16 * t for t in range_constexpr(TN)]
            b_off = [e * (N * K // 2) + (n >> 4) * (K * 8) + lane * 16 for n in nrows]
            bs_off = [e * (N * K // 32) + (n >> 5) * K + lg * 64 + l16 * 4 for n in nrows]

            def load_b(it):
                nbi = it >> 1
                ks = it & 1
                bo = nbi * (BN // 16 * K * 8) + ks * 2048
                so = nbi * (BN // 32 * K) + ks * 256
                return ([_ld4(w, o + bo + u * 1024) for u in range_constexpr(2) for o in b_off]
                        + [_ld1(ws, o + so) for o in bs_off])

            crow = tid // 8
            cch = tid % 8
            for s in range_constexpr(NIT):
                for j in range_constexpr(AJ):
                    rr = crow + 32 * j
                    v = _ld4(aq, pos_of(rr) * (K // 2) + s * 128 + cch * 16)
                    llvm.StoreOp(_raw(v), _lds(lbase, s * A_BYTES + rr * 128 + ((cch ^ (rr & 7)) * 16)),
                                 alignment=16)
            if tid < BM:
                sv = _ld4(asc, pos_of(tid) * 16)
                for i in range_constexpr(4):
                    _lds_st(lbase, AS_BASE + tid * AS_STR + i * 4, sv[i])
            wts = [_ld1(rw, _ld1(stok, pos_of(m * 16 + l16) * 4) * 4).bitcast(fx.Float32)
                   for m in range_constexpr(TM)]
            orow = tid // LPR
            ocol = tid % LPR
            otok = [_ld1(stok, pos_of(orow + RPP * i) * 4) * (_D * 2) + ocol * 16
                    for i in range_constexpr(BM // RPP)]
            a_rd = [m * 2048 + l16 * 128 for m in range_constexpr(TM)]
            as_rd = [AS_BASE + (m * 16 + l16) * AS_STR + lg * 4 for m in range_constexpr(TM)]
            NBV = 2 * TN
            NQ = NBV + TN

            def compute(ks, accs, bq):
                buf = lbase + ks * A_BYTES
                ass = [_lds_ld(lbase, o) >> (ks * 16) for o in as_rd]
                out_ = list(accs)
                for u in range_constexpr(2):
                    sw = ((u * 4 + lg) ^ (l16 & 7)) * 16
                    avs = [fx.Vector(llvm.LoadOp(T.i32x4, _lds(buf, o + sw), alignment=16).res)
                           for o in a_rd]
                    for t in range_constexpr(TN):
                        for m in range_constexpr(TM):
                            out_[t * TM + m] = fx.Vector(rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                                T.f32x4, [bq[u * TN + t], avs[m], out_[t * TM + m], 4, 4,
                                          u * 2 + (t & 1), bq[NBV + t], u, ass[m]]))
                return out_

            def epilogue(accs, nb):
                gpu.barrier()
                for m in range_constexpr(TM):
                    r = m * 16 + l16
                    for t in range_constexpr(TN):
                        a = accs[t * TM + m]
                        lo = _bf16_bits(a[0] * wts[m]) | (_bf16_bits(a[1] * wts[m]) << 16)
                        hi = _bf16_bits(a[2] * wts[m]) | (_bf16_bits(a[3] * wts[m]) << 16)
                        col = wave * (TN * 16) + t * 16 + lg * 4
                        llvm.StoreOp(_raw(fx.Vector.from_elements([lo, hi], fx.Int32)),
                                     _lds(lbase, O_BASE + r * OSTRIDE + col * 2), alignment=8)
                gpu.barrier()
                for i in range_constexpr(BM // RPP):
                    r = orow + RPP * i
                    v = fx.Vector(llvm.LoadOp(T.i32x4, _lds(lbase, O_BASE + r * OSTRIDE + ocol * 16),
                                              alignment=16).res)
                    if r < cnt:
                        _st(out, otok[i] + nb * (BN * 2), v)

            def clamp(it):
                return (it < S).select(it, fx.Int32(S - 1))

            bq = []
            for s in range_constexpr(PD):
                bq += load_b(fx.Int32(min(s, S - 1)))
            gpu.barrier()
            zero = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range_constexpr(TN * TM)]
            init = [_raw(x) for x in bq]
            for iv, state in range(0, S // UNR, 1, init=init):
                q = list(state)
                cur = zero
                for p in range_constexpr(UNR):
                    it = fx.Int32(iv) * UNR + p
                    bcur = [fx.Vector(x) for x in q[:NBV]] + [fx.Int32(x) for x in q[NBV:NQ]]
                    nb_ = load_b(clamp(it + PD))
                    rocdl.sched_barrier(0)
                    cur = compute(p % NIT, zero if p % NIT == 0 else cur, bcur)
                    q = q[NQ:] + [_raw(x) for x in nb_]
                    if const_expr(p % NIT == NIT - 1):
                        epilogue(cur, nb0 + (it >> 1))
                yield [_raw(x) for x in q]

    return down


def _wave_scan(v, lane):
    """Inclusive prefix sum over the 64 lanes of a wave."""
    for d in (1, 2, 4, 8, 16, 32):
        y = fx.Int32(rocdl.ds_bpermute(T.i32, _raw(((lane - d) & 63) * 4), _raw(v)))
        v = v + (lane >= d).select(y, fx.Int32(0))
    return v


# LDS bytes of the decode routing: [0, 1024) per-expert counts, then offsets; 1024 sink for masked
# stores; [1088, 1216) wave totals; [1216, 3264) touched experts (expert | count << 16, first row);
# rows grouped by expert from _SROW.
_SINK = 1024
_WT = 1088
_TINFO = 1216
_SROW = 3264


def _route_all(ids, lb, tid, lane, wave, R, W):
    """Counting sort of the R routed rows by expert in LDS; returns the number of touched experts."""
    P = (R + 64 * W - 1) // (64 * W)
    _lds_st(lb, (tid & 255) * 4, 0)
    gpu.barrier()
    items = []
    for k in range_constexpr(P):
        r = tid * P + k
        ok = r < R
        eid = ok.select(_ld1(ids, ok.select(r, fx.Int32(0)) * 4) & 255, fx.Int32(256))
        items.append((r, eid, _lds_add(lb, eid * 4, 1)))
    gpu.barrier()
    c = _lds_ld(lb, (tid & 255) * 4)
    f = (c > 0).select(fx.Int32(1), fx.Int32(0))
    ic = _wave_scan(c, lane)
    if_ = _wave_scan(f, lane)
    last = lane == 63
    _lds_st(lb, last.select(_WT + wave * 4, fx.Int32(_SINK)), ic)
    _lds_st(lb, last.select(_WT + 64 + wave * 4, fx.Int32(_SINK)), if_)
    gpu.barrier()
    wc = [_lds_ld(lb, _WT + w * 4) for w in range_constexpr(4)]
    wf = [_lds_ld(lb, _WT + 64 + w * 4) for w in range_constexpr(4)]
    offc = ic - c
    offf = if_ - f
    for w in range_constexpr(4):
        offc = offc + (wave > w).select(wc[w], fx.Int32(0))
        offf = offf + (wave > w).select(wf[w], fx.Int32(0))
    total = _uniform(wf[0] + wf[1] + wf[2] + wf[3])
    gpu.barrier()
    mine = tid < 256
    _lds_st(lb, mine.select((tid & 255) * 4, fx.Int32(_SINK)), offc)
    hit = mine.select(f, fx.Int32(0)) != 0
    _lds_st(lb, hit.select(_TINFO + offf * 8, fx.Int32(_SINK)), tid | (c << 16))
    _lds_st(lb, hit.select(_TINFO + offf * 8 + 4, fx.Int32(_SINK)), offc)
    gpu.barrier()
    for r, eid, rank in items:
        dst = _SROW + (_lds_ld(lb, (eid & 255) * 4) + rank) * 4
        _lds_st(lb, (eid < 256).select(dst, fx.Int32(_SINK)), r)
    gpu.barrier()
    return total


def _unit(lb, jj):
    """(expert, first sorted row, row count) of the jj-th touched expert."""
    w0 = _uniform(_lds_ld(lb, _TINFO + jj * 8))
    return w0 & 0xFFFF, _uniform(_lds_ld(lb, _TINFO + jj * 8 + 4)), w0 >> 16


def _quant32(vecs):
    """32 bf16 values (four i32x4 of bf16 pairs) to MXFP4: (i32x4 of fp4, e8m0 exponent)."""
    vals = []
    peak = fx.Int32(0)
    for v in vecs:
        for k in range_constexpr(4):
            lo = v[k] << 16
            hi = v[k] & fx.Int32(-65536)
            vals.append(lo.bitcast(fx.Float32))
            vals.append(hi.bitcast(fx.Float32))
            peak = _umax(peak, lo & 0x7FFFFFFF)
            peak = _umax(peak, hi & 0x7FFFFFFF)
    ex = _e8m0(peak)
    scale = (ex << 23).bitcast(fx.Float32)
    q = [_pack_fp4(vals[8 * i:8 * i + 8], scale) for i in range_constexpr(4)]
    return fx.Vector.from_elements(q, fx.Int32), ex


def _silu_mul_bf16(g, u):
    ep = fx.Float32(rocdl.exp2(T.f32, _raw(g * fx.Float32(-1.4426950408889634))))
    sig = fx.Float32(rocdl.rcp(T.f32, _raw(fx.Float32(1.0) + ep)))
    return fx.Float32(fx.BFloat16(g * sig * u))


def _pack_bf16x4(vals):
    lo = _bf16_bits(vals[0]) | (_bf16_bits(vals[1]) << 16)
    hi = _bf16_bits(vals[2]) | (_bf16_bits(vals[3]) << 16)
    return fx.Vector.from_elements([lo, hi], fx.Int32)


@functools.cache
def _quant_kernel(R, PT):
    """bf16 rows to MXFP4 (e8m0 per 32) in row order, scales in the layout the decode stage 1 loads."""

    @flyc.kernel(known_block_size=[PT, 1, 1])
    def quant(X: fx.Int64, XQ: fx.Int64, XS: fx.Int64):
        tid = fx.Int32(gpu.thread_id("x"))
        bid = fx.Int32(gpu.block_id("x"))
        x = _rsrc(X)
        xq = _rsrc(XQ)
        xs = _rsrc(XS)
        lane = tid % 64
        first = bid * (PT * 4) + tid
        loads = []
        for j in range_constexpr(4):
            i = first + j * PT
            loads.append(_ld4(x, (i < R * 512).select(i, fx.Int32(0)) * 16))
        for j in range_constexpr(4):
            i = first + j * PT
            packed, ex = _quant8(loads[j])
            if i < R * 512:
                _st(xq, i * 4, packed)
                if i % 4 == 0:
                    row = i // 512
                    g = (i // 4) % 128
                    _st(xs, row * (_D // 32) + (g >> 4) * 16 + (g & 3) * 4 + ((g >> 2) & 3),
                        arith.trunci(T.i8, _raw(ex)))

    return quant


@functools.cache
def _up_dec_kernel(R, W, TN, G, XQ):
    """Decode stage 1, persistent: units (touched expert, TN/2 gate + TN/2 up 16-column tiles), W
    waves splitting K.

    A comes from pre-quantized rows (XQ) or, without a quant pass, each lane quantizes its own 32
    bf16 activations (one MXFP4 group). The next unit's weights and first 16 rows are loaded right
    after the MFMAs, under the cross-wave reduction and the epilogue, which quantizes silu(gate) * up
    to MXFP4 by token row. Rows past an expert's first 16 are rare and take a slow path that reloads
    one K-chunk at a time.
    """
    K = _D
    N = 2 * _I
    NI = K // 256 // W
    HT = TN // 2
    NCG = _I // (HT * 16)
    RED = (_SROW + R * 4 + 15) // 16 * 16
    LDS_BYTES = RED + W * TN * 64 * 16
    NW = NI * 2 * TN
    NS = NI * TN
    PERSIST = G < min(R, _E) * NCG
    assert NI * W * 256 == K and HT % 2 == 0 and W >= 4 and (not XQ or NI % 2 == 0)

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    @flyc.kernel(known_block_size=[64 * W, 1, 1])
    def up_dec(X: fx.Int64, XS: fx.Int64, IDS: fx.Int64, W1: fx.Int64, WS1: fx.Int64,
               A2: fx.Int64, A2S: fx.Int64):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % 64
        wave = _uniform(tid // 64)
        bid = fx.Int32(gpu.block_id("x"))
        l16 = lane % 16
        lg = lane // 16
        lb = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(Smem).peek().raw.ptr))
        total = _route_all(_rsrc(IDS), lb, tid, lane, wave, R, W)
        nunits = total * NCG
        w = _rsrc(W1)
        ws = _rsrc(WS1)
        x = _rsrc(X)
        xs = _rsrc(XS)
        a2 = _rsrc(A2)
        a2s = _rsrc(A2S)
        it0 = wave * NI

        def cols(cg):
            g0 = cg * (HT * 16)
            return [g0 + 16 * t for t in range_constexpr(HT)] + [g0 + _I + 16 * t for t in range_constexpr(HT)]

        def w_off(e, n, i, u):
            return e * (N * K // 2) + (n >> 4) * (K * 8) + (it0 + i) * 2048 + u * 1024 + lane * 16

        def s_off(e, n, i):
            return e * (N * K // 32) + (n >> 5) * K + lg * 64 + l16 * 4 + (it0 + i) * 256

        def row_at(off, c, r):
            return _lds_ld(lb, _SROW + (off + (r < c).select(r, c - 1)) * 4)

        def load_a(row, i, u):
            if const_expr(XQ):
                return [_ld4(x, row * (K // 2) + (it0 + i) * 128 + u * 64 + lg * 16)]
            return [_ld4(x, row * (K * 2) + ((it0 + i) * 256 + u * 128 + lg * 32) * 2 + q * 16)
                    for q in range_constexpr(4)]

        def a_operand(regs, sw, i, u):
            if const_expr(XQ):
                return regs[0], sw, (2 * i + u) & 3
            av, ax = _quant32(regs)
            return av, ax, 0

        def load(u):
            e, off, c = _unit(lb, u // NCG)
            ncol = cols(u % NCG)
            row = row_at(off, c, l16)
            bv = [_ld4(w, w_off(e, n, i, uu)) for i in range_constexpr(NI) for uu in range_constexpr(2)
                  for n in ncol]
            bs = [_ld1(ws, s_off(e, n, i)) for i in range_constexpr(NI) for n in ncol]
            xa = [v for i in range_constexpr(NI) for uu in range_constexpr(2) for v in load_a(row, i, uu)]
            sw = [_ld1(xs, row * (K // 32) + wave * 16 + lg * 4)] if XQ else []
            return [_raw(v) for v in bv + bs + xa + sw]

        def mma(bv, bs, xa, sw, i, uu, accs):
            av, ax, osel = a_operand(xa, sw, i, uu)
            for t in range_constexpr(TN):
                accs[t] = fx.Vector(rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                    T.f32x4, [bv[t], av, accs[t], 4, 4, uu * 2 + (t & 1), bs[t], osel, ax]))
            return accs

        def reduce_store(accs, cg, r, row, c):
            for t in range_constexpr(TN):
                llvm.StoreOp(_raw(accs[t]), _lds(lb, RED + ((wave * TN + t) * 64 + lane) * 16), alignment=16)
            gpu.barrier()
            for q in range_constexpr(HT // 2):
                if wave == q % W:
                    hs = []
                    for pp in range_constexpr(2 * q, 2 * q + 2):
                        g = [fx.Float32(0.0)] * 4
                        uv_ = [fx.Float32(0.0)] * 4
                        for wv in range_constexpr(W):
                            gv = fx.Vector(llvm.LoadOp(T.f32x4, _lds(lb, RED + ((wv * TN + pp) * 64 + lane) * 16),
                                                       alignment=16).res)
                            uv = fx.Vector(llvm.LoadOp(T.f32x4, _lds(lb, RED + ((wv * TN + pp + HT) * 64 + lane) * 16),
                                                       alignment=16).res)
                            g = [g[k] + gv[k] for k in range_constexpr(4)]
                            uv_ = [uv_[k] + uv[k] for k in range_constexpr(4)]
                        hs += [_silu_mul_bf16(g[k], uv_[k]) for k in range_constexpr(4)]
                    peak = fx.Int32(0)
                    for hv in hs:
                        peak = _umax(peak, hv.bitcast(fx.Int32) & 0x7FFFFFFF)
                    peak = _umax(peak, _xor_lane(peak, lane, 16))
                    peak = _umax(peak, _xor_lane(peak, lane, 32))
                    ex = _e8m0(peak)
                    scale = (ex << 23).bitcast(fx.Float32)
                    qa = _pack_fp4(hs[0:4], scale)
                    qb = _pack_fp4(hs[4:8], scale)
                    col = cg * (HT * 16) + 32 * q
                    if r < c:
                        _st16(a2, row * (_I // 2) + (col >> 1) + lg * 2, qa)
                        _st16(a2, row * (_I // 2) + (col >> 1) + 8 + lg * 2, qb)
                        if lg == 0:
                            gg = col >> 5
                            _st(a2s, row * (_I // 32) + (gg & 3) * 4 + ((gg >> 2) & 3),
                                arith.trunci(T.i8, _raw(ex)))
            gpu.barrier()

        def unit_body(u, state):
            e, off, c = _unit(lb, u // NCG)
            cg = u % NCG
            ncol = cols(cg)
            bv = [fx.Vector(v) for v in state[:NW]]
            bs = [fx.Int32(v) for v in state[NW:NW + NS]]
            na = 1 if XQ else 4
            xa = [fx.Vector(v) for v in state[NW + NS:NW + NS + NI * 2 * na]]
            sw = fx.Int32(state[-1]) if XQ else None
            accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range_constexpr(TN)]
            for i in range_constexpr(NI):
                for uu in range_constexpr(2):
                    k = i * 2 + uu
                    accs = mma(bv[k * TN:(k + 1) * TN], bs[i * TN:(i + 1) * TN], xa[k * na:(k + 1) * na],
                               sw, i, uu, accs)
            nxt = None
            if const_expr(PERSIST):
                rocdl.sched_barrier(0)
                un = u + G
                nxt = load((un < nunits).select(un, u))
                rocdl.sched_barrier(0)
            reduce_store(accs, cg, l16, row_at(off, c, l16), c)
            for p in range(1, (c + 15) // 16):
                r = fx.Int32(p) * 16 + l16
                row = row_at(off, c, r)
                sw2 = _ld1(xs, row * (K // 32) + wave * 16 + lg * 4) if XQ else None
                accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range_constexpr(TN)]
                for i in range_constexpr(NI):
                    for uu in range_constexpr(2):
                        bvv = [_ld4(w, w_off(e, n, i, uu)) for n in ncol]
                        bss = [_ld1(ws, s_off(e, n, i)) for n in ncol]
                        accs = mma(bvv, bss, load_a(row, i, uu), sw2, i, uu, accs)
                        rocdl.sched_barrier(0)
                reduce_store(accs, cg, r, row, c)
            return nxt

        if const_expr(PERSIST):
            first = (bid < nunits).select(bid, fx.Int32(0))
            for iu, state in range(bid, nunits, G, init=load(first)):
                nxt = unit_body(fx.Int32(iu), state)
                yield nxt
        else:
            if bid < nunits:
                unit_body(bid, load(bid))

    return up_dec, NCG


@functools.cache
def _down_dec_kernel(R, W, TN, G):
    """Decode stage 2, persistent: units (touched expert, W * TN 16-column tiles), full K = 512 per wave.

    A is the MXFP4 intermediate by token row; the next unit is loaded right after the MFMAs; the
    routing weight is applied and bf16 goes straight to the token's output row.
    """
    K = _I
    N = _D
    CPW = TN * 16
    NCG = N // (W * CPW)
    LDS_BYTES = (_SROW + R * 4 + 15) // 16 * 16
    NW = 2 * 2 * TN
    NS = 2 * TN
    PERSIST = G < min(R, _E) * NCG
    assert TN % 2 == 0 and W >= 4

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    @flyc.kernel(known_block_size=[64 * W, 1, 1])
    def down_dec(A2: fx.Int64, A2S: fx.Int64, IDS: fx.Int64, W2: fx.Int64, WS2: fx.Int64,
                 RW: fx.Int64, OUT: fx.Int64):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % 64
        wave = _uniform(tid // 64)
        bid = fx.Int32(gpu.block_id("x"))
        l16 = lane % 16
        lg = lane // 16
        lb = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(Smem).peek().raw.ptr))
        total = _route_all(_rsrc(IDS), lb, tid, lane, wave, R, W)
        nunits = total * NCG
        w = _rsrc(W2)
        ws = _rsrc(WS2)
        a2 = _rsrc(A2)
        a2s = _rsrc(A2S)
        rw = _rsrc(RW)
        out = _rsrc(OUT)

        def cols(cg):
            return [cg * (W * CPW) + wave * CPW + 16 * t for t in range_constexpr(TN)]

        def w_off(e, n, i, u):
            return e * (N * K // 2) + (n >> 4) * (K * 8) + i * 2048 + u * 1024 + lane * 16

        def s_off(e, n, i):
            return e * (N * K // 32) + (n >> 5) * K + lg * 64 + l16 * 4 + i * 256

        def row_at(off, c, r):
            return _lds_ld(lb, _SROW + (off + (r < c).select(r, c - 1)) * 4)

        def load_rows(row):
            return ([_ld4(a2, row * (K // 2) + k * 64 + lg * 16) for k in range_constexpr(4)]
                    + [_ld1(a2s, row * (K // 32) + lg * 4), _ld1(rw, row * 4)])

        def load(u):
            e, off, c = _unit(lb, u // NCG)
            ncol = cols(u % NCG)
            row = row_at(off, c, l16)
            bv = [_ld4(w, w_off(e, n, i, uu)) for i in range_constexpr(2) for uu in range_constexpr(2) for n in ncol]
            bs = [_ld1(ws, s_off(e, n, i)) for i in range_constexpr(2) for n in ncol]
            return [_raw(v) for v in bv + bs + load_rows(row)]

        def mma(bv, bs, av, sw, k, accs):
            for t in range_constexpr(TN):
                accs[t] = fx.Vector(rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                    T.f32x4, [bv[t], av, accs[t], 4, 4, (k & 1) * 2 + (t & 1), bs[t], k, sw]))
            return accs

        def store(accs, ncol, r, row, c, wt):
            for t in range_constexpr(TN):
                ov = _pack_bf16x4([accs[t][k] * wt for k in range_constexpr(4)])
                if r < c:
                    _st(out, row * (N * 2) + (ncol[t] + 4 * lg) * 2, ov)

        def unit_body(u, state):
            e, off, c = _unit(lb, u // NCG)
            ncol = cols(u % NCG)
            bv = [fx.Vector(v) for v in state[:NW]]
            bs = [fx.Int32(v) for v in state[NW:NW + NS]]
            av = [fx.Vector(v) for v in state[NW + NS:NW + NS + 4]]
            sw = fx.Int32(state[NW + NS + 4])
            wt = fx.Int32(state[NW + NS + 5]).bitcast(fx.Float32)
            accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range_constexpr(TN)]
            for k in range_constexpr(4):
                accs = mma(bv[k * TN:(k + 1) * TN], bs[(k >> 1) * TN:((k >> 1) + 1) * TN], av[k], sw, k, accs)
            nxt = None
            if const_expr(PERSIST):
                rocdl.sched_barrier(0)
                un = u + G
                nxt = load((un < nunits).select(un, u))
                rocdl.sched_barrier(0)
            store(accs, ncol, l16, row_at(off, c, l16), c, wt)
            for p in range(1, (c + 15) // 16):
                r = fx.Int32(p) * 16 + l16
                row = row_at(off, c, r)
                rr = load_rows(row)
                accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range_constexpr(TN)]
                for k in range_constexpr(4):
                    bvv = [_ld4(w, w_off(e, n, k >> 1, k & 1)) for n in ncol]
                    bss = [_ld1(ws, s_off(e, n, k >> 1)) for n in ncol]
                    accs = mma(bvv, bss, rr[k], rr[4], k, accs)
                    rocdl.sched_barrier(0)
                store(accs, ncol, r, row, c, rr[5].bitcast(fx.Float32))
            return nxt

        if const_expr(PERSIST):
            first = (bid < nunits).select(bid, fx.Int32(0))
            for iu, state in range(bid, nunits, G, init=load(first)):
                nxt = unit_body(fx.Int32(iu), state)
                yield nxt
        else:
            if bid < nunits:
                unit_body(bid, load(bid))

    return down_dec, NCG


_DEC_MAX = 384


def _dec_config(rows):
    """Decode path: (quantize X in a separate pass, stage-1 waves, stage-1 16-column tiles, stage-1
    grid, stage-2 waves, stage-2 tiles per wave, stage-2 grid)."""
    return 0 if rows <= 16 else 1, 8, 4, 256, 4, 2, 512


CFG = None  # check override: a (BM, pd1, pd2, nsplit, nbw) tuple used at every row count; set before the first call


def _config(rows):
    if CFG is not None:
        return CFG
    """(BM, stage-1 prefetch depth, stage-2 prefetch depth, stage-2 column groups per tile,
    stage-1 column blocks per workgroup).

    BM = 128 where an expert holds 64..128 rows, so its weights are read by one tile, not two.
    """
    if rows < 8192:
        return 32, 1, 1, 16, 1
    if 16384 < rows <= 32768:
        return 128, 1, 1, 4, 1
    if rows < 40000:
        return 64, 1, 1, 16, 1
    return 64, 1, 1, 2, 2


def _workspace(rows):
    sizes = (rows * _D // 2, rows * _D // 32, rows * 4, 16 + _max_tiles(rows, 32) * 16,
             rows * _I // 2, rows * _I // 32)
    offsets = []
    total = 0
    for size in sizes:
        offsets.append(total)
        total += (size + _ALIGN - 1) // _ALIGN * _ALIGN
    return total, tuple(offsets)


def _plan_dec(rows):
    xq, w1, tn1, gr1, w2, tn2, gr2 = _dec_config(rows)
    g1, ncg1 = _up_dec_kernel(rows, w1, tn1, gr1, xq)
    g2, ncg2 = _down_dec_kernel(rows, w2, tn2, gr2)
    gr1 = min(gr1, min(rows, _E) * ncg1)
    gr2 = min(gr2, min(rows, _E) * ncg2)
    qk = _quant_kernel(rows, 256) if xq else None
    nq = (rows * 512 + 1023) // 1024

    @flyc.jit
    def launch(X: fx.Int64, IDS: fx.Int64, W1: fx.Int64, WS1: fx.Int64, W2: fx.Int64,
               WS2: fx.Int64, RW: fx.Int64, OUT: fx.Int64, XQ: fx.Int64, XS: fx.Int64,
               STOK: fx.Int64, TILES: fx.Int64, A2: fx.Int64, A2S: fx.Int64,
               stream: fx.Stream):
        if const_expr(xq):
            qk(X, XQ, XS).launch(grid=(nq, 1, 1), block=(256, 1, 1), stream=stream)
            g1(XQ, XS, IDS, W1, WS1, A2, A2S).launch(grid=(gr1, 1, 1), block=(64 * w1, 1, 1), stream=stream)
        else:
            g1(X, XS, IDS, W1, WS1, A2, A2S).launch(grid=(gr1, 1, 1), block=(64 * w1, 1, 1), stream=stream)
        g2(A2, A2S, IDS, W2, WS2, RW, OUT).launch(grid=(gr2, 1, 1), block=(64 * w2, 1, 1), stream=stream)

    return (launch,) + _workspace(rows)


@functools.cache
def _plan(rows):
    if rows <= _DEC_MAX:
        return _plan_dec(rows)
    cfg = _config(rows)
    bm, pd1, pd2, nsplit = cfg[:4]
    nbw = cfg[4] if len(cfg) > 4 else 1
    max_tiles = _max_tiles(rows, bm)
    tile_blocks = (max_tiles + 7) // 8 * 8
    grid1 = -(-tile_blocks * (2 * _I // 256 // nbw) // (_XCD * _XC)) * (_XCD * _XC)
    grid2 = -(-tile_blocks * nsplit // (_XCD * _XC)) * (_XCD * _XC)
    pt = 256 if rows < 8192 else 1024
    prep = _prep_kernel(rows, bm, pt)
    g1 = _up_kernel(rows, bm, pd1, nbw)
    g2 = _down_kernel(rows, bm, pd2, nsplit)
    n_prep = 1 + (rows * 512 + pt * 4 - 1) // (pt * 4)

    @flyc.jit
    def launch(X: fx.Int64, IDS: fx.Int64, W1: fx.Int64, WS1: fx.Int64, W2: fx.Int64,
               WS2: fx.Int64, RW: fx.Int64, OUT: fx.Int64, XQ: fx.Int64, XS: fx.Int64,
               STOK: fx.Int64, TILES: fx.Int64, A2: fx.Int64, A2S: fx.Int64,
               stream: fx.Stream):
        prep(X, IDS, XQ, XS, STOK, TILES).launch(
            grid=(n_prep, 1, 1), block=(pt, 1, 1), stream=stream)
        g1(XQ, XS, W1, WS1, STOK, TILES, A2, A2S).launch(
            grid=(grid1, 1, 1), block=(256, 1, 1), stream=stream)
        g2(A2, A2S, W2, WS2, STOK, TILES, OUT, RW).launch(
            grid=(grid2, 1, 1), block=(256, 1, 1), stream=stream)

    sizes = (rows * _D // 2, rows * _D // 32, rows * 4, 16 + max_tiles * 16,
             rows * _I // 2, rows * _I // 32)
    offsets = []
    total = 0
    for size in sizes:
        offsets.append(total)
        total += (size + _ALIGN - 1) // _ALIGN * _ALIGN
    return launch, total, tuple(offsets)


def run(*, hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, activation,
        quant_type, doweight_stage1, gate_mode, act_quant, expert_mask, beta, linear_beta,
        out_dtype, out):
    rows = hidden_states.shape[0]
    launch, ws_bytes, offsets = _plan(rows)
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=hidden_states.device)
    base = ws.data_ptr()
    xq, xs, stok, tiles, a2, a2s = (base + o for o in offsets)
    launch(hidden_states.data_ptr(), topk_ids.data_ptr(), w1.data_ptr(), w1_scale.data_ptr(),
           w2.data_ptr(), w2_scale.data_ptr(), topk_weights.data_ptr(), out.data_ptr(),
           xq, xs, stok, tiles, a2, a2s,
           torch.cuda.current_stream(hidden_states.device).cuda_stream)
