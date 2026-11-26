"""bf16 GEMM ``out = a @ b.T`` in FlyDSL: each wave reduces its own K slice through a private LDS ring
(`_build_gemm`); past the largest `_CONFIGS` bucket, K is split across workgroups (`_build_fold`)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _std_arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_d
from flydsl._mlir.dialects import scf as _scf
from flydsl._mlir.dialects import vector as _vector
from flydsl.expr import arith as _arith
from flydsl.expr.typing import T as _T
from flydsl.expr.typing import as_ir_value as _irv

# M bucket -> (PBM, PBN, BK, KW, STAGES, ROT_Y): a PBM x PBN output tile per workgroup of KW waves, each
# streaming K / KW through STAGES LDS slots of BK columns from k-tile (bid_x + ROT_Y * bid_y) on.
_CONFIGS = {
    256: (8, 8, 128, 8, 3, 5),
    512: (16, 8, 128, 8, 2, 5),
    1024: (16, 16, 128, 8, 2, 5),
    2048: (32, 16, 64, 4, 4, 11),
}
_FOLD = (64, 64, 4, 6)  # (BM, BK, S, STAGES) of the split-K fold kernel

_PRELOAD = {"llvm_options": {"amdgpu-kernarg-preload-count": 16}}
_WAVE = 64
_SC01 = (1 << 4) | 1  # sc1 | sc0: system-coherent access past the non-coherent caches
_TAG_MUL = 0x9E3779B97F4A7C15  # Fibonacci-hash multiplier
_COUNT_BITS = 8  # low bits of a counter word count arrivals, the rest hold the launch tag
_TAG_MASK = (1 << (64 - _COUNT_BITS)) - 1
_CTR_STRIDE = 256  # bytes between two tiles' counters, so their atomics do not share a cache line


def _make_rsrc(ptr):
    return fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(ptr))


def _auxattr():
    i32 = ir.IntegerType.get_signless(32)
    return ir.IntegerAttr.get(i32, _SC01)


def _i64c(v):
    i64 = ir.IntegerType.get_signless(64)
    if v >= (1 << 63):
        v -= 1 << 64
    return _std_arith.ConstantOp(i64, ir.IntegerAttr.get(i64, v)).result


def _asm(text, constraints=""):
    _llvm.InlineAsmOp(None, [], text, constraints, has_side_effects=True)


def _lds_swz(row, chunks_per_row):
    """XOR key for the chunk index of LDS row `row`, shared by the DMA writer and the ds_read reader:
    the rows that share one bank window get distinct keys."""
    if chunks_per_row == 8:
        return (row >> 1) & 7
    if chunks_per_row == 16:
        return row & 15
    raise NotImplementedError(chunks_per_row)


def _src_offsets(tid, threads, nloads, row0, cpr, K):
    """Global byte offsets (k excluded) of a thread's 16-byte DMA chunks, pre-swizzled for LDS."""
    offs = []
    for j in range(nloads):
        c = tid + j * threads
        r = c // cpr
        q = (c % cpr) ^ _lds_swz(r, cpr)
        offs.append(fx.Int32(r + row0) * (K * 2) + q * 16)
    return offs


def _dma(rsrc, voff, lds_addr, koff_bytes):
    lds_p = _llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _irv(lds_addr)).result
    _llvm.InlineAsmOp(
        None,
        [lds_p, _irv(voff), rsrc, _irv(koff_bytes)],
        "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen lds",
        "s,v,s,s",
        has_side_effects=True,
    )


def _frag_offsets(row, lk, sw, BK):
    return [fx.Int64(row * BK + ((lk + 4 * kk) ^ sw) * 8) for kk in range(BK // 32)]


def _load_frags(ptr, stage_off, offs, step, kk, count):
    vec_ty = fx.Vector.make_type(8, fx.BFloat16)
    return [fx.ptr_load(ptr + (stage_off + offs[kk] + i * step), result_type=vec_ty) for i in range(count)]


def _mfma_stage(a_src, b_src, MR, NR, cs):
    """MFMAs of one LDS stage; a_src and b_src are (LDS pointer, stage offset, lane offsets, fragment step)."""
    cs = list(cs)
    for kk in range(len(a_src[2])):
        bf = _load_frags(*b_src, kk, NR)
        af = _load_frags(*a_src, kk, MR)
        for m in range(MR):
            for n in range(NR):
                cs[m * NR + n] = fx.rocdl.mfma_f32_16x16x32_bf16(
                    _T.vec(4, _T.f32), [af[m], bf[n], cs[m * NR + n], 0, 0, 0]
                )
    return cs


def _store_rows(acc, rsrc, base, N):
    hv = _std_arith.TruncFOp(_T.vec(4, _T.bf16), _irv(acc)).result
    zero = _irv(fx.Int32(0))
    for v in range(4):
        e = _vector.extract(hv, static_position=[v], dynamic_position=[])
        _rocdl_d.raw_ptr_buffer_store(e, rsrc, _irv(base + v * N * 2), zero)


def _ptr(elem, t):
    return flyc.from_c_void_p(elem, t.data_ptr(), assumed_align=16)


def _build_gemm(M, N, K, PBM, PBN, BK, KW, STAGES, ROT_Y):
    """KW single-wave K groups per workgroup, each with a private LDS ring and no barrier in its K loop.
    A tile narrower than the MFMA aliases its loaded rows into the rest of it and stores only its own."""
    MR = max(PBM // 16, 1)
    NR = max(PBN // 16, 1)
    NF = MR * NR
    CPR = BK // 8
    LA = PBM * CPR // _WAVE
    LB = PBN * CPR // _WAVE
    A_STAGE = PBM * BK
    B_STAGE = PBN * BK
    k_tiles = K // KW // BK
    WAIT = LA + LB
    assert M % PBM == 0 and N % PBN == 0 and LA * _WAVE == PBM * CPR and LB * _WAVE == PBN * CPR
    assert k_tiles >= STAGES and NF * _WAVE * 8 <= STAGES * A_STAGE

    @fx.struct
    class _Smem:
        a_lds: fx.Array[fx.BFloat16, KW * STAGES * A_STAGE, 16]
        b_lds: fx.Array[fx.BFloat16, KW * STAGES * B_STAGE, 16]

    @flyc.kernel
    def gemm_kernel(A: fx.Pointer, B: fx.Pointer, C: fx.Pointer):
        bid_x, bid_y, _ = fx.block_idx
        rsrc_a = _make_rsrc(A)
        rsrc_b = _make_rsrc(B)
        lds = fx.SharedAllocator().allocate(_Smem)
        a_ptr = lds.a_lds.peek().ptr
        b_ptr = lds.b_lds.peek().ptr
        a_i64 = fx.Int64(fx.ptrtoint(a_ptr))
        b_i64 = fx.Int64(fx.ptrtoint(b_ptr))

        tid_wg = fx.Int32(fx.thread_idx.x)
        lane = tid_wg % _WAVE
        kw = tid_wg // _WAVE
        kw_s = fx.Int32(fx.rocdl.readfirstlane(_T.i32, _irv(kw)))
        kw_a = fx.Int64(kw_s) * (STAGES * A_STAGE)
        kw_b = fx.Int64(kw_s) * (STAGES * B_STAGE)

        src_a = _src_offsets(lane, _WAVE, LA, fx.Int32(bid_x) * PBM, CPR, K)
        src_b = _src_offsets(lane, _WAVE, LB, fx.Int32(bid_y) * PBN, CPR, K)

        def issue_tile(koff_bytes, stage):
            st = fx.Int64(stage)
            a_base = a_i64 + (kw_a + st * A_STAGE) * 2
            b_base = b_i64 + (kw_b + st * B_STAGE) * 2
            for j in fx.range_constexpr(LB):
                _dma(rsrc_b, src_b[j], b_base + j * _WAVE * 16, koff_bytes)
            for j in fx.range_constexpr(LA):
                _dma(rsrc_a, src_a[j], a_base + j * _WAVE * 16, koff_bytes)

        def wait(vmcnt):
            _asm(f"s_waitcnt vmcnt({vmcnt})\n\ts_waitcnt lgkmcnt(0)")

        lr = lane % 16
        lk = lane // 16
        sw = _lds_swz(lr, CPR)
        offA = _frag_offsets(lr % min(PBM, 16), lk, sw, BK)
        offB = _frag_offsets(lr % min(PBN, 16), lk, sw, BK)

        def compute_tile(stage, cs):
            st = fx.Int64(stage)
            a_src = (a_ptr, kw_a + st * A_STAGE, offA, 16 * BK)
            return _mfma_stage(a_src, (b_ptr, kw_b + st * B_STAGE, offB, 16 * BK), MR, NR, cs)

        # Each workgroup starts at its own k-tile so concurrent loads spread over K.
        rot = (fx.Int32(bid_x) + fx.Int32(bid_y) * ROT_Y) % k_tiles
        kb0 = kw_s * ((K // KW) * 2)

        def _koff(t):
            return kb0 + ((t + rot) % k_tiles) * (BK * 2)

        for s in fx.range_constexpr(STAGES - 1):
            issue_tile(_koff(s), s)
        fx.rocdl.sched_barrier(0)

        acc0 = _arith.constant_vector(0.0, _T.vec(4, _T.f32))
        init_state = [fx.Int32(0), fx.Index(0)] + [acc0] * NF
        for _t, state in range(0, k_tiles - (STAGES - 1), 1, init=init_state):
            kb = state[0]
            cur = fx.Index(state[1])
            cs = state[2:]
            nxt = (cur + 1) % STAGES
            wr = (cur + STAGES - 1) % STAGES
            wait((STAGES - 2) * WAIT)
            issue_tile(_koff(kb + (STAGES - 1)), wr)
            cs_new = compute_tile(cur, cs)
            results = yield [kb + 1, nxt] + cs_new
        cur = fx.Index(results[1])
        cs = results[2:]
        for s in fx.range_constexpr(STAGES - 1):
            wait((STAGES - 2 - s) * WAIT)
            cs = compute_tile(cur, cs)
            cur = (cur + 1) % STAGES

        # Sum the K groups' partials through the A ring in wave order, so the result is bitwise fixed.
        v4f32 = _T.vec(4, _T.f32)
        for i in fx.range_constexpr(NF):
            fx.ptr_store(cs[i], a_ptr + (kw_a + fx.Int64((i * _WAVE + lane) * 8)))
        _asm("s_waitcnt lgkmcnt(0)\n\ts_barrier")
        owner = _arith.cmpi(_arith.CmpIPredicate.eq, _irv(kw), _irv(fx.Int32(0)))
        if fx.const_expr(PBM < 16 or PBN < 16):
            owner = _arith.andi(owner, _arith.andi(_irv(lr < PBN), _irv(lk < (PBM // 4))))
        if_owner = _scf.IfOp(_irv(owner), [], has_else=False)
        with ir.InsertionPoint(if_owner.then_block):
            red = []
            for i in fx.range_constexpr(NF):
                acc = fx.ptr_load(a_ptr + fx.Int64((i * _WAVE + lane) * 8), result_type=v4f32)
                for q in fx.range_constexpr(1, KW):
                    acc = _arith.addf(
                        acc,
                        fx.ptr_load(
                            a_ptr + fx.Int64(q * STAGES * A_STAGE + (i * _WAVE + lane) * 8), result_type=v4f32
                        ),
                    )
                red.append(acc)
            rsrc_c = _make_rsrc(C)
            for i in fx.range_constexpr(NF):
                row = fx.Int32(bid_x) * PBM + (i // NR) * 16 + lk * 4
                col = fx.Int32(bid_y) * PBN + (i % NR) * 16 + lr
                _store_rows(red[i], rsrc_c, (row * N + col) * 2, N)
            _scf.YieldOp([])

    @flyc.jit
    def launch(A: fx.Pointer, B: fx.Pointer, C: fx.Pointer, stream: fx.Stream):
        gemm_kernel(A, B, C).launch(grid=(M // PBM, N // PBN, 1), block=(_WAVE * KW, 1, 1), stream=stream)

    compiled = flyc.compile[_PRELOAD](launch)

    def run_gemm(a, b, out):
        compiled(
            _ptr(fx.BFloat16, a),
            _ptr(fx.BFloat16, b),
            _ptr(fx.BFloat16, out),
            stream=fx.Stream(torch.cuda.current_stream(a.device)),
        )

    return run_gemm


def _fold_tail(MODE, bid_x, bid_z, TILE_F, wid, NF, lane, PLANE_BYTES, cs, rsrc_w, zero, W, ctr_off, tid_i, w0, tag, tag_word, S, a_ptr, v4f32, i64, BM, NR, WM, WN, wm, wn, lk, lr, N, rsrc_c):
    """The fold kernel from its partials on; MODE selects a check arm: full, counter, store, partials."""
    def write_own(cond):
        # check arms (wrong output by design): the workgroup writes its own split's partial
        if_o = _scf.IfOp(cond, [], has_else=False)
        with ir.InsertionPoint(if_o.then_block):
            for f in fx.range_constexpr(NF):
                r0 = fx.Int32(bid_x) * BM + (f // NR) * 16 * WM + wm * 16 + lk * 4
                c0 = (f % NR) * 16 * WN + wn * 16 + lr
                _store_rows(cs[f], rsrc_c, (r0 * N + c0) * 2, N)
            _scf.YieldOp([])

    split0 = _irv(fx.Int32(bid_z) == 0)
    if MODE == "partials":
        write_own(split0)
        return
    tile_base = fx.Int32(bid_x) * (TILE_F * 4)
    lane_off = (wid * NF * _WAVE + lane) * 16
    for f in fx.range_constexpr(NF):
        off = tile_base + fx.Int32(bid_z) * PLANE_BYTES + lane_off + f * _WAVE * 16
        _rocdl_d.raw_ptr_buffer_store(cs[f], rsrc_w, _irv(off), zero, aux=_auxattr())

    gptr = _llvm.IntToPtrOp(
        ir.Type.parse("!llvm.ptr<1>"),
        _std_arith.AddIOp(
            _llvm.PtrToIntOp(i64, W.llvm_ptr).result, _std_arith.ExtSIOp(i64, _irv(ctr_off)).result
        ).result,
    ).result
    is_t0 = _arith.cmpi(_arith.CmpIPredicate.eq, _irv(tid_i), _irv(fx.Int32(0)))
    stale = _std_arith.CmpIOp(
        _std_arith.CmpIPredicate.ne, _std_arith.ShRUIOp(w0, _i64c(_COUNT_BITS)).result, tag
    ).result
    if_r = _scf.IfOp(_std_arith.AndIOp(_irv(is_t0), stale).result, [], has_else=False)
    with ir.InsertionPoint(if_r.then_block):
        _llvm.AtomicCmpXchgOp(
            gptr,
            w0,
            tag_word,
            _llvm.AtomicOrdering.monotonic,
            _llvm.AtomicOrdering.monotonic,
            syncscope="agent",
        )
        _scf.YieldOp([])
    # Every partial store of this workgroup is acknowledged before it counts in.
    _asm("s_waitcnt vmcnt(0)\n\ts_barrier", "~{memory}")
    if MODE == "store":
        write_own(split0)
        return
    if_a = _scf.IfOp(_irv(is_t0), [], has_else=False)
    with ir.InsertionPoint(if_a.then_block):
        old = _llvm.atomicrmw(
            _llvm.AtomicBinOp.add, gptr, _i64c(1), _llvm.AtomicOrdering.monotonic, syncscope="agent"
        )
        last = _std_arith.CmpIOp(
            _std_arith.CmpIPredicate.eq, old, _std_arith.OrIOp(tag_word, _i64c(S - 1)).result
        )
        flag = _std_arith.SelectOp(last.result, _irv(fx.Float32(1.0)), _irv(fx.Float32(0.0))).result
        fx.ptr_store(_vector.broadcast(v4f32, flag), a_ptr + fx.Int64(0))
        _scf.YieldOp([])
    _asm("s_waitcnt lgkmcnt(0)\n\ts_barrier", "~{memory}")
    fl = fx.ptr_load(a_ptr + fx.Int64(0), result_type=v4f32)
    fl0 = _vector.extract(_irv(fl), static_position=[0], dynamic_position=[])
    is_last = _std_arith.CmpFOp(_std_arith.CmpFPredicate.OGT, fl0, _irv(fx.Float32(0.5))).result
    if MODE == "counter":
        write_own(is_last)
        return
    if_f = _scf.IfOp(is_last, [], has_else=False)
    with ir.InsertionPoint(if_f.then_block):
        zi = fx.Int32(bid_z)
        others = []
        for i in fx.range_constexpr(S - 1):
            zj = (zi + (1 + i)) % S
            row = []
            for f in fx.range_constexpr(NF):
                off = tile_base + zj * PLANE_BYTES + lane_off + f * _WAVE * 16
                row.append(_rocdl_d.raw_ptr_buffer_load(v4f32, rsrc_w, _irv(off), zero, aux=_auxattr()))
            others.append(row)
        for f in fx.range_constexpr(NF):
            acc = None
            for z in fx.range_constexpr(S):
                rel = (fx.Int32(z) - zi + (S - 1)) % S
                v = others[S - 2][f]
                for i in fx.range_constexpr(S - 2):
                    v = _std_arith.SelectOp(_irv(rel == i), others[i][f], v).result
                v = _std_arith.SelectOp(_irv(zi == z), cs[f], v).result
                acc = v if acc is None else _arith.addf(acc, v)
            r0 = fx.Int32(bid_x) * BM + (f // NR) * 16 * WM + wm * 16 + lk * 4
            c0 = (f % NR) * 16 * WN + wn * 16 + lr
            _store_rows(acc, rsrc_c, (r0 * N + c0) * 2, N)
        _scf.YieldOp([])


def _build_fold(M, N, K, BM, BK, S, STAGES, STRIDE=_CTR_STRIDE, MODE="full"):
    """Split-K over S workgroups per BM-row tile: each publishes its fp32 partial and counts in on its tile's
    counter, whose high bits tag the launch (a stale tag is reset by compare-and-swap). The last one in sums
    the partials in split order, so no workgroup waits for another."""
    BN = N
    WM, WN = 2, 2
    TPW = WM * WN * _WAVE
    MR = BM // (16 * WM)
    NR = BN // (16 * WN)
    NF = MR * NR
    CPR = BK // 8
    k_tiles = (K // S) // BK
    m_tiles = M // BM
    LA = BM * CPR // TPW
    LB = BN * CPR // TPW
    A_STAGE = BM * BK
    B_STAGE = BN * BK
    TILE_F = BM * BN
    PLANE_BYTES = m_tiles * TILE_F * 4
    CTR_OFF = S * PLANE_BYTES
    WAIT = LA + LB
    assert M % BM == 0 and k_tiles >= STAGES and LA * TPW == BM * CPR and LB * TPW == BN * CPR

    @fx.struct
    class _Smem:
        a_lds: fx.Array[fx.BFloat16, STAGES * A_STAGE, 16]
        b_lds: fx.Array[fx.BFloat16, STAGES * B_STAGE, 16]

    @flyc.kernel
    def fold_kernel(A: fx.Pointer, B: fx.Pointer, W: fx.Pointer, C: fx.Pointer):
        i64 = ir.IntegerType.get_signless(64)
        v4f32 = _T.vec(4, _T.f32)
        bid_x, _, bid_z = fx.block_idx
        rsrc_a = _make_rsrc(A)
        rsrc_b = _make_rsrc(B)
        rsrc_c = _make_rsrc(C)
        rsrc_w = _make_rsrc(W)
        zero = _irv(fx.Int32(0))

        # The launch tag and the old counter word are fetched before any DMA.
        ctr_off = fx.Int32(bid_x) * STRIDE + CTR_OFF
        w0 = _rocdl_d.raw_ptr_buffer_load(i64, rsrc_w, _irv(ctr_off), zero, aux=_auxattr())
        did = _llvm.call_intrinsic(i64, "llvm.amdgcn.dispatch.id", [], [], [])
        qp = _llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
        qpi = _llvm.PtrToIntOp(i64, qp).result
        tag = _std_arith.AndIOp(
            _std_arith.AddIOp(did, _std_arith.MulIOp(qpi, _i64c(_TAG_MUL)).result).result, _i64c(_TAG_MASK)
        ).result
        tag_word = _std_arith.ShLIOp(tag, _i64c(_COUNT_BITS)).result

        lds = fx.SharedAllocator().allocate(_Smem)
        a_ptr = lds.a_lds.peek().ptr
        b_ptr = lds.b_lds.peek().ptr
        a_i64 = fx.Int64(fx.ptrtoint(a_ptr))
        b_i64 = fx.Int64(fx.ptrtoint(b_ptr))

        tid_i = fx.Int32(fx.thread_idx.x)
        wid = tid_i // _WAVE
        lane = tid_i % _WAVE
        wave_off = fx.Int64(fx.rocdl.readfirstlane(_T.i64, _irv(fx.Int64(wid) * (_WAVE * 16))))

        src_a = _src_offsets(tid_i, TPW, LA, fx.Int32(bid_x) * BM, CPR, K)
        src_b = _src_offsets(tid_i, TPW, LB, 0, CPR, K)

        def issue_tile(koff_bytes, stage):
            st = fx.Int64(stage)
            a_base = a_i64 + (st * A_STAGE) * 2 + wave_off
            b_base = b_i64 + (st * B_STAGE) * 2 + wave_off
            for j in fx.range_constexpr(LA):
                _dma(rsrc_a, src_a[j], a_base + j * TPW * 16, koff_bytes)
            for j in fx.range_constexpr(LB):
                _dma(rsrc_b, src_b[j], b_base + j * TPW * 16, koff_bytes)

        def wait(vmcnt):
            _asm(f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier")

        wm = wid % WM
        wn = wid // WM
        lr = lane % 16
        lk = lane // 16
        sw = _lds_swz(lr, CPR)
        offA = _frag_offsets(wm * 16 + lr, lk, sw, BK)
        offB = _frag_offsets(wn * 16 + lr, lk, sw, BK)

        def compute_tile(stage, cs):
            st = fx.Int64(stage)
            a_src = (a_ptr, st * A_STAGE, offA, 16 * WM * BK)
            return _mfma_stage(a_src, (b_ptr, st * B_STAGE, offB, 16 * WN * BK), MR, NR, cs)

        kb0 = fx.Int32(bid_z) * ((K // S) * 2)

        def _koff(t):
            return kb0 + t * (BK * 2)

        for s in fx.range_constexpr(STAGES - 1):
            issue_tile(_koff(s), s)
        fx.rocdl.sched_barrier(0)

        acc0 = _arith.constant_vector(0.0, v4f32)
        init_state = [fx.Int32(0), fx.Index(0)] + [acc0] * NF
        for _t, state in range(0, k_tiles - (STAGES - 1), 1, init=init_state):
            kb = state[0]
            cur = fx.Index(state[1])
            cs = state[2:]
            nxt = (cur + 1) % STAGES
            wr = (cur + STAGES - 1) % STAGES
            wait((STAGES - 2) * WAIT)
            issue_tile(_koff(kb + (STAGES - 1)), wr)
            cs_new = compute_tile(cur, cs)
            results = yield [kb + 1, nxt] + cs_new
        cur = fx.Index(results[1])
        cs = results[2:]
        for s in fx.range_constexpr(STAGES - 1):
            wait((STAGES - 2 - s) * WAIT)
            cs = compute_tile(cur, cs)
            cur = (cur + 1) % STAGES
        cs = [_irv(c) for c in cs]

        _fold_tail(MODE, bid_x, bid_z, TILE_F, wid, NF, lane, PLANE_BYTES, cs, rsrc_w, zero, W, ctr_off, tid_i, w0, tag, tag_word, S, a_ptr, v4f32, i64, BM, NR, WM, WN, wm, wn, lk, lr, N, rsrc_c)

    @flyc.jit
    def launch(A: fx.Pointer, B: fx.Pointer, W: fx.Pointer, C: fx.Pointer, stream: fx.Stream):
        fold_kernel(A, B, W, C).launch(grid=(m_tiles, 1, S), block=(TPW, 1, 1), stream=stream)

    compiled = flyc.compile[_PRELOAD](launch)
    ws_floats = (CTR_OFF + STRIDE * m_tiles + 8) // 4

    def run_fold(a, b, out):
        # This call's own partials and counters; their contents start undefined.
        ws = torch.empty((ws_floats,), dtype=torch.float32, device=a.device)
        compiled(
            _ptr(fx.BFloat16, a),
            _ptr(fx.BFloat16, b),
            _ptr(fx.Float32, ws),
            _ptr(fx.BFloat16, out),
            stream=fx.Stream(torch.cuda.current_stream(a.device)),
        )

    return run_fold


@functools.lru_cache(maxsize=None)
def _launcher(M, N, K):
    for bucket in sorted(_CONFIGS):
        if M <= bucket:
            return _build_gemm(M, N, K, *_CONFIGS[bucket])
    return _build_fold(M, N, K, *_FOLD)


def run(*, a, b, trans_b, bias, out_dtype, out):
    _launcher(a.shape[0], b.shape[0], a.shape[1])(a, b, out)


def make_run(M, kind, *, cfg=None, stride=_CTR_STRIDE, mode="full", N=64, K=4096):
    """Check arm: kind "fold" (split-K over workgroups with the tagged counter, counter words ``stride`` bytes
    apart, fold ``mode``) or kind "gemm" with cfg = (PBM, PBN, BK, KW, STAGES, ROT_Y) (no split across workgroups)."""
    fn = _build_fold(M, N, K, *_FOLD, STRIDE=stride, MODE=mode) if kind == "fold" else _build_gemm(M, N, K, *cfg)

    def run(*, a, b, trans_b, bias, out_dtype, out):
        fn(a, b, out)

    return run
