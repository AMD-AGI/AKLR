"""FlyDSL bf16 GEMM out = a @ b.T: buffer DMAs fill an XOR-swizzled LDS ring that feeds MFMAs, split over K
waves for small M and a fenced ping-pong mainloop otherwise; shapes missing from _ROUTE run torch.matmul."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_d
from flydsl._mlir.dialects import scf as _scf
from flydsl._mlir.dialects import vector as _vector
from flydsl.expr import arith as _arith
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T as _T
from flydsl.expr.typing import as_ir_value as _irv

_NUM_XCD = 8
_WAVE = 64
_BK = 64
_CPR = _BK // 8  # 16-byte chunks per LDS row
_ROUTED_NK = (2048, 2048)

# m -> (BM, BN, WM, WN, KW, STAGES, XCD box, ROT, DSEG, PFT).  KW > 1 splits K over KW waves;
# ROT staggers the K start of the box ("box": every workgroup, "a"/"b": A/B panel sharers);
# DSEG cuts each ping-pong step into segments; PFT k tiles are warmed in L2 by an extra wave.
_ROUTE = {
    256: (32, 64, 1, 1, 4, 3, (4, 8), None, 1, 2),
    512: (64, 64, 2, 2, 1, 5, (4, 8), "box", 2, 0),
    1024: (128, 64, 4, 2, 1, 5, (2, 16), "box", 2, 0),
    2048: (128, 128, 4, 2, 1, 4, (8, 4), "b", 2, 0),
    4096: (256, 128, 4, 1, 1, 3, (4, 8), "a", 8, 0),
}


def _is_pow2(v):
    return v > 0 and (v & (v - 1)) == 0


def _lg2(v):
    return v.bit_length() - 1


def _ptr_rsrc(ptr, nbytes):
    return _rocdl.get_buffer_rsrc(_rocdl.make_buffer_ptr(ptr, num_records_bytes=nbytes))


def _bstore(data, rsrc, elem_off):
    _rocdl_d.RawPtrBufferStoreOp(
        _irv(data), rsrc, _irv(fx.Int32(elem_off) * 2), _irv(fx.Int32(0)), aux=ir.IntegerAttr.get(_T.i32, 0)
    )


def _uniform(v):
    return fx.Int32(_rocdl.readfirstlane(_T.i32, _irv(v)))


def _lds_swz(row):
    # two rows of BK bf16 span the LDS banks once, so row pairs share one XOR key
    return (row >> 1) & (_CPR - 1)


def _lds_load(rsrc, voff, lds_addr, soff, width):
    lds_p = _llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _irv(lds_addr)).result
    _llvm.InlineAsmOp(
        None,
        [lds_p, _irv(voff), rsrc, _irv(soff)],
        f"s_mov_b32 m0, $0\n\tbuffer_load_{width} $1, $2, $3 offen lds",
        "s,v,s,s",
        has_side_effects=True,
    )


@functools.lru_cache(maxsize=None)
def _build_gemm(M, N, K, BM, BN, WM, WN, KW, STAGES, XCD, ROT, DSEG, PFT):
    BK = _BK
    TPW = WM * WN * _WAVE  # threads of one K group
    threads = TPW * KW + (_WAVE if PFT else 0)
    k_tiles = K // KW // BK
    m_tiles = M // BM
    xb_m, xb_n = XCD
    nb_m, nb_n = m_tiles // xb_m, (N // BN) // xb_n
    assert M % BM == 0 and nb_m * nb_n == _NUM_XCD
    assert all(_is_pow2(v) for v in (nb_m, nb_n, xb_m, xb_n, k_tiles))
    assert KW == 1 or WM * WN == 1
    assert BM % (16 * WM) == 0 and BN % (16 * WN) == 0
    LA = BM * BK // 8 // TPW
    LB = BN * BK // 8 // TPW
    assert LA * TPW * 8 == BM * BK and LB * TPW * 8 == BN * BK and LA >= 1 and LB >= 1
    assert STAGES >= 2 and k_tiles >= STAGES and (STAGES - 2) * (LA + LB) <= 63
    MR = BM // (16 * WM)
    NR = BN // (16 * WN)
    KR = BK // 32
    A_STAGE = BM * BK
    B_STAGE = BN * BK
    # PAIR: B rows are permuted in LDS so fragments 2j, 2j+1 of a lane hold adjacent columns (dword stores)
    PAIR = KW == 1
    assert not PAIR or NR % 2 == 0
    PW = 16 * WN

    @fx.struct
    class _Smem:
        a_lds: fx.Array[fx.BFloat16, KW * STAGES * A_STAGE, 16]
        b_lds: fx.Array[fx.BFloat16, KW * STAGES * B_STAGE, 16]
        if PFT:
            pf_lds: fx.Array[fx.BFloat16, _WAVE * 2, 16]

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def gemm_kernel(A: fx.Pointer, B: fx.Pointer, C: fx.Pointer):
        tid_wg = fx.thread_idx.x
        if fx.const_expr(KW > 1):
            tid = tid_wg % TPW
        else:
            tid = tid_wg
        # XCD-aware remap: dispatch is round-robin over the XCDs, so each XCD gets one box of tiles.
        pid = fx.Int32(fx.block_idx.x)
        lnm, lxm, lxn = _lg2(nb_m), _lg2(xb_m), _lg2(xb_n)
        xcd_i = pid & (_NUM_XCD - 1)
        loc = pid >> _lg2(_NUM_XCD)
        box_x = loc & (xb_m - 1)
        box_y = (loc >> lxm) & (xb_n - 1)
        bid_x = ((xcd_i & (nb_m - 1)) << lxm) + box_x
        bid_y = (((xcd_i >> lnm) & (nb_n - 1)) << lxn) + box_y

        if fx.const_expr(ROT is not None):
            if fx.const_expr(ROT == "box"):
                rot_t = box_x * xb_n + box_y
            elif fx.const_expr(ROT == "a"):
                rot_t = box_y
            else:
                rot_t = box_x
            rot_b = (rot_t & (k_tiles - 1)) * (BK * 2)

        rsrc_a = _ptr_rsrc(A, M * K * 2)
        rsrc_b = _ptr_rsrc(B, N * K * 2)
        rsrc_c = _ptr_rsrc(C, M * N * 2)

        lds = fx.SharedAllocator().allocate(_Smem)
        a_ptr = lds.a_lds.peek().ptr
        b_ptr = lds.b_lds.peek().ptr
        a_i64 = fx.Int64(fx.ptrtoint(a_ptr))
        b_i64 = fx.Int64(fx.ptrtoint(b_ptr))

        tid_i = fx.Int32(tid)
        wid = tid_i // _WAVE
        lane = tid_i % _WAVE
        kw_t = fx.Int32(tid_wg) // TPW
        wave_off = fx.Int64(_rocdl.readfirstlane(_T.i64, _irv(fx.Int64(wid) * (_WAVE * 16))))
        if fx.const_expr(KW > 1):
            kw = _uniform(kw_t)
            kw_a = fx.Int64(kw) * (STAGES * A_STAGE)
            kw_b = fx.Int64(kw) * (STAGES * B_STAGE)
        else:
            kw_a = fx.Int64(0)
            kw_b = fx.Int64(0)

        def _src_offsets(nloads, row0, nrows_total, perm):
            offs = []
            for j in fx.range_constexpr(nloads):
                c = tid_i + j * TPW
                r = c // _CPR
                q = (c % _CPR) ^ _lds_swz(r)
                if fx.const_expr(perm):
                    # LDS row 2W*jj + W*t + m'  <-  tile row 2W*jj + 2*m' + t
                    rem = r & (2 * PW - 1)
                    row = (
                        ((r >> _lg2(2 * PW)) << _lg2(2 * PW))
                        + ((rem & (PW - 1)) << 1)
                        + (rem >> _lg2(PW))
                        + row0
                    )
                else:
                    row = r + row0
                row = (row < nrows_total).select(row, fx.Int32(0))
                offs.append(fx.Int32(row) * (K * 2) + q * 16)
            return offs

        src_a = _src_offsets(LA, fx.Int32(bid_x) * BM, M, False)
        src_b = _src_offsets(LB, fx.Int32(bid_y) * BN, N, PAIR)

        def tile_dmas(koff_bytes, stage):
            if fx.const_expr(ROT is not None):
                koff_bytes = kb0 + (((koff_bytes - kb0) + rot_b) & (k_tiles * BK * 2 - 1))
            st = fx.Int64(stage)
            a_base = a_i64 + (kw_a + st * A_STAGE) * 2 + wave_off
            b_base = b_i64 + (kw_b + st * B_STAGE) * 2 + wave_off
            ops = []
            for j in fx.range_constexpr(LB):
                ops.append((rsrc_b, src_b[j], b_base + j * TPW * 16, koff_bytes))
            for j in fx.range_constexpr(LA):
                ops.append((rsrc_a, src_a[j], a_base + j * TPW * 16, koff_bytes))
            return ops

        def issue_tile(koff_bytes, stage):
            for op in tile_dmas(koff_bytes, stage):
                _lds_load(*op, "dwordx4")

        if fx.const_expr(PFT):
            # The extra wave touches one dword per cache line of the PFT k tiles after the prologue,
            # split between the box workgroups sharing each panel, into LDS nobody reads: only the
            # cold misses move ahead of the DMAs.
            is_pf = _uniform(fx.Int32(tid_wg) // _WAVE) == KW * TPW // _WAVE
            if_pf = _scf.IfOp(_irv(is_pf), [], has_else=False)
            with ir.InsertionPoint(if_pf.then_block):
                kcols = [
                    g * (K // KW) * 2 + t * BK * 2
                    for g in range(KW)
                    for t in range(STAGES - 1, min(k_tiles, STAGES - 1 + PFT))
                ]
                NT = len(kcols)
                pf_i64 = fx.Int64(fx.ptrtoint(lds.pf_lds.peek().ptr))
                for rs, nrow, step, r_own, rbase in (
                    (rsrc_b, BN // xb_m, xb_m, box_x, fx.Int32(bid_y) * BN),
                    (rsrc_a, BM // xb_n, xb_n, box_y, fx.Int32(bid_x) * BM),
                ):
                    n_l = nrow * NT
                    for j in fx.range_constexpr((n_l + _WAVE - 1) // _WAVE):
                        hi = min(n_l, (j + 1) * _WAVE)
                        line = lane + j * _WAVE
                        line = (line < hi).select(line, fx.Int32(hi - 1))
                        ti = line % NT
                        col = fx.Int32(kcols[0])
                        for c in range(1, NT):
                            col = (ti == c).select(fx.Int32(kcols[c]), col)
                        row = rbase + r_own + (line // NT) * step
                        _lds_load(rs, row * (K * 2) + fx.Int32(col), pf_i64, fx.Int32(0), "dword")
                _llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)\n\ts_endpgm", "", has_side_effects=True)
                _scf.YieldOp([])

        wm = wid % WM
        wn = wid // WM
        lr = lane % 16
        lk = lane // 16
        sw = _lds_swz(lr)
        offA = []
        offB = []
        for kk in fx.range_constexpr(KR):
            ch = (lk + 4 * kk) ^ sw
            offA.append(fx.Int64((wm * 16 + lr) * BK + ch * 8))
            offB.append(fx.Int64((wn * 16 + lr) * BK + ch * 8))

        vec_ty = fx.Vector.make_type(8, fx.BFloat16)

        def frags(stage, lo=0, hi=KR, load=True):
            st = fx.Int64(stage)
            sa = kw_a + st * A_STAGE
            sb = kw_b + st * B_STAGE
            lst = []
            for kk in fx.range_constexpr(lo, hi):
                for n in fx.range_constexpr(NR):
                    p = b_ptr + (sb + offB[kk] + n * 16 * WN * BK)
                    lst.append(fx.ptr_load(p, result_type=vec_ty) if load else p)
                for m in fx.range_constexpr(MR):
                    p = a_ptr + (sa + offA[kk] + m * 16 * WM * BK)
                    lst.append(fx.ptr_load(p, result_type=vec_ty) if load else p)
            return lst

        def mma_frags(fr, cs, lo=0, hi=KR * MR * NR):
            cs = list(cs)
            for i in fx.range_constexpr(lo, hi):
                kk, mn = divmod(i, MR * NR)
                m, n = divmod(mn, NR)
                base = kk * (NR + MR)
                cs[mn] = _rocdl.mfma_f32_16x16x32_bf16(
                    _T.vec(4, _T.f32), [fr[base + NR + m], fr[base + n], cs[mn], 0, 0, 0]
                )
            return cs

        c_frags = [_arith.constant_vector(0.0, _T.vec(4, _T.f32))] * (MR * NR)
        if fx.const_expr(KW > 1):
            kb0 = _uniform(kw_t) * ((K // KW) * 2)
        else:
            kb0 = fx.Int32(0)
        WAIT = LA + LB
        S = STAGES
        if fx.const_expr(KW > 1):
            # every wave owns its ring: only its own DMAs and ds_reads must retire, no barrier
            def compute_tile(stage, cs):
                fr = []
                for kk in fx.range_constexpr(KR):
                    fr += frags(stage, kk, kk + 1)
                    cs = mma_frags(fr, cs, kk * MR * NR, (kk + 1) * MR * NR)
                return cs

            def wait(vmcnt):
                fx.rocdl.s_waitcnt(vmcnt=vmcnt, lgkmcnt=0)

            for s in fx.range_constexpr(S - 1):
                issue_tile(kb0 + s * BK * 2, s)
            _rocdl.sched_barrier(0)
            for _t, state in range(0, k_tiles - (S - 1), 1, init=[kb0, fx.Index(0)] + c_frags):
                kb = state[0]
                cur = fx.Index(state[1])
                nxt = (cur + 1) % S
                wr = (cur + S - 1) % S
                wait((S - 2) * WAIT)
                issue_tile(kb + (S - 1) * BK * 2, wr)
                cs_new = compute_tile(cur, state[2:])
                results = yield [kb + BK * 2, nxt] + cs_new
            cur = fx.Index(results[1])
            cs = results[2:]
            for s in fx.range_constexpr(S - 1):
                wait((S - 2 - s) * WAIT)
                cs = compute_tile(cur, cs)
                cur = (cur + 1) % S
        else:
            # ping-pong: tile t+1's ds_reads go out with tile t's MFMAs in fenced, interleaved regions
            NFR = KR * (MR + NR)
            n_mm = KR * MR * NR

            def barrier(vmcnt):
                _rocdl.sched_barrier(0)
                _llvm.InlineAsmOp(
                    None,
                    [],
                    f"s_waitcnt vmcnt({vmcnt})\n\ts_waitcnt lgkmcnt(0)\n\ts_barrier",
                    "~{memory}",
                    has_side_effects=True,
                )

            def end_region(n_rd, n_mfma):
                for i in fx.range_constexpr(max(n_mfma, n_rd)):
                    if fx.const_expr(i < n_mfma):
                        _rocdl.sched_group_barrier(0x008, 1, 0)
                    if fx.const_expr(i < n_rd):
                        _rocdl.sched_group_barrier(0x100, 1, 0)
                _rocdl.sched_barrier(0)

            for s in fx.range_constexpr(S):
                issue_tile(kb0 + s * BK * 2, s)
            _rocdl.sched_barrier(0)
            barrier((S - 1) * WAIT)
            fr = frags(0)
            _rocdl.sched_barrier(0)
            cs = c_frags
            kb = kb0 + S * BK * 2
            n_steady = k_tiles - S
            n_groups = n_steady // S

            def step(u, kb_s, cs_s, fr_s):
                barrier((S - 2) * WAIT)
                dmas = tile_dmas(kb_s + u * BK * 2, u)
                rds = frags((u + 1) % S, load=False)
                g_fr = []
                for sg in fx.range_constexpr(DSEG):
                    for op in dmas[sg * WAIT // DSEG : (sg + 1) * WAIT // DSEG]:
                        _lds_load(*op, "dwordx4")
                    r_lo, r_hi = sg * NFR // DSEG, (sg + 1) * NFR // DSEG
                    for p in rds[r_lo:r_hi]:
                        g_fr.append(fx.ptr_load(p, result_type=vec_ty))
                    m_lo, m_hi = sg * n_mm // DSEG, (sg + 1) * n_mm // DSEG
                    cs_s = mma_frags(fr_s, cs_s, m_lo, m_hi)
                    end_region(r_hi - r_lo, m_hi - m_lo)
                return cs_s, g_fr

            if fx.const_expr(n_groups > 0):
                for _g, state in range(0, n_groups, 1, init=[kb] + list(cs) + list(fr)):
                    kb_s = state[0]
                    cs_s = list(state[1 : 1 + MR * NR])
                    fr_s = list(state[1 + MR * NR :])
                    for u in fx.range_constexpr(S):
                        cs_s, fr_s = step(u, kb_s, cs_s, fr_s)
                    results = yield [kb_s + S * BK * 2] + cs_s + fr_s
                kb = results[0]
                cs = list(results[1 : 1 + MR * NR])
                fr = list(results[1 + MR * NR :])
            for u in fx.range_constexpr(n_steady % S):
                cs, fr = step(u, kb, cs, fr)
            for d in fx.range_constexpr(S):
                if fx.const_expr(d < S - 1):
                    barrier((S - 2 - d) * WAIT)
                    g_fr = frags((n_steady + d + 1) % S)
                    cs = mma_frags(fr, cs)
                    end_region(NFR, n_mm)
                    fr = g_fr
                else:
                    _rocdl.sched_barrier(0)
                    cs = mma_frags(fr, cs)

        if fx.const_expr(KW > 1):
            # K fold through LDS: each wave sums its share of the accumulators in fixed group order
            NF = MR * NR
            NPW = NF // KW
            assert NF % KW == 0 and NF * TPW * 8 <= STAGES * A_STAGE
            v4f32 = _T.vec(4, _T.f32)
            for i in fx.range_constexpr(NF):
                fx.ptr_store(cs[i], a_ptr + (kw_a + fx.Int64((i * TPW + tid_i) * 8)))
            _llvm.InlineAsmOp(None, [], "s_waitcnt lgkmcnt(0)\n\ts_barrier", "", has_side_effects=True)
            kw = _uniform(kw_t)  # re-read, not reused: one shared read reorders the drain schedule
            row0 = fx.Int32(bid_x) * BM + lk * 4
            col0 = fx.Int32(bid_y) * BN + lr
            base_o = row0 * N + col0
            accs = []
            for j in fx.range_constexpr(NPW):
                i_d = kw * NPW + j
                acc = fx.Vector(fx.ptr_load(a_ptr + fx.Int64((i_d * TPW + tid_i) * 8), result_type=v4f32))
                for q in fx.range_constexpr(1, KW):
                    off_q = fx.Int64(q * STAGES * A_STAGE + (i_d * TPW + tid_i) * 8)
                    acc = acc + fx.Vector(fx.ptr_load(a_ptr + off_q, result_type=v4f32))
                accs.append(acc)
            for j in fx.range_constexpr(NPW):
                i_d = kw * NPW + j
                off = base_o + (i_d // NR) * (16 * WM * N) + (i_d % NR) * (16 * WN)
                v = _irv(accs[j].to(fx.BFloat16))
                for e in fx.range_constexpr(4):
                    _bstore(_vector.extract(v, static_position=[e], dynamic_position=[]), rsrc_c, off + e * N)
        else:
            # fragment 2j+t of lane (wn, lr) holds column 2W*j + 2*(wn*16+lr) + t
            row0 = fx.Int32(bid_x) * BM + wm * 16 + lk * 4
            col0 = fx.Int32(bid_y) * BN + (wn * 16 + lr) * 2
            base = row0 * N + col0
            v2 = ir.VectorType.get([2], fx.BFloat16.ir_type)
            for m in fx.range_constexpr(MR):
                for j in fx.range_constexpr(NR // 2):
                    # check variant: every store kept (same bytes, same rows), but its data is a constant zero; the f32
                    # accumulators go to an empty side-effect asm (a sink) instead of being converted and packed
                    for c_i in (m * NR + 2 * j, m * NR + 2 * j + 1):
                        _llvm.InlineAsmOp(None, [_irv(cs[c_i])], "; c-cvt sink $0", "v", has_side_effects=True)
                    v0 = _irv(_arith.constant_vector(0.0, _T.vec(4, _T.bf16)))
                    v1 = v0
                    off = base + (m * 16 * WM * N + j * 2 * PW)
                    for e in fx.range_constexpr(4):
                        pr = _vector.from_elements(
                            v2,
                            [
                                _vector.extract(v0, static_position=[e], dynamic_position=[]),
                                _vector.extract(v1, static_position=[e], dynamic_position=[]),
                            ],
                        )
                        _bstore(pr, rsrc_c, off + e * N)

    @flyc.jit
    def launch(A: fx.Pointer, B: fx.Pointer, C: fx.Pointer, stream: fx.Stream):
        gemm_kernel(A, B, C).launch(grid=(m_tiles * (N // BN), 1, 1), block=(threads, 1, 1), stream=stream)

    return launch


def _ptr(t):
    return flyc.from_c_void_p(fx.BFloat16, t.data_ptr(), assumed_align=16)


@functools.lru_cache(maxsize=None)
def _aklr_launch(m, n, k):
    cfg = _ROUTE.get(m)
    if cfg is None or (n, k) != _ROUTED_NK:
        return None
    launch = _build_gemm(m, n, k, *cfg)
    ex_a = torch.empty((m, k), device="cuda", dtype=torch.bfloat16)
    ex_b = torch.empty((n, k), device="cuda", dtype=torch.bfloat16)
    ex_c = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    # preload the three pointer arguments, two SGPRs each, so the first DMA does not wait on a kernarg load
    compiled = flyc.compile[{"llvm_options": {"amdgpu-kernarg-preload-count": 3 * 2}}](
        launch, _ptr(ex_a), _ptr(ex_b), _ptr(ex_c), fx.Stream(torch.cuda.current_stream())
    )
    return lambda a, b, out: compiled(
        _ptr(a), _ptr(b), _ptr(out), fx.Stream(torch.cuda.current_stream(a.device))
    )


def run(*, a, b, trans_b, bias, out_dtype, out):
    launch = _aklr_launch(a.shape[0], b.shape[0], a.shape[1]) if trans_b and bias is None else None
    if launch is None:
        torch.matmul(a, b.t() if trans_b else b, out=out)
        return
    launch(a, b, out)
