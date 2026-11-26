"""bf16 GEMM out = a @ b.T in one launch: each workgroup owns an output tile, its waves split K and stream
their slices through private direct-to-LDS DMA rings into MFMAs, and the fp32 wave partials are folded
through LDS in a fixed order and rounded once, so the result is bitwise deterministic."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly as _fly
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import scf as _scf
from flydsl.expr import arith as _arith
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T as _T
from flydsl.expr.typing import as_ir_value as _irv

# m bucket -> _build_gemm's arguments BM to PRO. CA, CB, CW and REV stagger the K-tile walk so the
# workgroups and waves sharing a panel do not fetch the same K tile at once; SCHED is the bucket's LLVM
# machine-scheduler strategy and PRO a bit set of prologue and epilogue options (see _build_gemm).
_CONFIGS = {
    256: (8, 16, 128, 8, 2, (8, 4), 2, 2, False, 0, False, "iterative-ilp", True, False, 55),
    512: (16, 16, 128, 8, 2, (8, 4), 1, 2, False, 0, True, "max-ilp", True, True, 54),
    1024: (32, 16, 128, 4, 3, (4, 8), 3, 1, True, 1, False, "iterative-ilp", True, False, 63),
    2048: (32, 32, 128, 3, 3, (8, 4), 6, 1, True, 0, True, "iterative-ilp", False, False, 15),
}
_NUM_XCD = 8


def _pick_config(m: int):
    for key in sorted(_CONFIGS):
        if m <= key:
            return _CONFIGS[key]
    return _CONFIGS[max(_CONFIGS)]


def _make_rsrc(t, nbytes=0xFFFFFFFF, byte_off=None):
    """Raw buffer resource descriptor over a kernel tensor argument (``nbytes`` records),
    optionally based ``byte_off`` bytes past the tensor's start."""
    from flydsl._mlir.dialects import arith as _std_arith
    from flydsl._mlir.dialects import rocdl as _rocdl_d

    base = _fly.extract_aligned_pointer_as_index(ir.Type.parse("!llvm.ptr"), _irv(t))
    i32 = ir.IntegerType.get_signless(32)
    i16 = ir.IntegerType.get_signless(16)
    i64 = ir.IntegerType.get_signless(64)
    if byte_off is not None:
        bi = _llvm.PtrToIntOp(i64, base).result
        bi = _std_arith.AddIOp(bi, _irv(byte_off)).result
        base = _llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), bi).result
    flags = _std_arith.ConstantOp(i32, ir.IntegerAttr.get(i32, (7 << 12) | (4 << 15))).result
    stride = _std_arith.ConstantOp(i16, ir.IntegerAttr.get(i16, 0)).result
    nrec = _std_arith.ConstantOp(i64, ir.IntegerAttr.get(i64, nbytes)).result
    return _rocdl_d.MakeBufferRsrcOp(ir.Type.parse("!llvm.ptr<8>"), base, stride, nrec, flags).result


def _pow2(x):
    return x > 0 and (x & (x - 1)) == 0


def _log2(x):
    return x.bit_length() - 1


def _lds_swz(row, chunks_per_row):
    """XOR key for the 16-byte chunk index of LDS row `row` (shared by the DMA
    producer and the ds_read consumer)."""
    if chunks_per_row == 8:
        return (row >> 1) & 7
    if chunks_per_row in (16, 32):
        return row & 15
    raise NotImplementedError(chunks_per_row)


def _tree_sum(parts):
    """Fixed pairwise sum ((p0+p1)+(p2+p3))+..., odd tail carried up unchanged."""
    while len(parts) > 1:
        nxt = [_arith.addf(parts[j], parts[j + 1]) for j in range(0, len(parts) - 1, 2)]
        if len(parts) % 2:
            nxt.append(parts[-1])
        parts = nxt
    return parts[0]


def _check_closed_form(nloads, K, CPR, TPW):
    """The closed-form DMA source offsets equal the general ones for every lane."""
    for tid in range(TPW):
        t16 = tid >> 4
        q16 = ((tid & 15) ^ t16) * 16
        for j in range(nloads):
            c = tid + j * TPW
            r, p = c // CPR, c % CPR
            general = r * (K * 2) + (p ^ _lds_swz(r, CPR)) * 16
            closed = t16 * (K * 2) + (q16 ^ (64 * (j & 3))) + (j & 3) * 4 * (K * 2) + (j >> 2) * 16 * (K * 2)
            assert general == closed, (tid, j)


@functools.lru_cache(maxsize=None)
def _build_gemm(
    M,
    N,
    K,
    BM,
    BN,
    BK,
    KW,
    STAGES,
    XCD,
    CA=0,
    CB=0,
    UNROLL=False,
    CW=0,
    REV=False,
    SCHED=None,
    UROT=False,
    KEEP0=False,
    PRO=0,
):
    """PRO bits: 1 closed-form DMA offsets, 2 fragment setup after the prologue DMAs, 4 prologue K offsets
    without a remainder, 8 fold spread over the waves, 16 raised wave priority while issuing DMA, 32 fold as
    a pairwise tree. UNROLL unrolls the K loop and UROT takes the K rotation remainder unsigned."""
    TPW = 64
    threads = TPW * KW
    k_tiles = (K // KW) // BK
    m_tiles = (M + BM - 1) // BM
    n_tiles = N // BN
    assert N % BN == 0 and K % (KW * BK) == 0

    CPR = BK // 8
    LA = BM * BK // 8 // TPW
    LB = BN * BK // 8 // TPW
    assert LA * TPW * 8 == BM * BK and LB * TPW * 8 == BN * BK
    assert STAGES >= 2 and k_tiles >= STAGES
    assert KW * STAGES * (BM + BN) * BK * 2 <= 160 * 1024
    MR = max(1, BM // 16)
    NR = BN // 16
    assert BM == 8 or BM % 16 == 0
    KR = BK // 32
    A_STAGE = BM * BK
    B_STAGE = BN * BK

    if XCD is not None:
        xb_m, xb_n = XCD
        if not (
            m_tiles % xb_m == 0 and n_tiles % xb_n == 0 and (m_tiles // xb_m) * (n_tiles // xb_n) == _NUM_XCD
        ):
            XCD = None

    @fx.struct
    class _Smem:
        a_lds: fx.Array[fx.BFloat16, KW * STAGES * A_STAGE, 16]
        b_lds: fx.Array[fx.BFloat16, KW * STAGES * B_STAGE, 16]

    @flyc.kernel
    def gemm_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, tiled_mma: fx.TiledMma):
        tid_wg = fx.thread_idx.x
        tid = tid_wg % TPW
        if fx.const_expr(XCD is not None):
            xb_m, xb_n = XCD
            nb_m = m_tiles // xb_m
            pid = fx.Int32(fx.block_idx.x)
            if fx.const_expr(_pow2(nb_m) and _pow2(xb_m)):
                xcd_i = pid & (_NUM_XCD - 1)
                loc = pid >> _log2(_NUM_XCD)
                bid_x = ((xcd_i & (nb_m - 1)) << _log2(xb_m)) + (loc & (xb_m - 1))
                bid_y = (xcd_i >> _log2(nb_m)) * xb_n + (loc >> _log2(xb_m))
            else:
                xcd_i = pid % _NUM_XCD
                loc = pid // _NUM_XCD
                bid_x = (xcd_i % nb_m) * xb_m + loc % xb_m
                bid_y = (xcd_i // nb_m) * xb_n + loc // xb_m
        else:
            pid = fx.Int32(fx.block_idx.x)
            bid_x = pid % m_tiles
            bid_y = pid // m_tiles

        # whole tiles: the tile's first row goes into the descriptor base, so lane offsets skip the workgroup
        RB = M % BM == 0
        if fx.const_expr(RB):
            rsrc_a = _make_rsrc(A, byte_off=fx.Int64(bid_x) * (BM * K * 2))
            rsrc_b = _make_rsrc(B, byte_off=fx.Int64(bid_y) * (BN * K * 2))
        else:
            rsrc_a = _make_rsrc(A)
            rsrc_b = _make_rsrc(B)
        rsrc_c = _make_rsrc(C, M * N * 2)

        lds = fx.SharedAllocator().allocate(_Smem)
        a_ptr = lds.a_lds.peek().ptr
        b_ptr = lds.b_lds.peek().ptr
        a_i64 = fx.Int64(fx.ptrtoint(a_ptr))
        b_i64 = fx.Int64(fx.ptrtoint(b_ptr))

        tid_i = fx.Int32(tid)
        lane = tid_i % 64
        kw = fx.Int32(tid_wg) // TPW
        kw_u = _rocdl.readfirstlane(_T.i32, _irv(kw))
        kw_a = fx.Int64(_arith.index_cast(_T.i64, fx.Index(fx.Int32(kw_u)) * fx.Index(STAGES * A_STAGE)))
        kw_b = fx.Int64(_arith.index_cast(_T.i64, fx.Index(fx.Int32(kw_u)) * fx.Index(STAGES * B_STAGE)))

        def _src_offsets(nloads, row0, nrows_total):
            offs = []
            for j in fx.range_constexpr(nloads):
                c = tid_i + j * TPW
                r = c // CPR
                p = c % CPR
                q = p ^ _lds_swz(r, CPR)
                if fx.const_expr(row0 is None):
                    offs.append(r * (K * 2) + q * 16)
                else:
                    row = r + row0
                    row = _arith.select(row < nrows_total, row, fx.Int32(0))
                    offs.append(fx.Int32(row) * (K * 2) + q * 16)
            return offs

        CF = RB and CPR == 16 and bool(PRO & 1)
        if fx.const_expr(CF):
            # closed form of _src_offsets for this chunk count, checked against it at trace time
            NL = max(LA, LB)
            _check_closed_form(NL, K, CPR, TPW)
            t16 = tid_i >> 4
            q0 = (tid_i & 15) ^ t16
            rowpart = t16 * (K * 2)
            q16 = q0 * 16
            wc = [rowpart + (q16 ^ (64 * c)) + c * 4 * (K * 2) for c in range(min(4, NL))]
            src_all = [wc[j & 3] if j < 4 else wc[j & 3] + (j >> 2) * 16 * (K * 2) for j in range(NL)]
            src_a = src_all[:LA]
            src_b = src_all[:LB]
        elif fx.const_expr(RB):
            src_a = _src_offsets(LA, None, M)
            src_b = _src_offsets(LB, None, N)
        else:
            src_a = _src_offsets(LA, fx.Int32(bid_x) * BM, M)
            src_b = _src_offsets(LB, fx.Int32(bid_y) * BN, N)

        def _dma(rsrc, voff, lds_addr_i64, koff_bytes):
            lds_p = _llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _irv(lds_addr_i64)).result
            _llvm.InlineAsmOp(
                None,
                [lds_p, _irv(voff), rsrc, _irv(koff_bytes)],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen lds",
                "s,v,s,s",
                has_side_effects=True,
            )

        def _prio(v):
            if fx.const_expr(PRO & 16):
                _llvm.InlineAsmOp(None, [], f"s_setprio {v}", "", has_side_effects=True)

        def issue_tile(koff_bytes, stage):
            _prio(3)
            _issue_tile(koff_bytes, stage)
            _prio(0)

        def _issue_tile(koff_bytes, stage):
            st = fx.Int64(stage)
            a_base = a_i64 + (kw_a + st * A_STAGE) * 2
            b_base = b_i64 + (kw_b + st * B_STAGE) * 2
            for j in fx.range_constexpr(LB):
                _dma(rsrc_b, src_b[j], b_base + j * TPW * 16, koff_bytes)
            for j in fx.range_constexpr(LA):
                _dma(rsrc_a, src_a[j], a_base + j * TPW * 16, koff_bytes)

        def wait_own(vmcnt):
            # each wave owns its ring: wait only for its own DMA and its own reads of the stage to refill
            _llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({vmcnt})\n\ts_waitcnt lgkmcnt(0)",
                "",
                has_side_effects=True,
            )

        vec_ty = fx.Vector.make_type(8, fx.BFloat16)

        def compute_tile(stage, cs):
            st = fx.Int64(stage)
            sa = kw_a + st * A_STAGE
            sb = kw_b + st * B_STAGE
            cs = list(cs)
            for kk in fx.range_constexpr(KR):
                bf = []
                for n in fx.range_constexpr(NR):
                    bf.append(fx.ptr_load(b_ptr + (sb + offB[kk] + n * 16 * BK), result_type=vec_ty))
                af = []
                for m in fx.range_constexpr(MR):
                    af.append(fx.ptr_load(a_ptr + (sa + offA[kk] + m * 16 * BK), result_type=vec_ty))
                for m in fx.range_constexpr(MR):
                    for n in fx.range_constexpr(NR):
                        # operands swapped so each lane accumulates consecutive C columns of one row
                        cs[m * NR + n] = _rocdl.mfma_f32_16x16x32_bf16(
                            _T.vec(4, _T.f32), [bf[n], af[m], cs[m * NR + n], 0, 0, 0]
                        )
            return cs

        kb0 = fx.Int32(kw_u) * ((K // KW) * 2)
        WAIT = LA + LB
        ROT = bool(CA or CB)
        if fx.const_expr(ROT):
            if fx.const_expr(UROT):
                # the rotation seed is non-negative: unsigned remainder
                from flydsl._mlir.dialects import arith as _std_arith

                rot = fx.Int32(
                    _std_arith.RemUIOp(
                        _irv(fx.Int32(bid_y) * CA + fx.Int32(bid_x) * CB), _irv(fx.Int32(k_tiles))
                    ).result
                )
            else:
                rot = (fx.Int32(bid_y) * CA + fx.Int32(bid_x) * CB) % k_tiles
            if fx.const_expr(CW > 0):
                rot = rot + fx.Int32(kw_u) * CW

            if fx.const_expr(REV):
                rev = fx.Int32(bid_y) & 1

                def koff(t):
                    tt = fx.Int32(t)
                    te = tt + rev * (k_tiles - 1 - tt - tt)
                    return kb0 + ((te + rot) % k_tiles) * (BK * 2)
            else:

                def koff(t):
                    return kb0 + ((fx.Int32(t) + rot) % k_tiles) * (BK * 2)
        else:

            def koff(t):
                return kb0 + fx.Int32(t) * (BK * 2)

        def frag_setup():
            lr = lane % 16
            lk = lane // 16
            sw = _lds_swz(lr, CPR)
            offA = []
            offB = []
            # A rows beyond BM (BM == 8) read duplicated real rows; they are never stored
            ra = lr % BM if BM < 16 else lr
            swa = _lds_swz(ra, CPR)
            for kk in fx.range_constexpr(KR):
                offA.append(fx.Int64(ra * BK + ((lk + 4 * kk) ^ swa) * 8))
                offB.append(fx.Int64(lr * BK + ((lk + 4 * kk) ^ sw) * 8))

            acc0 = _arith.constant_vector(0.0, _T.vec(4, _T.f32))
            c_frags = [acc0] * (MR * NR)
            return lr, lk, offA, offB, c_frags

        if fx.const_expr(not (PRO & 2)):
            lr, lk, offA, offB, c_frags = frag_setup()

        if fx.const_expr(ROT and (PRO & 4)):
            # prologue tiles keep te + rot below 2 * k_tiles: the remainder is one conditional subtract
            te_max = (k_tiles - 1) if REV else (STAGES - 2)
            assert te_max + (k_tiles - 1) + (KW - 1) * CW < 2 * k_tiles

            def koff_pro(t):
                if fx.const_expr(REV):
                    v = fx.Int32(t) + rev * (k_tiles - 1 - 2 * t) + rot
                else:
                    v = rot + t
                v = _arith.select(v >= k_tiles, v - k_tiles, v)
                return kb0 + fx.Int32(v) * (BK * 2)
        else:
            koff_pro = koff

        for s in fx.range_constexpr(STAGES - 1):
            issue_tile(koff_pro(s), s)
        _rocdl.sched_barrier(0)

        if fx.const_expr(PRO & 2):
            lr, lk, offA, offB, c_frags = frag_setup()

        if fx.const_expr(UNROLL):
            cs = c_frags
            for t in fx.range_constexpr(k_tiles - (STAGES - 1)):
                wait_own((STAGES - 2) * WAIT)
                issue_tile(koff(t + (STAGES - 1)), (t + STAGES - 1) % STAGES)
                cs = compute_tile(t % STAGES, cs)
            cur = (k_tiles - (STAGES - 1)) % STAGES
        else:
            init_state = [fx.Int32(0), _arith.constant(0, index=True)] + c_frags
            for _t, state in range(0, k_tiles - (STAGES - 1), 1, init=init_state):
                kb = fx.Int32(state[0])
                cur = fx.Index(state[1])
                cs = state[2:]
                nxt = (cur + 1) % STAGES
                wr = (cur + STAGES - 1) % STAGES
                wait_own((STAGES - 2) * WAIT)
                issue_tile(koff(kb + (STAGES - 1)), wr)
                cs_new = compute_tile(cur, cs)
                results = yield [kb + 1, nxt] + cs_new
            cur = fx.Index(results[1])
            cs = results[2:]
        for s in fx.range_constexpr(STAGES - 1):
            wait_own((STAGES - 2 - s) * WAIT)
            cs = compute_tile(cur, cs)
            cur = (cur + 1) % STAGES

        NF = MR * NR
        v4f32 = _T.vec(4, _T.f32)
        assert NF * TPW * 8 <= STAGES * A_STAGE
        if fx.const_expr(KEEP0):
            # wave 0 keeps its partial in registers; the others publish theirs
            not_w0 = _arith.cmpi(_arith.CmpIPredicate.ne, _irv(fx.Int32(kw_u)), _irv(fx.Int32(0)))
            if_st = _scf.IfOp(_irv(not_w0), [], has_else=False)
            with ir.InsertionPoint(if_st.then_block):
                for i in fx.range_constexpr(NF):
                    fx.ptr_store(cs[i], a_ptr + (kw_a + fx.Int64((i * TPW + tid_i) * 8)))
                _scf.YieldOp([])
        else:
            for i in fx.range_constexpr(NF):
                fx.ptr_store(cs[i], a_ptr + (kw_a + fx.Int64((i * TPW + tid_i) * 8)))
        _llvm.InlineAsmOp(None, [], "s_waitcnt lgkmcnt(0)\n\ts_barrier", "", has_side_effects=True)
        row_l = fx.Int32(bid_x) * BM + lr
        col_l = fx.Int32(bid_y) * BN + lk * 4

        def fold_store(i):
            if fx.const_expr(KEEP0):
                acc = cs[i]
            else:
                acc = fx.ptr_load(a_ptr + fx.Int64((i * TPW + tid_i) * 8), result_type=v4f32)
            if fx.const_expr(PRO & 32):
                parts = [acc] + [
                    fx.ptr_load(
                        a_ptr + fx.Int64(q * STAGES * A_STAGE + (i * TPW + tid_i) * 8), result_type=v4f32
                    )
                    for q in range(1, KW)
                ]
                acc = _tree_sum(parts)
            else:
                for q in fx.range_constexpr(1, KW):
                    acc = _arith.addf(
                        acc,
                        fx.ptr_load(
                            a_ptr + fx.Int64(q * STAGES * A_STAGE + (i * TPW + tid_i) * 8), result_type=v4f32
                        ),
                    )
            m = i // NR
            n = i % NR
            row = row_l + m * 16
            ok = row < M
            if fx.const_expr(BM < 16):
                ok = ok & (lr < BM)
            # rows that must not be written go past the end of C (dropped)
            row = _arith.select(ok, row, fx.Int32(M))
            outv = _arith.trunc_f(_T.vec(4, _T.bf16), _irv(acc))
            _rocdl.raw_ptr_buffer_store(
                outv, rsrc_c, _irv((fx.Int32(row) * N + col_l + n * 16) * 2), _irv(fx.Int32(0))
            )

        # PFOLD: wave i % KW folds and stores fragment i, still summing in wave order
        PFOLD = bool(PRO & 8) and NF >= 2 and not KEEP0
        for w in fx.range_constexpr(KW if PFOLD else 1):
            mine = [i for i in range(NF) if (i % KW == w or not PFOLD)]
            if fx.const_expr(len(mine) > 0):
                is_w = _arith.cmpi(_arith.CmpIPredicate.eq, _irv(fx.Int32(kw_u)), _irv(fx.Int32(w)))
                if_w = _scf.IfOp(_irv(is_w), [], has_else=False)
                with ir.InsertionPoint(if_w.then_block):
                    for i in mine:
                        fold_store(i)
                    _scf.YieldOp([])

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):  # noqa: B008
        tiled_mma = fx.make_tiled_mma(
            fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16)),
            fx.make_layout((1, 1, 1), (1, 1, 0)),
        )
        gemm_kernel(A, B, C, tiled_mma).launch(
            grid=(m_tiles * n_tiles, 1, 1), block=(threads, 1, 1), stream=stream
        )

    # preload the leading kernel arguments into SGPRs so the prologue's first s_load does not miss a cold
    # cache; FlyDSL takes these LLVM options, like the scheduler strategy, only through compile hints
    llvm_opts = {"amdgpu-kernarg-preload-count": 16}
    if SCHED is not None:
        llvm_opts["amdgpu-sched-strategy"] = SCHED
    launch.compile_hints = {**launch.compile_hints, "llvm_options": llvm_opts}
    return launch


@functools.cache
def _launcher(m: int, n: int, k: int):
    return _build_gemm(m, n, k, *_pick_config(m))


def run(*, a, b, trans_b, bias, out_dtype, out):
    """out = a @ b.T for bf16 a (m, k) and b (n, k)."""
    gemm = _launcher(a.shape[0], b.shape[0], a.shape[1])
    # static-layout tensors lower to bare pointers, so all three fit the kernarg preload (a dynamic layout
    # struct after A would stop the preload and leave B behind a cold s_load)
    gemm(
        flyc.from_torch_tensor(a, assumed_align=16),
        flyc.from_torch_tensor(b, assumed_align=16),
        flyc.from_torch_tensor(out, assumed_align=16),
        stream=fx.Stream(torch.cuda.current_stream(a.device)),
    )


# check variant: the delivered configurations with UNROLL (argument 9) flipped in every bucket
_CONFIGS = {b: c[:8] + (not c[8],) + c[9:] for b, c in _CONFIGS.items()}
