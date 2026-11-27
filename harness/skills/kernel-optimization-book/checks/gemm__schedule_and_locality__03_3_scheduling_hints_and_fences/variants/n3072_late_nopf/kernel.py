"""FlyDSL bf16 GEMM out = a @ b^T for fixed n = _N, k = _K, adapted from aiter's FlyDSL
hgemm: one launch per call, no split-K, so every output is one fixed-order sum."""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 3072
_K = 512
_LDS_BYTES = 163840  # per CU
_XCDS = 8  # the hardware deals workgroup i to XCD i % _XCDS
_TM = 256
_TN = 256
_BK = 64
_WM = 2  # waves along M
_WN = 4  # waves along N
_GROUP_M = 2  # M tiles per group of the grouped tile order
_C_STORE_AUX = 2  # buffer-store cache bits: non-temporal
# Estimated cost of a TM_T-row tail item in full _TM-row tiles; keys are the TM_T tried.
_TAIL_COST = types.MappingProxyType({128: 0.68, 64: 0.8})
_TAIL_MIN_GAIN = 0.01
_TAIL_MAX_PANELS = 64  # most head panels the plan hands over to tail items
# Odd workgroups of each XCD (pid // _XCDS odd) sleep _STAGGER times before their first
# fill, so the two halves of an XCD reach their C epilogues out of phase; only shapes up
# to _STAGGER_MAX_M gain from it.
_STAGGER = 3
_STAGGER_MAX_M = 200_000
LATE = True  # variant: barrier after the last group, no prefetch


def _gep(base_ptr, byte_offset):
    """i8 GEP of base_ptr by a static int or a dynamic i64 byte offset."""
    if isinstance(byte_offset, int):
        return llvm.GEPOp(base_ptr.type, base_ptr, [], [byte_offset], T.i8, None).result
    dyn = [arith.unwrap(byte_offset)]
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, [-(2**31)], T.i8, None).result


def _asm(text):
    llvm.InlineAsmOp(None, [], text, "", has_side_effects=True)


def _plan(m, G):
    """(P, TM_T): P whole _TM-row panels run in persistent rounds, the rest as TM_T-row
    tail items that go first to the WGs with fewest head tiles (TM_T == 0: no tail)."""
    n_blocks = _N // _TN
    mb = (m + _TM - 1) // _TM
    total = mb * n_blocks
    best = (-(-total // G), mb, 0)
    for tm_t, cost in _TAIL_COST.items():
        for p in range(mb - 1, max(0, mb - _TAIL_MAX_PANELS), -1):
            h = p * n_blocks
            if h < G:
                break
            items = -(-(m - p * _TM) // tm_t) * n_blocks
            extra = h % G
            # WG pid: h // G + (pid < extra) head tiles; tail t goes to (extra + t) % G.
            span = 0.0
            for q in range(G):
                pid = (extra + q) % G
                load = (
                    h // G + (1 if pid < extra else 0) + cost * len(range(q, items, G))
                )
                span = max(span, load)
            if span < best[0] * (1 - _TAIL_MIN_GAIN):
                best = (span, p, tm_t)
    return best[1], best[2]


def _pf_group(c, pairs, reads, seq, mma):
    """One MFMA group, with read t issued after MFMA t; returns the fragments read."""
    out = []
    for t, (ci, af, bf) in enumerate(pairs):
        c[ci] = mma(af, bf, c[ci])
        seq.append(("m", 1))
        if t < len(reads):
            out.append(reads[t]())
            seq.append(("d", 1))
    for t in range(len(pairs), len(reads)):
        out.append(reads[t]())
        seq.append(("d", 1))
    return out


def _emit_hints(seq):
    """Scheduling-group hints in program order, merging runs of the same kind."""
    merged = []
    for kind, cnt in seq:
        if merged and merged[-1][0] == kind:
            merged[-1] = (kind, merged[-1][1] + cnt)
        else:
            merged.append((kind, cnt))
    for kind, cnt in merged:
        if kind == "m":
            rocdl.sched_mfma(cnt)
        elif kind == "d":
            rocdl.sched_dsrd(cnt)
        else:
            rocdl.sched_vmem(cnt)


@functools.cache
def _launcher(m):
    n_cu = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    mb = (m + _TM - 1) // _TM
    G = max(_XCDS, min(n_cu, mb * (_N // _TN)) // _XCDS * _XCDS)
    P, tm_t = _plan(m, G)
    return _build(m, G, P, tm_t, _STAGGER if m <= _STAGGER_MAX_M else 0)


def _ptr_rsrc_t(tensor, num_records_bytes):
    buf = rocdl.make_buffer_tensor(
        tensor, max_size=False, num_records_bytes=num_records_bytes
    )
    return arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _swizzle_xor16(row, col_in_bytes, k_blocks16):
    return col_in_bytes ^ ((row % k_blocks16) * 16)


def _build(m_static, G, P, TM_T, STAGGER):
    """_TM x _TN tiles, 2 LDS stages of _BK. G persistent workgroups walk head tiles
    pid, pid + G, ... of the first P panels, then TM_T-row tail items, with no barrier
    between items: each K-block's barrier sits mid-block and C is staged per wave."""
    n, k = _N, _K
    N_BLOCKS = n // _TN
    TOTAL = P * N_BLOCKS
    assert TOTAL >= G
    T_ITEMS = (m_static - P * _TM + TM_T - 1) // TM_T * N_BLOCKS if TM_T else 0
    # Head WGs pid >= T_EXTRA run one head tile fewer and take tail items first.
    T_EXTRA = TOTAL % G
    KB = k // _BK
    DMA_BYTES = 16
    WARP_SIZE = 64
    THREADS = _WM * _WN * WARP_SIZE
    WARP_N = _TN // _WN
    NS = WARP_N // 16
    N_HALF = NS // 2
    VEC = 8
    X_THREADS = _BK // VEC
    B_DMA = _TN * _BK // VEC // THREADS
    assert B_DMA == 4
    STAGE_A = _TM * _BK
    STAGE_B = _TN * _BK
    AS_ELEMS = 2 * STAGE_A
    BS_ELEMS = 2 * STAGE_B
    C_ROWS = 32  # rows per epilogue pass
    C_WAVE = C_ROWS * WARP_N
    C_ELEMS = _WM * _WN * C_WAVE
    LDS_ELEMS = AS_ELEMS + BS_ELEMS + C_ELEMS
    assert LDS_ELEMS * 2 <= _LDS_BYTES
    KB16 = _BK * 2 // 16
    MFMA_K = 32
    K_STEPS = _BK // MFMA_K
    C_CHUNKS = WARP_N * 2 // 16  # 16 B chunks per C row of a wave
    C_RD = C_ROWS * C_CHUNKS // WARP_SIZE  # ds_read_b128 per lane per pass
    C_RD_ROWS = WARP_SIZE // C_CHUNKS

    LdsArray = fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n3072_k512_tiled(
        C: fx.Tensor,
        A: fx.Tensor,
        B: fx.Tensor,
    ):
        acc_init = fx.Vector.filled(4, 0.0, fx.Float32)
        a_rsrc = _ptr_rsrc_t(A, m_static * k * 2)
        b_rsrc = _ptr_rsrc_t(B, n * k * 2)
        c_rsrc = _ptr_rsrc_t(C, m_static * n * 2)
        a_lds_ptr = fx.SharedAllocator().allocate(LdsArray).peek().ptr
        b_lds_ptr = a_lds_ptr + AS_ELEMS
        c_lds_ptr = a_lds_ptr + (AS_ELEMS + BS_ELEMS)

        tid = fx.thread_idx.x
        wid = tid // WARP_SIZE
        w_tid = tid % WARP_SIZE
        pid = fx.block_idx.x

        def tile_mn(w):
            # Each XCD walks its own contiguous run of tiles, _GROUP_M m-blocks at once.
            xcd = w % _XCDS
            lin = xcd * (TOTAL // _XCDS) + w // _XCDS
            if const_expr(TOTAL % _XCDS):
                lin = lin + fx.min(fx.Int32(xcd), fx.Int32(TOTAL % _XCDS))
            grp = lin // (_GROUP_M * N_BLOCKS)
            first_m = grp * _GROUP_M
            gsize = fx.min(fx.Int32(P - first_m), fx.Int32(_GROUP_M))
            inner = lin % (_GROUP_M * N_BLOCKS)
            bm = first_m + inner % gsize
            bn = inner // gsize
            return fx.Index(bm * _TM), fx.Index(bn * _TN)

        def mma(a_frag, b_frag, c_frag):
            # B first: the result is C^T, so a lane holds 4 consecutive columns.
            return rocdl.mfma_f32_16x16x32_bf16(
                T.vec(4, T.f32), [b_frag, a_frag, c_frag, 0, 0, 0]
            )

        def buffer_load_lds_inline(rsrc, lds_ptr, global_offset):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, global_offset, rsrc],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen sc0 lds",
                "s,v,s",
                has_side_effects=True,
            )

        warp_offset = rocdl.readfirstlane(
            T.i64,
            fx.Int64(fx.Index(wid) * (WARP_SIZE * DMA_BYTES)).ir_value(),
        )

        def dma(is_a, ii, row_off, k_off, stage, lds_ptr):
            gt = THREADS * ii + tid
            r = gt // X_THREADS
            cb = _swizzle_xor16(r, gt % X_THREADS * VEC * 2, KB16)
            row = row_off + fx.Index(r)
            if const_expr(is_a):
                row = (row < m_static).select(row, fx.Index(0))
            goff = fx.Int32((row * k + fx.Index(k_off + cb // 2)) * 2).ir_value()
            if const_expr(lds_ptr is None):
                base = (
                    a_lds_ptr + stage * STAGE_A if is_a else b_lds_ptr + stage * STAGE_B
                )
                lds_ptr = _gep(fx.to_llvm_ptr(base), warp_offset)
            else:
                lds_ptr = _gep(lds_ptr, THREADS * DMA_BYTES)
            buffer_load_lds_inline(a_rsrc if is_a else b_rsrc, lds_ptr, goff)
            return lds_ptr

        def make_run_tile(TMX):
            """Work-item body for a TMX x _TN tile, TMX rows split over _WM waves."""
            WARP_M = TMX // _WM
            MS = WARP_M // 16
            M_HALF = MS // 2
            A_DMA = TMX * _BK // VEC // THREADS
            C_PASSES = WARP_M // C_ROWS
            assert M_HALF >= 1 and A_DMA >= 1 and C_PASSES >= 1
            # DMA slots past the K-block's barrier: before group 3, after 3, after 4.
            a_slots = [
                tuple(("a", i) for i in range(j, min(j + 2, A_DMA)))
                for j in range(0, A_DMA, 2)
            ]
            SLOTS = (
                (("b", 0), ("b", 1)),
                (("b", 2), ("b", 3)) + a_slots[0],
                a_slots[1] if len(a_slots) > 1 else (),
            )

            def fill(m_off, n_off, k_off, stage):
                p = None
                for i in range_constexpr(B_DMA):
                    p = dma(False, i, n_off, k_off, stage, p)
                p = None
                for i in range_constexpr(A_DMA):
                    p = dma(True, i, m_off, k_off, stage, p)

            warp_m_idx = wid // _WN * WARP_M
            warp_n_idx = wid % _WN * WARP_N
            lm_idx = w_tid % 16
            lk_idx = w_tid // 16 * 8

            def load_b_frag(s, n_step, wk):
                row = warp_n_idx + n_step * 16 + lm_idx
                cb = _swizzle_xor16(row, (wk + lk_idx) * 2, KB16)
                return fx.ptr_load(
                    b_lds_ptr + (s * STAGE_B + fx.Int64(row) * _BK + fx.Int64(cb // 2)),
                    result_type=fx.Vector.make_type(8, fx.BFloat16),
                )

            def load_a_frag(s, m_step, wk):
                row = warp_m_idx + m_step * 16 + lm_idx
                cb = _swizzle_xor16(row, (wk + lk_idx) * 2, KB16)
                return fx.ptr_load(
                    a_lds_ptr + (s * STAGE_A + fx.Int64(row) * _BK + fx.Int64(cb // 2)),
                    result_type=fx.Vector.make_type(8, fx.BFloat16),
                )

            def compute_fill(s, c, m_off, n_off, k_next, carry, pf):
                """K-block on stage s, fragment reads interleaved with MFMAs. The
                barrier follows the last group reading stage s; then stage s is refilled,
                and with pf the next block's first a0 / b0 are read from stage 1 - s."""
                c = list(c)
                ws = 1 - s
                ptrs = {"a": None, "b": None}
                seq = []

                def issue(slot):
                    for kind, i in SLOTS[slot]:
                        row_off = m_off if kind == "a" else n_off
                        ptrs[kind] = dma(kind == "a", i, row_off, k_next, s, ptrs[kind])
                    if const_expr(len(SLOTS[slot]) > 0):
                        seq.append(("v", len(SLOTS[slot])))

                def group(pairs, reads):
                    return _pf_group(c, pairs, reads, seq, mma)

                pre = None
                for kk in range_constexpr(K_STEPS):
                    wk = kk * MFMA_K
                    if const_expr(kk == 0):
                        if const_expr(carry is None):
                            b0 = [
                                load_b_frag(s, ni, wk) for ni in range_constexpr(N_HALF)
                            ]
                            a0 = [
                                load_a_frag(s, mi, wk) for mi in range_constexpr(M_HALF)
                            ]
                            seq.append(("d", N_HALF + M_HALF))
                        else:
                            b0, a0 = carry
                    else:
                        b0, a0 = pre
                    nxt = kk + 1 < K_STEPS
                    wn = wk + MFMA_K
                    rd = [
                        functools.partial(load_b_frag, s, N_HALF + ni, wk)
                        for ni in range(N_HALF)
                    ]
                    rd += [
                        functools.partial(load_a_frag, s, M_HALF + mi, wk)
                        for mi in range(M_HALF)
                    ]
                    got = group(
                        [
                            (mi * NS + ni, a0[mi], b0[ni])
                            for mi in range(M_HALF)
                            for ni in range(N_HALF)
                        ],
                        rd,
                    )
                    b1 = got[:N_HALF]
                    a1 = got[N_HALF:]
                    group(
                        [
                            (mi * NS + N_HALF + ni, a0[mi], b1[ni])
                            for mi in range(M_HALF)
                            for ni in range(N_HALF)
                        ],
                        [],
                    )
                    if const_expr(not nxt and not LATE):
                        _emit_hints(seq)
                        seq.clear()
                        rocdl.sched_barrier(0)
                        _asm("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier")
                        rocdl.sched_barrier(0)
                        issue(0)
                        rocdl.s_setprio(1)
                    if const_expr(nxt):
                        rd = [
                            functools.partial(load_a_frag, s, mi, wn)
                            for mi in range(M_HALF)
                        ]
                    elif const_expr(pf):
                        rd = [
                            functools.partial(load_a_frag, ws, mi, 0)
                            for mi in range(M_HALF)
                        ]
                    else:
                        rd = []
                    na0 = group(
                        [
                            ((M_HALF + mi) * NS + ni, a1[mi], b0[ni])
                            for mi in range(M_HALF)
                            for ni in range(N_HALF)
                        ],
                        rd,
                    )
                    if const_expr(not nxt and not LATE):
                        rocdl.s_setprio(0)
                        issue(1)
                        rocdl.s_setprio(1)
                    if const_expr(nxt):
                        rd = [
                            functools.partial(load_b_frag, s, ni, wn)
                            for ni in range(N_HALF)
                        ]
                    elif const_expr(pf):
                        rd = [
                            functools.partial(load_b_frag, ws, ni, 0)
                            for ni in range(N_HALF)
                        ]
                    else:
                        rd = []
                    nb0 = group(
                        [
                            ((M_HALF + mi) * NS + N_HALF + ni, a1[mi], b1[ni])
                            for mi in range(M_HALF)
                            for ni in range(N_HALF)
                        ],
                        rd,
                    )
                    if const_expr(not nxt and not LATE):
                        rocdl.s_setprio(0)
                        issue(2)
                    if const_expr(not nxt and LATE):
                        _emit_hints(seq)
                        seq.clear()
                        rocdl.sched_barrier(0)
                        _asm("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier")
                        rocdl.sched_barrier(0)
                        issue(0)
                        issue(1)
                        issue(2)
                    pre = (nb0, na0)
                _emit_hints(seq)
                rocdl.sched_barrier(0)
                return c, (pre if pf else None)

            # Wave-private C staging: C_ROWS x WARP_N per pass, 16 B chunks swizzled.
            c_wave_base = fx.Int64(wid) * C_WAVE
            st_r = w_tid % 16
            st_c4 = w_tid // 16  # 4-column group within a 16-column fragment

            def epilogue(c, m_off, n_off):
                for p in range_constexpr(C_PASSES):
                    for i2 in range_constexpr(C_ROWS // 16):
                        ii = p * (C_ROWS // 16) + i2
                        r = st_r + i2 * 16
                        for jj in range_constexpr(NS):
                            cast = Vector(c[ii * NS + jj]).to(fx.BFloat16)
                            byte = st_c4 * 8 + jj * 32
                            chunk = (byte // 16) ^ (r % C_CHUNKS)
                            elem = chunk * 8 + (byte % 16) // 2
                            fx.ptr_store(
                                cast,
                                c_lds_ptr + (c_wave_base + fx.Int64(r * WARP_N + elem)),
                            )
                    vecs = []
                    for i in range_constexpr(C_RD):
                        r = w_tid // C_CHUNKS + i * C_RD_ROWS
                        ch = w_tid % C_CHUNKS
                        pch = ch ^ (r % C_CHUNKS)
                        vecs.append(
                            fx.ptr_load(
                                c_lds_ptr
                                + (c_wave_base + fx.Int64(r * WARP_N + pch * 8)),
                                result_type=fx.Vector.make_type(8, fx.BFloat16),
                            )
                        )
                    for i in range_constexpr(C_RD):
                        r = w_tid // C_CHUNKS + i * C_RD_ROWS
                        ch = w_tid % C_CHUNKS
                        grow = m_off + fx.Index(warp_m_idx + p * C_ROWS + r)
                        gcol = n_off + fx.Index(warp_n_idx + ch * 8)
                        # Rows past m are outside C's num_records; stores drop them.
                        rocdl.raw_ptr_buffer_store(
                            vecs[i].ir_value(),
                            c_rsrc,
                            (fx.Int32(grow * n + gcol) * 2).ir_value(),
                            fx.Int32(0).ir_value(),
                            aux=ir.IntegerAttr.get(T.i32, _C_STORE_AUX),
                        )
                    rocdl.sched_barrier(0)

            def run_tile(m_off, n_off, nm_off, nn_off):
                # Past its barrier block kb fills block kb + 2 into its own stage;
                # the last two blocks fill the next item's first two.
                c = [acc_init] * (MS * NS)
                carry = None
                for kb in range_constexpr(KB):
                    if const_expr(kb + 2 < KB):
                        fm, fn, fk = m_off, n_off, (kb + 2) * _BK
                    else:
                        fm, fn, fk = nm_off, nn_off, (kb + 2 - KB) * _BK
                    c, carry = compute_fill(kb % 2, c, fm, fn, fk, carry, kb + 1 < KB and not LATE)
                epilogue(c, m_off, n_off)

            return run_tile, fill

        run_head, fill_head = make_run_tile(_TM)
        if const_expr(STAGGER > 0):
            # Only delays workgroups; no arithmetic changes, so C is unchanged.
            odd = (fx.Int32(pid) // _XCDS) % 2 == 1
            for _s in range(odd.select(fx.Int32(STAGGER), fx.Int32(0))):
                rocdl.s_sleep(32)
        m0, n0 = tile_mn(pid)
        fill_head(m0, n0, 0, 0)
        fill_head(m0, n0, _BK, 1)
        _asm("s_waitcnt vmcnt(0)\n\ts_barrier")

        if const_expr(TM_T):
            run_tail, _ = make_run_tile(TM_T)

            def tail_mn(t):
                tm = fx.Index(P * _TM + t // N_BLOCKS * TM_T)
                return tm, fx.Index(t % N_BLOCKS * _TN)

            # This WG's first tail item; WGs with one head tile fewer come first.
            q = (fx.Int32(pid) + (G - T_EXTRA)) % G
            has_tail = q < T_ITEMS
            tail_trips = has_tail.select(
                (fx.Int32(T_ITEMS - 1) - q) // G + 1, fx.Int32(0)
            )
            tm0, tn0 = tail_mn(has_tail.select(q, fx.Int32(T_ITEMS - 1)))

        trips = (fx.Int32(TOTAL - 1) - fx.Int32(pid)) // G + 1
        for j in range(trips):
            w = fx.Int32(pid) + fx.Int32(j) * G
            wn = w + G
            in_head = wn < TOTAL
            wn = in_head.select(wn, fx.Int32(TOTAL - 1))
            m_off, n_off = tile_mn(w)
            nm_off, nn_off = tile_mn(wn)
            if const_expr(TM_T):
                nm_off = in_head.select(nm_off, tm0)
                nn_off = in_head.select(nn_off, tn0)
            run_head(m_off, n_off, nm_off, nn_off)
        if const_expr(TM_T):
            for i in range(tail_trips):
                t = q + fx.Int32(i) * G
                tn = t + G
                tn = (tn < T_ITEMS).select(tn, fx.Int32(T_ITEMS - 1))
                m_off, n_off = tail_mn(t)
                nm_off, nn_off = tail_mn(tn)
                run_tail(m_off, n_off, nm_off, nn_off)
        rocdl.s_waitcnt(vmcnt=0)

    @flyc.jit
    def launch(C: fx.Tensor, A: fx.Tensor, B: fx.Tensor, stream: fx.Stream):
        gemm_n3072_k512_tiled(C, A, B).launch(
            grid=(G, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={
                "rocdl.waves_per_eu": 2,
                "rocdl.flat_work_group_size": f"{THREADS},{THREADS}",
            },
        )

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("gemm_n3072_k512 expects trans_b=True and no bias")
    launch = _launcher(a.shape[0])
    launch(out, a, b, stream=fx.Stream(torch.cuda.current_stream(a.device)))
