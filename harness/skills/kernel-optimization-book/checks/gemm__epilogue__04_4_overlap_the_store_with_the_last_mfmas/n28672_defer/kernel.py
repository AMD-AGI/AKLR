"""FlyDSL bf16 GEMM out = a @ b^T for fixed n = _N, k = _K, adapted from aiter's FlyDSL hgemm: one persistent
launch per call and no split-K, so every output is one fixed-order sum; a partial last round runs as shorter
tail items. Shapes with fewer than _MIN_FLY_M rows use torch.matmul."""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 28672
_K = 512
_LDS_BYTES = 163840  # per CU
_XCDS = 8  # the hardware deals workgroup i to XCD i % _XCDS
_TM = 256
_TN = 256
_BK = 64
_WM = 2  # waves along M
_WN = 4  # waves along N
_GROUP_M = types.MappingProxyType({1024: 4, 4096: 4})  # M tiles per group of the grouped tile order
_GROUP_M_DEFAULT = 2
_C_STORE_AUX = 2  # buffer-store cache bits: non-temporal
_TAIL_COST = types.MappingProxyType({128: 0.68, 64: 0.8})  # TM_T-row tail item cost in _TM-row tiles
_TAIL_MIN_GAIN = 0.01
_TAIL_MAX_PANELS = 64  # most head panels the plan hands over to tail items
# Odd workgroups of each XCD sleep _STAGGER[m] times first, so the XCD's C epilogues run out of phase.
_STAGGER = types.MappingProxyType({256: 0, 512: 0, 1024: 1, 2048: 2})
_STAGGER_DEFAULT = 3  # other m from _STAGGER_MIN_M up; below it, none
_STAGGER_MIN_M = 1024
# (A, B, A loads first) LDS stages for single-round builds; the others use 2 stages each.
_STAGES = types.MappingProxyType({256: (3, 3, True), 512: (2, 3, True)})
_MIN_FLY_M = 256  # fewer rows use torch.matmul
# kbcheck order 04_4 (E40 arm): 1 defers the global store of a head tile's last C pass (its last 32 rows per
# wave, left staged in the wave's LDS slice) into the next head tile's K loop, after K-block _DEFER_KB; the
# barrier after it waits for its stores as well (exact vmcnt). The other passes stay after the tile's K loop.
_DEFER = 0
_DEFER_KB = 0
_SMALL_TM_M = 512  # fewer rows use half-height head tiles, so the grid still fills most CUs
# m whose B fragment reads permute rows so a lane stages 8 adjacent C columns with one LDS write.
_B_COL_PERM = frozenset({256, 512, 1024, 2048, 4096})
# m launched with static-layout tensors: the arguments are bare pointers preloaded into SGPRs.
_KERNARG_PRELOAD = frozenset({256, 512, 1024, 4096})
# m with a fixed (H, P, TM_T, TM0, BN0) plan and split head map: each workgroup runs one head tile and
# one tail item, and each XCD's head and tail read the same B panels.
_SPLIT_PLAN = types.MappingProxyType({1024: (256, 4, 192, 256, 48)})
# m (non-split plans) whose head tiles are dealt so XCD x owns n-blocks x, x + _XCDS, ... and keeps its
# B panels in L2; the value is the M tiles per group of its walk.
_STRIDED_GM = types.MappingProxyType({256: 1, 512: 1, 2048: 1, 4096: 1})


def _tm(m):
    return 128 if m < _SMALL_TM_M else _TM


def _gep(base_ptr, byte_offset):
    """i8 GEP of base_ptr by a static int or a dynamic i64 byte offset."""
    if isinstance(byte_offset, int):
        return llvm.GEPOp(base_ptr.type, base_ptr, [], [byte_offset], T.i8, None).result
    dyn = [arith.unwrap(byte_offset)]
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, [-(2**31)], T.i8, None).result


def _asm(text):
    llvm.InlineAsmOp(None, [], text, "", has_side_effects=True)


def _plan(m, G, TM, GM):
    """(H, P, TM_T, TM0, BN0): the first H tiles of the grouped order over P TM-row panels run in
    persistent rounds; the rest, rows TM0.. x n-blocks BN0.., run as TM_T-row tail items that go
    first to the WGs with fewest head tiles (TM_T == 0: no tail)."""
    n_blocks = _N // _TN
    mb = (m + TM - 1) // TM
    total = mb * n_blocks
    best = (-(-total // G), (total, mb, 0, 0, 0))
    cands = []
    for p in range(mb - 1, max(0, mb - _TAIL_MAX_PANELS), -1):  # head is whole panels 0..p-1
        cands.append((p * n_blocks, p, p * TM, 0))
    last_first = (mb - 1) // GM * GM
    gsize = mb - last_first
    for h_per in range(1, -(-total // G)):  # whole rounds ending in the last group on a column boundary
        h = h_per * G
        off = h - last_first * n_blocks
        if 0 < off < gsize * n_blocks and off % gsize == 0:
            cands.append((h, mb, last_first * TM, off // gsize))
    for h, p, tm0, bn0 in cands:
        if h < G or (n_blocks - bn0) % _XCDS:
            continue
        for tm_t, cost in _TAIL_COST.items():
            if tm_t >= TM:
                continue
            items = -(-(m - tm0) // tm_t) * (n_blocks - bn0)
            extra = h % G
            # WG pid: h // G + (pid < extra) head tiles; tail t goes to (extra + t) % G.
            span = 0.0
            for q in range(G):
                pid = (extra + q) % G
                load = h // G + (1 if pid < extra else 0) + cost * len(range(q, items, G))
                span = max(span, load)
            if span < best[0] * (1 - _TAIL_MIN_GAIN):
                best = (span, (h, p, tm_t, tm0, bn0))
    return best[1]


def _load_waits(nsa, nsb, a_dma, b_dma, order, kb_n, has_next):
    """(prologue, per-block barrier) counts of later loads that may stay in flight: vmcnt is in order,
    so the prologue waits for block 0's last load and block kb's barrier for block kb + 1's. Loads
    are queued in issue order as (operand, block); blocks kb_n.. are the next item's."""
    q = []
    for st in range(max(nsa, nsb)):
        q += [("b", st)] * (b_dma if st < nsb else 0)
        q += [("a", st)] * (a_dma if st < nsa else 0)

    def after_last(blk):
        idx = [i for i, e in enumerate(q) if e[1] == blk]
        return len(q) - 1 - max(idx) if idx else 0

    pro = after_last(0)
    bars = []
    for kb in range(kb_n):
        bars.append(after_last(kb + 1))
        for kind, _i in order:
            t = kb + (nsa if kind == "a" else nsb)
            if t < kb_n or has_next:
                q.append((kind, t))
    return pro, tuple(bars)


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
    if m < _MIN_FLY_M:
        return None
    n_cu = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    TM = _tm(m)
    mb = (m + TM - 1) // TM
    G = max(_XCDS, min(n_cu, mb * (_N // _TN)) // _XCDS * _XCDS)
    GM = _GROUP_M.get(m, _GROUP_M_DEFAULT)
    split = m in _SPLIT_PLAN and G == _SPLIT_PLAN[m][0]
    H, P, tm_t, tm0, bn0 = _SPLIT_PLAN[m] if split else _plan(m, G, TM, GM)
    stagger = _STAGGER.get(m, _STAGGER_DEFAULT if m >= _STAGGER_MIN_M else 0)
    preload = m in _KERNARG_PRELOAD
    launch = _build(
        m,
        G,
        H,
        P,
        tm_t,
        tm0,
        bn0,
        stagger,
        TM,
        GM,
        _STAGES.get(m, (2, 2, False)),
        m in _B_COL_PERM,
        split,
        _STRIDED_GM.get(m, 0),
    )
    if preload:
        # FlyDSL exposes kernarg preloading only as this LLVM option, set per compile.
        launch.compile_hints = {
            **launch.compile_hints,
            "llvm_options": {"amdgpu-kernarg-preload-count": 16},
        }
    return launch, preload


def _ptr_rsrc_t(tensor, num_records_bytes):
    buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=num_records_bytes)
    return arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _b_key(row):
    """Swizzle key of B rows when columns are permuted: row bits [3 1 0], distinct over
    each 8 rows one fragment read touches together."""
    return row % 4 + row // 8 % 2 * 4


def _swizzle_xor16(row, col_in_bytes, k_blocks16):
    return col_in_bytes ^ ((row % k_blocks16) * 16)


def _build(
    m_static,
    G,
    H,
    P,
    TM_T,
    TM0,
    BN0,
    STAGGER,
    TM,
    GROUP_M,
    STAGES,
    B_COL_PERM,
    SPLIT,
    STRIDED_GM,
):
    """TM x _TN head tiles over NSA / NSB LDS stages of _BK. G persistent workgroups walk head tiles
    pid, pid + G, ... of the first P panels, then TM_T-row tail items, with no barrier between
    items: each K-block's barrier sits mid-block and C is staged per wave."""
    n, k = _N, _K
    N_BLOCKS = n // _TN
    TOTAL = H
    assert TOTAL >= G
    T_R = (m_static - TM0 + TM_T - 1) // TM_T if TM_T else 0  # tail row blocks
    T_ITEMS = T_R * (N_BLOCKS - BN0)
    T_EXTRA = TOTAL % G  # WGs pid >= T_EXTRA run one head tile fewer and take tail items first
    HAS_NEXT = TOTAL > G or TM_T != 0  # False when every WG runs one item: nothing to prefetch
    TAIL_HAS_NEXT = T_ITEMS > G
    NSA, NSB, A_FIRST = (2, 2, False) if HAS_NEXT else STAGES
    NSMAX = max(NSA, NSB)
    C_AUX = 16 if not HAS_NEXT and TM == _TM else _C_STORE_AUX  # sc1 for single-round full tiles
    TAIL_AUX = _C_STORE_AUX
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
    STAGE_A = TM * _BK
    STAGE_B = _TN * _BK
    AS_ELEMS = NSA * STAGE_A
    BS_ELEMS = NSB * STAGE_B
    C_ROWS = 32  # rows per epilogue pass
    C_WAVE = C_ROWS * WARP_N
    C_ELEMS = _WM * _WN * C_WAVE
    # With 3 B stages C reuses block KB - 2's stage: past its barrier no wave reads it, no load targets it.
    C_ALIAS = NSB > 2
    assert not C_ALIAS or C_ELEMS <= STAGE_B
    LDS_ELEMS = AS_ELEMS + BS_ELEMS + (0 if C_ALIAS else C_ELEMS)
    assert LDS_ELEMS * 2 <= _LDS_BYTES
    KB16 = _BK * 2 // 16
    MFMA_K = 32
    K_STEPS = _BK // MFMA_K
    C_CHUNKS = WARP_N * 2 // 16  # 16 B chunks per C row of a wave
    C_RD = C_ROWS * C_CHUNKS // WARP_SIZE  # ds_read_b128 per lane per pass
    C_RD_ROWS = WARP_SIZE // C_CHUNKS

    LdsArray = fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n28672_k512_tiled(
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
        if const_expr(C_ALIAS):
            c_lds_ptr = b_lds_ptr + ((KB - 2) % NSB) * STAGE_B
        else:
            c_lds_ptr = a_lds_ptr + (AS_ELEMS + BS_ELEMS)

        tid = fx.thread_idx.x
        wid = tid // WARP_SIZE
        pid = fx.block_idx.x

        def tile_mn(w):
            if const_expr(SPLIT):
                # XCD x: panels 0..P-1 of n-blocks x * HB_N.., then panel 0 of its tail's n-blocks.
                HB_N = BN0 // _XCDS
                xcd = w % _XCDS
                lw = w // _XCDS
                lo = lw < P * HB_N
                bm = lo.select(lw % P, fx.Int32(0))
                bn = lo.select(xcd * HB_N + lw // P, BN0 + xcd + (lw - P * HB_N) * _XCDS)
                return fx.Index(bm * TM), fx.Index(bn * _TN)
            if const_expr(STRIDED_GM):
                # XCD x: n-blocks x + 8 j, STRIDED_GM m-blocks at a time; partial panels FULL_P.. last.
                XN = N_BLOCKS // _XCDS
                FULL_P = TM0 // TM if TM_T else P
                R1 = FULL_P * XN
                PP = P - FULL_P
                assert FULL_P % STRIDED_GM == 0 and TOTAL % _XCDS == 0
                assert TOTAL // _XCDS == R1 + PP * (BN0 // _XCDS)
                xcd = w % _XCDS
                lw = w // _XCDS
                grp = lw // (STRIDED_GM * XN)
                inner = lw % (STRIDED_GM * XN)
                bm = grp * STRIDED_GM + inner % STRIDED_GM
                bn = xcd + (inner // STRIDED_GM) * _XCDS
                if const_expr(PP > 0):
                    lo = lw < R1
                    j = lw - R1
                    bm = lo.select(bm, FULL_P + j % PP)
                    bn = lo.select(bn, xcd + (j // PP) * _XCDS)
                return fx.Index(bm * TM), fx.Index(bn * _TN)
            # Each XCD walks its own contiguous run of tiles, GROUP_M m-blocks at once.
            xcd = w % _XCDS
            lin = xcd * (TOTAL // _XCDS) + w // _XCDS
            if const_expr(TOTAL % _XCDS):
                lin = lin + fx.min(fx.Int32(xcd), fx.Int32(TOTAL % _XCDS))
            grp = lin // (GROUP_M * N_BLOCKS)
            first_m = grp * GROUP_M
            gsize = fx.min(fx.Int32(P - first_m), fx.Int32(GROUP_M))
            inner = lin % (GROUP_M * N_BLOCKS)
            bm = first_m + inner % gsize
            bn = inner // gsize
            return fx.Index(bm * TM), fx.Index(bn * _TN)

        def mma(a_frag, b_frag, c_frag):
            # B first: the result is C^T, so a lane holds 4 consecutive columns.
            return rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [b_frag, a_frag, c_frag, 0, 0, 0])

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

        def dma(is_a, ii, row_off, k_off, stage, lds_ptr, tid_v):
            gt = THREADS * ii + tid_v
            r = gt // X_THREADS
            if const_expr(B_COL_PERM and not is_a):
                cb = _swizzle_xor16(_b_key(r), gt % X_THREADS * VEC * 2, KB16)
            else:
                cb = _swizzle_xor16(r, gt % X_THREADS * VEC * 2, KB16)
            row = row_off + fx.Index(r)
            if const_expr(is_a):
                row = (row < m_static).select(row, fx.Index(0))
            goff = fx.Int32((row * k + fx.Index(k_off + cb // 2)) * 2).ir_value()
            if const_expr(lds_ptr is None):
                base = a_lds_ptr + stage * STAGE_A if is_a else b_lds_ptr + stage * STAGE_B
                lds_ptr = _gep(fx.to_llvm_ptr(base), warp_offset)
            else:
                lds_ptr = _gep(lds_ptr, THREADS * DMA_BYTES)
            buffer_load_lds_inline(a_rsrc if is_a else b_rsrc, lds_ptr, goff)
            return lds_ptr

        def make_run_tile(TMX, has_next, c_aux, tid_v):
            """Work-item body for a TMX x _TN tile, TMX rows split over _WM waves; its
            per-lane values derive from tid_v."""
            wid = tid_v // WARP_SIZE
            w_tid = tid_v % WARP_SIZE
            WARP_M = TMX // _WM
            MS = WARP_M // 16
            M_HALF = MS // 2
            A_DMA = TMX * _BK // VEC // THREADS
            C_PASSES = WARP_M // C_ROWS
            assert M_HALF >= 1 and A_DMA >= 1 and C_PASSES >= 1
            # DMA slots past the K-block's barrier: before group 3, after 3, after 4.
            a_ops = tuple(("a", i) for i in range(A_DMA))
            b_ops = tuple(("b", i) for i in range(B_DMA))
            order = a_ops + b_ops if A_FIRST else b_ops + a_ops
            SLOTS = (order[:2], order[2:6], order[6:])

            def fill(m_off, n_off, k_off, sa, sb):  # sa / sb: stage to fill, or None to skip
                if const_expr(sb is not None):
                    p = None
                    for i in range_constexpr(B_DMA):
                        p = dma(False, i, n_off, k_off, sb, p, tid_v)
                if const_expr(sa is not None):
                    p = None
                    for i in range_constexpr(A_DMA):
                        p = dma(True, i, m_off, k_off, sa, p, tid_v)

            warp_m_idx = wid // _WN * WARP_M
            warp_n_idx = wid % _WN * WARP_N
            lm_idx = w_tid % 16
            lk_idx = w_tid // 16 * 8
            lb_off = lm_idx // 4 * 8 + lm_idx % 4

            def load_b_frag(s, n_step, wk):
                if const_expr(B_COL_PERM):
                    # MFMA row i of fragment n_step reads B row [j1 c1 c0 j0 r1 r0] for
                    # n_step = [j1 j0], i = [c1 c0 r1 r0].
                    row = warp_n_idx + (n_step // 2) * 32 + (n_step % 2) * 4 + lb_off
                    cb = _swizzle_xor16(_b_key(row), (wk + lk_idx) * 2, KB16)
                else:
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

            def compute_fill(sa, sb, c, fills, carry, pf, bar_vm):
                """K-block on stages sa / sb, fragment reads among MFMAs; past the barrier after the last
                read, fills[kind] = (row offset, k offset) refills that operand's stage, and with pf the
                next block's first a0 / b0 are read from the next stages."""
                c = list(c)
                wsa = (sa + 1) % NSA
                wsb = (sb + 1) % NSB
                stg = {"a": sa, "b": sb}
                do_fill = fills["a"] is not None or fills["b"] is not None
                ptrs = {"a": None, "b": None}
                seq = []

                def issue(slot):
                    ops = [(kd, i) for kd, i in SLOTS[slot] if fills[kd] is not None]
                    for kind, i in ops:
                        row_off, k_next = fills[kind]
                        ptrs[kind] = dma(
                            kind == "a",
                            i,
                            row_off,
                            k_next,
                            stg[kind],
                            ptrs[kind],
                            tid_v,
                        )
                    if const_expr(len(ops) > 0):
                        seq.append(("v", len(ops)))

                def group(pairs, reads):
                    return _pf_group(c, pairs, reads, seq, mma)

                pre = None
                for kk in range_constexpr(K_STEPS):
                    wk = kk * MFMA_K
                    if const_expr(kk == 0):
                        if const_expr(carry is None):
                            b0 = [load_b_frag(sb, ni, wk) for ni in range_constexpr(N_HALF)]
                            a0 = [load_a_frag(sa, mi, wk) for mi in range_constexpr(M_HALF)]
                            seq.append(("d", N_HALF + M_HALF))
                        else:
                            b0, a0 = carry
                    else:
                        b0, a0 = pre
                    nxt = kk + 1 < K_STEPS
                    wn = wk + MFMA_K
                    rd = [functools.partial(load_b_frag, sb, N_HALF + ni, wk) for ni in range(N_HALF)]
                    rd += [functools.partial(load_a_frag, sa, M_HALF + mi, wk) for mi in range(M_HALF)]
                    got = group(
                        [(mi * NS + ni, a0[mi], b0[ni]) for mi in range(M_HALF) for ni in range(N_HALF)],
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
                    if const_expr(not nxt and (do_fill or pf)):
                        _emit_hints(seq)
                        seq.clear()
                        rocdl.sched_barrier(0)
                        _asm(f"s_waitcnt vmcnt({bar_vm}) lgkmcnt(0)\n\ts_barrier")
                        rocdl.sched_barrier(0)
                        issue(0)
                        rocdl.s_setprio(1)
                    if const_expr(nxt):
                        rd = [functools.partial(load_a_frag, sa, mi, wn) for mi in range(M_HALF)]
                    elif const_expr(pf):
                        rd = [functools.partial(load_a_frag, wsa, mi, 0) for mi in range(M_HALF)]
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
                    if const_expr(not nxt):
                        rocdl.s_setprio(0)
                        issue(1)
                        rocdl.s_setprio(1)
                    if const_expr(nxt):
                        rd = [functools.partial(load_b_frag, sb, ni, wn) for ni in range(N_HALF)]
                    elif const_expr(pf):
                        rd = [functools.partial(load_b_frag, wsb, ni, 0) for ni in range(N_HALF)]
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
                    if const_expr(not nxt):
                        rocdl.s_setprio(0)
                        issue(2)
                    pre = (nb0, na0)
                _emit_hints(seq)
                rocdl.sched_barrier(0)
                return c, (pre if pf else None)

            # Wave-private C staging: C_ROWS x WARP_N per pass, 16 B chunks swizzled.
            c_wave_base = fx.Int64(wid) * C_WAVE
            st_r = w_tid % 16
            st_c4 = w_tid // 16  # 4-column group within a 16-column fragment

            def epilogue(c, m_off, n_off, passes=None, stage=True, drain=True):
                for p in (range_constexpr(C_PASSES) if passes is None else passes):
                    if const_expr(not stage):
                        c = None
                    for i2 in range_constexpr(C_ROWS // 16 if stage else 0):
                        ii = p * (C_ROWS // 16) + i2
                        r = st_r + i2 * 16
                        if const_expr(B_COL_PERM):
                            # Fragments 2h, 2h + 1 hold columns h * 32 + st_c4 * 8 + 0..7.
                            for h in range_constexpr(NS // 2):
                                v8 = (
                                    Vector(c[ii * NS + 2 * h])
                                    .shuffle(c[ii * NS + 2 * h + 1], list(range(8)))
                                    .to(fx.BFloat16)
                                )
                                chunk = (st_c4 + h * 4) ^ (r % C_CHUNKS)
                                fx.ptr_store(
                                    v8,
                                    c_lds_ptr + (c_wave_base + fx.Int64(r * WARP_N + chunk * 8)),
                                )
                            continue
                        for jj in range_constexpr(NS):
                            cast = Vector(c[ii * NS + jj]).to(fx.BFloat16)
                            byte = st_c4 * 8 + jj * 32
                            chunk = (byte // 16) ^ (r % C_CHUNKS)
                            elem = chunk * 8 + (byte % 16) // 2
                            fx.ptr_store(
                                cast,
                                c_lds_ptr + (c_wave_base + fx.Int64(r * WARP_N + elem)),
                            )
                    if const_expr(not drain):
                        continue
                    vecs = []
                    for i in range_constexpr(C_RD):
                        r = w_tid // C_CHUNKS + i * C_RD_ROWS
                        ch = w_tid % C_CHUNKS
                        pch = ch ^ (r % C_CHUNKS)
                        vecs.append(
                            fx.ptr_load(
                                c_lds_ptr + (c_wave_base + fx.Int64(r * WARP_N + pch * 8)),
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
                            aux=ir.IntegerAttr.get(T.i32, c_aux),
                        )
                    rocdl.sched_barrier(0)

            PRO_VM, BAR_VM = _load_waits(NSA, NSB, A_DMA, B_DMA, order, KB, has_next)

            def run_tile(m_off, n_off, nm_off, nn_off, prev=None, defer=False):
                # Past its barrier block kb refills its stage with block kb + NS, or the next item's.
                c = [acc_init] * (MS * NS)
                carry = None
                for kb in range_constexpr(KB):
                    fills = {}
                    for kind, ns, cur, nxt in (
                        ("a", NSA, m_off, nm_off),
                        ("b", NSB, n_off, nn_off),
                    ):
                        t = kb + ns
                        if const_expr(t < KB):
                            fills[kind] = (cur, t * _BK)
                        elif const_expr(has_next):
                            fills[kind] = (nxt, (t - KB) * _BK)
                        else:
                            fills[kind] = None
                    bar_vm = BAR_VM[kb]
                    if const_expr(prev is not None and kb == _DEFER_KB + 1):
                        bar_vm = bar_vm + C_RD  # the deferred C stores were issued after this wait's loads
                    c, carry = compute_fill(
                        kb % NSA,
                        kb % NSB,
                        c,
                        fills,
                        carry,
                        kb + 1 < KB,
                        bar_vm,
                    )
                    if const_expr(prev is not None and kb == _DEFER_KB):
                        rocdl.sched_barrier(0)
                        epilogue(None, prev[0], prev[1], passes=[C_PASSES - 1], stage=False)
                        rocdl.sched_barrier(0)
                if const_expr(defer):
                    # the last pass is only staged: its rows wait in the wave's LDS slice for the next tile
                    epilogue(c, m_off, n_off, passes=list(range(C_PASSES - 1)))
                    epilogue(c, m_off, n_off, passes=[C_PASSES - 1], drain=False)
                    return
                epilogue(c, m_off, n_off)

            run_tile.epilogue = epilogue
            run_tile.c_passes = C_PASSES

            return run_tile, fill, PRO_VM

        run_head, fill_head, PRO_VM = make_run_tile(TM, HAS_NEXT, C_AUX, tid)
        if const_expr(STAGGER > 0):
            odd = (fx.Int32(pid) // _XCDS) % 2 == 1
            for _s in range(odd.select(fx.Int32(STAGGER), fx.Int32(0))):
                rocdl.s_sleep(32)
        m0, n0 = tile_mn(pid)
        for st in range_constexpr(NSMAX):
            fill_head(m0, n0, st * _BK, st if st < NSA else None, st if st < NSB else None)
        # Stage 0 has landed once only the later stages' loads are outstanding (in order).
        _asm(f"s_waitcnt vmcnt({PRO_VM})\n\ts_barrier")

        if const_expr(TM_T):

            def tail_mn(t):
                # Items t, t + 8, ... (one XCD) take all T_R row blocks of a column.
                bn = BN0 + t // (_XCDS * T_R) * _XCDS + t % _XCDS
                tm = TM0 + (t // _XCDS) % T_R * TM_T
                return fx.Index(tm), fx.Index(bn * _TN)

            # This WG's first tail item; WGs with one head tile fewer come first.
            q = (fx.Int32(pid) + (G - T_EXTRA)) % G
            has_tail = q < T_ITEMS
            tail_trips = has_tail.select((fx.Int32(T_ITEMS - 1) - q) // G + 1, fx.Int32(0))
            tm0, tn0 = tail_mn(has_tail.select(q, fx.Int32(T_ITEMS - 1)))

        trips = (fx.Int32(TOTAL - 1) - fx.Int32(pid)) // G + 1

        def head_mn(j):
            w = fx.Int32(pid) + j * G
            wn = w + G
            in_head = wn < TOTAL
            wn = in_head.select(wn, fx.Int32(TOTAL - 1))
            m_off, n_off = tile_mn(w)
            nm_off, nn_off = tile_mn(wn)
            if const_expr(TM_T):
                nm_off = in_head.select(nm_off, tm0)
                nn_off = in_head.select(nn_off, tn0)
            return m_off, n_off, nm_off, nn_off

        if const_expr(_DEFER):
            m_off, n_off, nm_off, nn_off = head_mn(fx.Int32(0))
            run_head(m_off, n_off, nm_off, nn_off, defer=True)
            for jj, state in range(1, trips, 1, init=[m_off, n_off]):
                prev = (fx.Index(state[0]), fx.Index(state[1]))
                m_off, n_off, nm_off, nn_off = head_mn(fx.Int32(jj))
                run_head(m_off, n_off, nm_off, nn_off, prev=prev, defer=True)
                results = yield [m_off, n_off]
            run_head.epilogue(None, fx.Index(results[0]), fx.Index(results[1]), passes=[run_head.c_passes - 1],
                              stage=False)
        for j in range(0 if _DEFER else trips):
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
            # The tail's lane values derive from an opaque copy of tid made here, so
            # none of them is computed before (and kept live across) the head loop.
            tid_t = fx.Index(
                fx.Int32(
                    llvm.InlineAsmOp(
                        T.i32,
                        [fx.Int32(tid).ir_value()],
                        "v_mov_b32 $0, $1",
                        "=v,v",
                        has_side_effects=True,
                    ).result
                )
            )
            run_tail, _, _ = make_run_tile(TM_T, TAIL_HAS_NEXT, TAIL_AUX, tid_t)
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
        gemm_n28672_k512_tiled(C, A, B).launch(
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
        raise ValueError("gemm_n28672_k512 expects trans_b=True and no bias")
    built = _launcher(a.shape[0])
    if built is None:
        torch.matmul(a, b.t(), out=out)
        return
    launch, preload = built
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    if preload:
        launch(
            flyc.from_torch_tensor(out),
            flyc.from_torch_tensor(a),
            flyc.from_torch_tensor(b),
            stream=stream,
        )
    else:
        launch(out, a, b, stream=stream)
