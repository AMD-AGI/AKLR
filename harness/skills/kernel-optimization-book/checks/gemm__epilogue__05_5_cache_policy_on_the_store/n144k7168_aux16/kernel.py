# VARIANT of /exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n144_k7168/f8ab3dbed316f795.json: C-store / plane aux set to 16, nothing else changed
"""BF16 GEMM out = a @ b.T for this op's fixed n and k in one FlyDSL dispatch.

Split-K partials are summed in a fixed order, so results are bitwise reproducible."""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

MFMA_M = 16
MFMA_N = 16
MFMA_K = 32
WAVE = 64
N_COLS = 144
K_DIM = 7168
LARGE_BK = 64
# A raised flag holds this NaN pattern, which no finite plane or cleared flag can hold.
MAGIC = 0x7FF7A5A5C3C35A5A
FLAG_SLOTS = 32
_SC1 = 16  # sc1: agent-scope coherent access (visible across XCDs)
_PLANE_AUX = 16  # sc0|sc1: plane stores write through to the device-coherent level
_XCDS = 8
_MAX_RESIDENT = 256
_LDS_BYTES = 160 * 1024
_FLAG_ALIGN = 256
_DMA_BYTES = 16


def _aux(v):
    return ir.IntegerAttr.get(T.i32, v)


def _i32(v):
    return fx.Int32(v).ir_value()


def _ws_rsrc(W, num_bytes):
    buf = fx.rocdl.make_buffer_tensor(W, max_size=False, num_records_bytes=num_bytes)
    return rocdl.get_buffer_rsrc(fx.get_iter(buf))


def _load_partial(rsrc, eoff):
    f32x4_ty = ir.VectorType.get([4], ir.F32Type.get())
    return fx.Vector(
        rocdl_d.RawPtrBufferLoadOp(
            f32x4_ty, rsrc, _i32(eoff * fx.Int32(4)), _i32(0), aux=_aux(_SC1)
        ).result
    )


def _store_partial(data, rsrc, eoff):
    rocdl_d.RawPtrBufferStoreOp(
        data.ir_value(), rsrc, _i32(eoff * fx.Int32(4)), _i32(0), aux=_aux(_PLANE_AUX)
    )


def _flag_ptr(wbase, off_bytes):
    addr = llvm.AddOp(
        wbase, fx.Int64(off_bytes).ir_value(), llvm.IntegerOverflowFlags(0)
    ).result
    p = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), addr).result
    return p._value if hasattr(p, "_value") else p


def _flag_store(wbase, off_bytes, value):
    llvm.StoreOp(
        fx.Int64(value).ir_value(),
        _flag_ptr(wbase, off_bytes),
        alignment=8,
        volatile_=True,
        ordering=llvm.AtomicOrdering.monotonic,
        syncscope="agent",
    )


def _flags_pending(wbase, off_bytes):
    i64_ty = ir.IntegerType.get_signless(64)
    v = llvm.LoadOp(
        i64_ty,
        _flag_ptr(wbase, off_bytes),
        alignment=8,
        volatile_=True,
        ordering=llvm.AtomicOrdering.monotonic,
        syncscope="agent",
    ).result
    return fx.Int64(rocdl.ballot(i64_ty, fx.Int64(v) != fx.Int64(MAGIC)))


def _wait_all():
    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)


# m -> (MW, KW, SK, NS, UNROLL): MFMA row tiles per wave, waves per workgroup,
# K splits across workgroups, column splits, MFMA k-steps per loop iteration.
_CONFIG = types.MappingProxyType(
    {
        8: (1, 4, 14, 9, 4),
        12: (1, 4, 14, 9, 4),
        16: (1, 4, 14, 9, 4),
        24: (1, 4, 14, 9, 4),
        32: (1, 4, 14, 9, 4),
        40: (2, 4, 14, 9, 4),
        48: (2, 4, 14, 9, 4),
        56: (2, 4, 14, 9, 4),
        60: (2, 4, 14, 9, 4),
        64: (2, 4, 14, 9, 4),
        80: (3, 4, 14, 9, 4),
        96: (3, 4, 14, 9, 4),
        112: (2, 4, 7, 9, 8),
    }
)

# Without a fence the scheduler re-issues slice loads behind MFMAs to trim VGPRs.
_FENCE_ROWS = (56, 60, 64, 80, 96, 112)
# Spare MFMA rows repeat a tile's last row, so even row tiles load fewer distinct rows.
_BALANCED_ROWS = (40, 80, 112)


def _xcd_remap(bx, bk, grid, sk):
    """Logical (tile, split) of the workgroup at hardware (bx, bk): workgroups go
    round-robin over the XCDs, and giving each XCD a contiguous (split, tile) range
    keeps a split's K slices in few L2s."""
    t = grid * sk
    lin = bx + bk * fx.Int32(grid)
    x = lin % fx.Int32(_XCDS)
    j = lin // fx.Int32(_XCDS)
    if t % _XCDS == 0:
        v = x * fx.Int32(t // _XCDS) + j
    else:
        v = (
            x * fx.Int32(t // _XCDS)
            + (x < fx.Int32(t % _XCDS)).select(x, fx.Int32(t % _XCDS))
            + j
        )
    return v % fx.Int32(grid), v // fx.Int32(grid)


def _ceil_div(a, b):
    return -(-a // b)


def _pick(m):
    cfg = _CONFIG.get(m)
    if cfg is not None:
        return cfg
    if m <= max(_CONFIG):
        return (_ceil_div(m, MFMA_M), 4, 28, 9, 2)
    return (4, 4, 1, 1, 4)


def _build(M, MW, KW, SK, NS, UNROLL):
    N = N_COLS
    K = K_DIM
    BLOCK_M = MFMA_M * MW
    NL = N // NS
    NSTEP = NL // MFMA_N
    THREADS = WAVE * KW
    KS = K // (KW * SK)
    ITERS = KS // MFMA_K
    UNROLL = min(UNROLL, ITERS)
    while ITERS % UNROLL != 0:
        UNROLL -= 1
    OUTER = ITERS // UNROLL
    GRID_M = _ceil_div(M, BLOCK_M)
    GRID_T = GRID_M * NS
    ROWS = _ceil_div(M, GRID_M) if M in _BALANCED_ROWS else BLOCK_M
    FENCE = M in _FENCE_ROWS
    TILE_ELEMS = BLOCK_M * NL
    VEC = 4
    NUM_VECS = TILE_ELEMS // VEC
    NCH = _ceil_div(NUM_VECS, THREADS)
    GUARD = NCH * THREADS != NUM_VECS
    LDS_ELEMS = KW * TILE_ELEMS
    SPLIT = SK > 1
    PLANE = GRID_T * TILE_ELEMS
    PLANES_ELEMS = (SK - 1) * PLANE
    FLAG_BASE_BYTES = _ceil_div(PLANES_ELEMS * 4, _FLAG_ALIGN) * _FLAG_ALIGN
    WS_ELEMS = (FLAG_BASE_BYTES + GRID_T * FLAG_SLOTS * 8) // 4 if SPLIT else 0
    assert LDS_ELEMS * 4 <= _LDS_BYTES
    assert SK - 1 <= FLAG_SLOTS
    # The remap can dispatch a reducer before its producers; all are co-resident.
    assert GRID_T * SK <= _MAX_RESIDENT or not SPLIT

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Float32, LDS_ELEMS, 16]

    @flyc.kernel
    def gemm_n144_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor):
        f32x4 = fx.Vector.make_type(4, fx.Float32)
        bf16x8 = fx.Vector.make_type(8, fx.BFloat16)
        bf16x4 = fx.Vector.make_type(4, fx.BFloat16)

        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % WAVE
        wid = tid // WAVE
        bx = fx.Int32(fx.block_idx.x)
        bk = fx.Int32(fx.block_idx.y)
        if const_expr(SPLIT):
            bx, bk = _xcd_remap(bx, bk, GRID_T, SK)
        if const_expr(NS == 1):
            bm = bx
            n0 = fx.Int32(0)
        else:
            bm = bx // fx.Int32(NS)
            n0 = (bx % fx.Int32(NS)) * fx.Int32(NL)

        aptr = fx.get_iter(fx.rocdl.make_buffer_tensor(A))
        bptr = fx.get_iter(fx.rocdl.make_buffer_tensor(B))
        cptr = fx.get_iter(fx.rocdl.make_buffer_tensor(C))
        wbase = fx.ptrtoint(fx.get_iter(W)).ir_value()

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        sptr = lds.buf.ptr

        frag_row = lane % MFMA_M
        frag_k = (lane // MFMA_M) * 8
        m0 = bm * fx.Int32(ROWS)
        last = m0 + fx.Int32(ROWS - 1)
        last = (last < fx.Int32(M - 1)).select(last, fx.Int32(M - 1))
        k0 = (bk * fx.Int32(KW) + wid) * fx.Int32(KS) + frag_k

        a_rows = []
        for i in range_constexpr(MW):
            r = m0 + fx.Int32(i * MFMA_M) + frag_row
            r = (r < last).select(r, last)
            a_rows.append(r * fx.Int32(K) + k0)
        b_rows = [
            (n0 + fx.Int32(j * MFMA_N) + frag_row) * fx.Int32(K) + k0
            for j in range_constexpr(NSTEP)
        ]

        def load_step(koff):
            avals = [
                fx.ptr_load(aptr + fx.Int64(a_rows[i] + koff), result_type=bf16x8)
                for i in range_constexpr(MW)
            ]
            bvals = [
                fx.ptr_load(bptr + fx.Int64(b_rows[j] + koff), result_type=bf16x8)
                for j in range_constexpr(NSTEP)
            ]
            return avals, bvals

        def step(accs, koff, vals=None):
            avals, bvals = load_step(koff) if vals is None else vals
            out = list(accs)
            for i in range_constexpr(MW):
                for j in range_constexpr(NSTEP):
                    idx = i * NSTEP + j
                    out[idx] = rocdl.mfma_f32_16x16x32_bf16(
                        f32x4, [avals[i], bvals[j], out[idx], 0, 0, 0]
                    )
            return out

        accs = [fx.Vector.filled(4, 0.0, fx.Float32)] * (MW * NSTEP)
        if const_expr(OUTER == 1):
            vals = [load_step(fx.Int32(u * MFMA_K)) for u in range_constexpr(UNROLL)]
            if const_expr(FENCE):
                rocdl.sched_barrier(0)
            for u in range_constexpr(UNROLL):
                accs = step(accs, fx.Int32(u * MFMA_K), vals[u])
        else:
            for it, state in range(0, ITERS, UNROLL, init=list(accs)):
                cur = list(state)
                base = fx.Int32(it) * fx.Int32(MFMA_K)
                for u in range_constexpr(UNROLL):
                    cur = step(cur, base + fx.Int32(u * MFMA_K))
                results = yield cur
            accs = list(results)

        c_row = (lane // MFMA_N) * 4
        c_col = lane % MFMA_N
        wofs = wid * fx.Int32(TILE_ELEMS)
        for i in range_constexpr(MW):
            for j in range_constexpr(NSTEP):
                v = fx.Vector(accs[i * NSTEP + j])
                for e in range_constexpr(4):
                    off = (
                        wofs
                        + (fx.Int32(i * MFMA_M + e) + c_row) * fx.Int32(NL)
                        + c_col
                        + fx.Int32(j * MFMA_N)
                    )
                    fx.ptr_store(v[e], sptr + fx.Int64(off))
        gpu.barrier()

        def lds_reduce(vidx):
            eoff = vidx * fx.Int32(VEC)
            acc = fx.Vector(fx.ptr_load(sptr + fx.Int64(eoff), result_type=f32x4))
            for w in range_constexpr(1, KW):
                acc = acc + fx.Vector(
                    fx.ptr_load(
                        sptr + fx.Int64(eoff + fx.Int32(w * TILE_ELEMS)),
                        result_type=f32x4,
                    )
                )
            return acc

        def store_out(vidx, acc):
            le = vidx * fx.Int32(VEC)
            row = le // fx.Int32(NL)
            col = le % fx.Int32(NL)
            grow = m0 + row
            if (row < fx.Int32(ROWS)) & (grow < fx.Int32(M)):
                fx.ptr_store(
                    acc.truncf(bf16x4),
                    cptr + fx.Int64(grow * fx.Int32(N) + n0 + col),
                )

        def vidx_of(c):
            v = fx.Int32(c * THREADS) + tid
            if const_expr(GUARD):
                v = (v < fx.Int32(NUM_VECS)).select(v, fx.Int32(NUM_VECS - 1))
            return v

        own = [lds_reduce(vidx_of(c)) for c in range_constexpr(NCH)]

        if const_expr(not SPLIT):
            for c in range_constexpr(NCH):
                store_out(vidx_of(c), own[c])
        else:
            tile_plane = bx * fx.Int32(TILE_ELEMS)
            flag_off = fx.Int32(FLAG_BASE_BYTES) + bx * fx.Int32(FLAG_SLOTS * 8)
            ws_rsrc = _ws_rsrc(W, FLAG_BASE_BYTES)

            def live(c):
                # Lanes past the tile's last vector only clamp their LDS reads.
                return fx.Int32(c * THREADS) + tid < fx.Int32(NUM_VECS)

            if bk != fx.Int32(SK - 1):
                for c in range_constexpr(NCH):
                    eoff = (
                        bk * fx.Int32(PLANE) + tile_plane + vidx_of(c) * fx.Int32(VEC)
                    )
                    if const_expr(GUARD and (c + 1) * THREADS > NUM_VECS):
                        if live(c):
                            _store_partial(own[c], ws_rsrc, eoff)
                    else:
                        _store_partial(own[c], ws_rsrc, eoff)
                _wait_all()
                gpu.barrier()
                if tid == fx.Int32(0):
                    _flag_store(wbase, flag_off + bk * fx.Int32(8), MAGIC)
                    _wait_all()
            else:
                slot = (lane < fx.Int32(SK - 1)).select(lane, fx.Int32(SK - 2))
                if wid == fx.Int32(0):
                    while _flags_pending(
                        wbase, flag_off + slot * fx.Int32(8)
                    ) != fx.Int64(0):
                        _wait_all()
                gpu.barrier()

                def reduce_chunk(c):
                    eo = tile_plane + vidx_of(c) * fx.Int32(VEC)
                    parts = [
                        _load_partial(ws_rsrc, eo + fx.Int32(s * PLANE))
                        for s in range_constexpr(SK - 1)
                    ]
                    tot = parts[0]
                    for s in range_constexpr(1, SK - 1):
                        tot = tot + parts[s]
                    tot = tot + own[c]
                    store_out(vidx_of(c), tot)

                for c in range_constexpr(NCH):
                    if const_expr(GUARD and (c + 1) * THREADS > NUM_VECS):
                        if live(c):
                            reduce_chunk(c)
                    else:
                        reduce_chunk(c)
                if (wid == fx.Int32(0)) & (lane < fx.Int32(SK - 1)):
                    _flag_store(wbase, flag_off + lane * fx.Int32(8), 0)

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        W: fx.Tensor,
        stream: fx.Stream,
    ):
        gemm_n144_kernel(A, B, C, W).launch(
            grid=(GRID_T, SK, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch, WS_ELEMS


def _build_large(M, BM, WM, WN, SK, NBUF):
    """Row tiles staged by async buffer-to-LDS DMA through an NBUF-stage ring; row r
    keeps K chunk c in slot c ^ (r % CH) so fragment reads hit distinct banks. Split
    OWNER[f] sums fragment f over all splits in split order."""
    N = N_COLS
    K = K_DIM
    BK = LARGE_BK
    WAVES = WM * WN
    MA = BM // (MFMA_M * WM)
    NFR = N // MFMA_N
    NB = _ceil_div(NFR, WN)
    CH = BK // 8
    KSUB = BK // MFMA_K
    THREADS = WAVE * WAVES
    A_PER = BM * CH // THREADS
    B_PER = _ceil_div(N * CH, THREADS)
    assert A_PER * THREADS == BM * CH
    NT = K // BK // SK
    assert NT * BK * SK == K
    STAGE = (BM + N) * BK
    ROWS_PER = THREADS // CH
    GRID = _ceil_div(M, BM)
    OUT_VECS = BM * N // 8
    OCH = _ceil_div(OUT_VECS, THREADS)
    OGUARD = OCH * THREADS != OUT_VECS
    NACC = MA * NB
    FRAG = MFMA_M * MFMA_N
    PLANE = GRID * WAVES * NACC * FRAG
    OWNER = tuple(f * SK // NACC for f in range(NACC))
    # With one row tile per wave, direct element stores beat staging through LDS.
    STAGE_OUT = MA >= 2
    FLAG_BASE_BYTES = _ceil_div(SK * PLANE * 4, _FLAG_ALIGN) * _FLAG_ALIGN
    WS_ELEMS = (FLAG_BASE_BYTES + GRID * SK * SK * 8) // 4
    assert 1 < SK <= WAVE
    # Every split waits on all others, so all workgroups must be co-resident.
    assert GRID * SK <= _MAX_RESIDENT
    assert ROWS_PER % (WAVE // CH) == 0
    assert NBUF * STAGE * 2 <= _LDS_BYTES

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, NBUF * STAGE, 16]

    @flyc.kernel
    def gemm_n144_large(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor):
        f32x4 = fx.Vector.make_type(4, fx.Float32)
        bk = fx.Int32(fx.block_idx.y)
        bx = fx.Int32(fx.block_idx.x)
        kb = bk * fx.Int32(NT * BK)
        bf16x8 = fx.Vector.make_type(8, fx.BFloat16)
        bf16x4 = fx.Vector.make_type(4, fx.BFloat16)

        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % WAVE
        wid = tid // WAVE
        m0 = bx * fx.Int32(BM)

        aptr = fx.get_iter(fx.rocdl.make_buffer_tensor(A))
        bptr = fx.get_iter(fx.rocdl.make_buffer_tensor(B))
        cptr = fx.get_iter(fx.rocdl.make_buffer_tensor(C))
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        sptr = lds.buf.ptr

        slot = tid % fx.Int32(CH)
        trow = tid // fx.Int32(CH)
        a_g = []
        for j in range_constexpr(A_PER):
            r = trow + fx.Int32(j * ROWS_PER)
            g = slot ^ (r % fx.Int32(CH))
            gr = m0 + r
            gr = (gr < fx.Int32(M)).select(gr, fx.Int32(M - 1))
            a_g.append(gr * fx.Int32(K) + g * fx.Int32(8) + kb)
        b_g = []
        for j in range_constexpr(B_PER):
            r = trow + fx.Int32(j * ROWS_PER)
            if const_expr((j + 1) * ROWS_PER > N):
                r = (r < fx.Int32(N)).select(r, fx.Int32(N - 1))
            g = slot ^ (r % fx.Int32(CH))
            b_g.append(r * fx.Int32(K) + g * fx.Int32(8) + kb)

        frow = lane % fx.Int32(MFMA_M)
        fq = lane // fx.Int32(MFMA_M)
        if const_expr(WN == 1):
            mi = wid
            ni = fx.Int32(0)
        else:
            mi = wid // fx.Int32(WN)
            ni = wid % fx.Int32(WN)
        kofs = [
            frow * fx.Int32(BK)
            + ((fx.Int32(4 * t) + fq) ^ (frow % fx.Int32(CH))) * fx.Int32(8)
            for t in range_constexpr(KSUB)
        ]
        a_w = sptr + fx.Int64(mi * fx.Int32(MA * MFMA_M * BK))
        a_p = [a_w + fx.Int64(kofs[t]) for t in range_constexpr(KSUB)]
        # Past the last B fragment a wave rereads it and discards the result.
        b_base = []
        for j in range_constexpr(NB):
            f = ni * fx.Int32(NB) + fx.Int32(j)
            if const_expr(WN > 1 and (WN - 1) * NB + j >= NFR):
                f = (f < fx.Int32(NFR)).select(f, fx.Int32(NFR - 1))
            b_base.append(f * fx.Int32(MFMA_N * BK) + fx.Int32(BM * BK))
        b_p = [
            [sptr + fx.Int64(b_base[j] + kofs[t]) for j in range_constexpr(NB)]
            for t in range_constexpr(KSUB)
        ]

        def lread(buf, t):
            base = buf * STAGE
            avs = [
                fx.ptr_load(
                    a_p[t] + fx.Int64(base + i * MFMA_M * BK), result_type=bf16x8
                )
                for i in range_constexpr(MA)
            ]
            bvs = [
                fx.ptr_load(b_p[t][j] + fx.Int64(base), result_type=bf16x8)
                for j in range_constexpr(NB)
            ]
            return avs, bvs

        def compute(accs, buf):
            out = list(accs)
            cur = lread(buf, 0)
            for t in range_constexpr(KSUB):
                nxt = lread(buf, t + 1) if t + 1 < KSUB else None
                avs, bvs = cur
                for i in range_constexpr(MA):
                    for j in range_constexpr(NB):
                        out[i * NB + j] = rocdl.mfma_f32_16x16x32_bf16(
                            f32x4, [avs[i], bvs[j], out[i * NB + j], 0, 0, 0]
                        )
                cur = nxt
            return out

        def sync():
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()

        lds_ptr_ty = ir.Type.parse("!llvm.ptr<3>")
        a_rsrc = rocdl.get_buffer_rsrc(aptr)
        b_rsrc = rocdl.get_buffer_rsrc(bptr)
        lds_base = fx.Int32(fx.ptrtoint(sptr).ir_value())
        wid_u = fx.Int32(rocdl.readfirstlane(T.i32, _i32(wid)))
        wave_lds = lds_base + wid_u * fx.Int32(WAVE * _DMA_BYTES)
        a_vo = [_i32(a_g[j] * fx.Int32(2)) for j in range_constexpr(A_PER)]
        b_vo = [_i32(b_g[j] * fx.Int32(2)) for j in range_constexpr(B_PER)]

        def to_lds(rsrc, lds_off, voff, soff):
            lp = llvm.IntToPtrOp(lds_ptr_ty, _i32(wave_lds + fx.Int32(lds_off))).result
            rocdl_d.raw_ptr_buffer_load_async_lds(
                rsrc, lp, _i32(_DMA_BYTES), voff, soff, _i32(0), aux=_aux(0)
            )

        def dma(s):
            bb = (s % NBUF) * STAGE * 2
            so = _i32(s * BK * 2)
            for j in range_constexpr(A_PER):
                to_lds(a_rsrc, bb + j * ROWS_PER * BK * 2, a_vo[j], so)
            for j in range_constexpr(B_PER):
                b_off = bb + BM * BK * 2 + j * ROWS_PER * BK * 2
                if const_expr((j + 1) * ROWS_PER > N):
                    # Waves whose rows all lie past the last B row have nothing to stage.
                    if wid_u < fx.Int32((N - j * ROWS_PER) // (WAVE // CH)):
                        to_lds(b_rsrc, b_off, b_vo[j], so)
                else:
                    to_lds(b_rsrc, b_off, b_vo[j], so)
            rocdl.asyncmark()

        accs = [fx.Vector.filled(4, 0.0, fx.Float32)] * NACC
        for s in range_constexpr(min(NBUF - 1, NT)):
            dma(s)
        for s in range_constexpr(NT):
            rocdl.wait_asyncmark(min(s + NBUF - 1, NT) - s - 1)
            sync()
            if const_expr(s + NBUF - 1 < NT):
                dma(s + NBUF - 1)
            accs = compute(accs, s % NBUF)
        sync()

        fofs = (bx * fx.Int32(WAVES) + wid) * fx.Int32(NACC * FRAG) + lane * fx.Int32(4)
        flag_off = fx.Int32(FLAG_BASE_BYTES) + bx * fx.Int32(SK * SK * 8)
        wbase = fx.ptrtoint(fx.get_iter(W)).ir_value()
        ws_rsrc = _ws_rsrc(W, FLAG_BASE_BYTES)
        for f in range_constexpr(NACC):
            if bk != fx.Int32(OWNER[f]):
                eoff = bk * fx.Int32(PLANE) + fofs + fx.Int32(f * FRAG)
                _store_partial(fx.Vector(accs[f]), ws_rsrc, eoff)
        _wait_all()
        gpu.barrier()
        other = (bk == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
        peer = (lane < fx.Int32(SK)).select(lane, other)
        peer = (peer == bk).select(other, peer)
        if wid == fx.Int32(0):
            if (lane < fx.Int32(SK)) & (lane != bk):
                _flag_store(
                    wbase,
                    flag_off + (lane * fx.Int32(SK) + bk) * fx.Int32(8),
                    MAGIC,
                )
            while _flags_pending(
                wbase, flag_off + (bk * fx.Int32(SK) + peer) * fx.Int32(8)
            ) != fx.Int64(0):
                _wait_all()
            if (lane < fx.Int32(SK)) & (lane != bk):
                _flag_store(
                    wbase, flag_off + (bk * fx.Int32(SK) + lane) * fx.Int32(8), 0
                )
        gpu.barrier()

        for f in range_constexpr(NACC):
            o = OWNER[f]
            i, j = divmod(f, NB)
            cf = ni * fx.Int32(NB) + fx.Int32(j)
            if const_expr(WN > 1 and (WN - 1) * NB + j >= NFR):
                cf = (cf < fx.Int32(NFR)).select(cf, fx.Int32(NFR))
            if bk == fx.Int32(o):
                tot = None
                for sp in range_constexpr(SK):
                    if const_expr(sp == o):
                        part = fx.Vector(accs[f])
                    else:
                        part = _load_partial(
                            ws_rsrc, fofs + fx.Int32(sp * PLANE + f * FRAG)
                        )
                    tot = part if tot is None else tot + part
                v = tot.truncf(bf16x4)
                row = (
                    mi * fx.Int32(MA * MFMA_M) + fx.Int32(i * MFMA_M) + fq * fx.Int32(4)
                )
                col = cf * fx.Int32(MFMA_N) + frow
                if cf < fx.Int32(NFR):
                    for e in range_constexpr(4):
                        if const_expr(STAGE_OUT):
                            fx.ptr_store(
                                v[e],
                                sptr
                                + fx.Int64((row + fx.Int32(e)) * fx.Int32(N) + col),
                            )
                        else:
                            grow = m0 + row + fx.Int32(e)
                            if grow < fx.Int32(M):
                                fx.ptr_store(
                                    v[e], cptr + fx.Int64(grow * fx.Int32(N) + col)
                                )
        if const_expr(STAGE_OUT):
            # An output vector lies inside one fragment, so one split owns it whole.
            sync()
            for c in range_constexpr(OCH):
                vi = fx.Int32(c * THREADS) + tid
                if const_expr(OGUARD):
                    vi = (vi < fx.Int32(OUT_VECS)).select(vi, fx.Int32(OUT_VECS - 1))
                e0 = vi * fx.Int32(8)
                r = e0 // fx.Int32(N)
                cfi = (e0 % fx.Int32(N)) // fx.Int32(MFMA_N)
                wr = r // fx.Int32(MFMA_M)
                if const_expr(WN == 1):
                    jj = cfi
                else:
                    jj = cfi % fx.Int32(NB)
                ff = (wr % fx.Int32(MA)) * fx.Int32(NB) + jj
                mine = (ff * fx.Int32(SK)) // fx.Int32(NACC) == bk
                if mine & (m0 + r < fx.Int32(M)):
                    val = fx.ptr_load(sptr + fx.Int64(e0), result_type=bf16x8)
                    fx.ptr_store(val, cptr + fx.Int64(m0 * fx.Int32(N) + e0))

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        W: fx.Tensor,
        stream: fx.Stream,
    ):
        gemm_n144_large(A, B, C, W).launch(
            grid=(GRID, SK, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch, WS_ELEMS


# m -> (BM, WM, WN, SK, NBUF): rows per tile, wave grid, K splits, LDS ring stages.
_LARGE = types.MappingProxyType(
    {
        893: (32, 2, 2, 8, 4),
        2732: (80, 5, 1, 7, 4),
        9397: (160, 2, 2, 4, 3),
        16384: (128, 4, 1, 2, 4),
    }
)


@functools.cache
def _launch_for(shape, device):
    m = shape[0]
    lg = _LARGE.get(m)
    if lg is not None:
        return _build_large(m, *lg)
    return _build(m, *_pick(m))


def run(*, a, b, trans_b, bias, out_dtype, out):
    launch, ws_elems = _launch_for(tuple(a.shape), a.device)
    stream = fx.Stream(torch.cuda.current_stream(a.device).cuda_stream)
    if ws_elems:
        ws = torch.empty(ws_elems, dtype=torch.float32, device=a.device)
        launch(a, b, out, ws, stream)
    else:
        launch(a, b, out, out, stream)
