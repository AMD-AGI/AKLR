"""bf16 GEMM out = a @ b^T for small m in FlyDSL; at larger m the K splits of an N tile reduce
their f32 partials among themselves in a fixed order, so the result is bitwise reproducible.
"""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

N_DIM = 3584
K_DIM = 7168
WARP = 64
WAVES = 4
MFMA_DIM = 16
CHUNK_BYTES = 16  # one DMA lane, one split-K plane chunk
XCDS = 8
NUmUS = 256
LINE_BYTES = 128

# m -> (K splits, BLOCK_K, pipeline stages), raced cold (L2 + MALL flushed).
CONFIGS = types.MappingProxyType(
    {
        7: (1, 256, 8),
        14: (1, 256, 8),
        21: (4, 128, 4),
        28: (4, 128, 4),
        35: (4, 128, 4),
        42: (4, 128, 4),
        49: (4, 128, 3),
        56: (4, 128, 3),
        70: (4, 128, 4),
        84: (4, 128, 4),
        98: (4, 128, 3),
    }
)

# split-K m whose splits poll tagged planes instead of ready flags (raced per m)
TAGGED_PLANES = (21, 28, 35, 42, 49, 56)
# m whose main loop spreads the next stage's DMA over the current stage's MFMA steps (raced per m)
DMA_INTERLEAVE = (70, 84, 98)

_MAGIC = 0x5A17C0DE
_SPLIT_TAG = 1 << 16
_TILE_TAG = 1 << 7
_READER_TAG = 1 << 8
# Polled loads carry sc1 to miss the CU's L1 and read the XCD's L2, where all splits of a tile
# store; plane loads after a flag poll need not, as the reading CU never cached those lines.
_LD_AUX = 16
_PLD_AUX = 0
# a reducer not released by then writes NaN instead of hanging
_MAX_POLLS = 1 << 16
_OOB = 0x7FFFFFC0


def _aux(v):
    return ir.IntegerAttr.get(T.i32, v)


def _c32(v):
    return arith.constant(v, type=T.i32)


def _make_rsrc(addr_i64, num_records_i64):
    base_ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), as_ir_value(addr_i64)).result
    return rocdl_d.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"),
        base_ptr,
        arith.constant(0, type=T.i16),
        as_ir_value(num_records_i64),
        _c32((7 << 12) | (4 << 15)),
    ).result


def _i32(v):
    return arith.index_cast(T.i32, v)


def _shl(x, n):
    return std_arith.ShLIOp(x, _c32(n)).result


def _shr(x, n):
    return std_arith.ShRUIOp(x, _c32(n)).result


def _or(a, b):
    return std_arith.OrIOp(a, b).result


def _and(x, c):
    return std_arith.AndIOp(x, _c32(c)).result


def _pack24(v4f32, tag):
    """Four f32 rounded to nearest even to 24-bit floats, packed in three dwords, then the tag."""
    u = llvm.BitcastOp(T.vec(4, T.i32), v4f32).result
    ts = []
    for i in range(4):
        x = llvm.ExtractElementOp(u, _c32(i)).result
        r = std_arith.AddIOp(
            std_arith.AddIOp(x, _c32(0x7F)).result, _and(_shr(x, 8), 1)
        ).result
        ts.append(_shr(r, 8))
    d0 = _or(ts[0], _shl(ts[1], 24))
    d1 = _or(_shr(ts[1], 8), _shl(ts[2], 16))
    d2 = _or(_shr(ts[2], 16), _shl(ts[3], 8))
    out = llvm.UndefOp(T.vec(4, T.i32)).result
    for i, d in enumerate((d0, d1, d2, tag)):
        out = llvm.InsertElementOp(out, d, _c32(i)).result
    return out


def _unpack24(v4i32):
    d = [llvm.ExtractElementOp(v4i32, _c32(i)).result for i in range(3)]
    u = [
        _shl(d[0], 8),
        _or(_and(_shr(d[0], 16), 0xFF00), _shl(d[1], 16)),
        _or(_and(_shr(d[1], 8), 0xFFFF00), _shl(d[2], 24)),
        _and(d[2], -256),
    ]
    out = llvm.UndefOp(T.vec(4, T.i32)).result
    for i in range(4):
        out = llvm.InsertElementOp(out, u[i], _c32(i)).result
    return llvm.BitcastOp(T.vec(4, T.f32), out).result


def _lds_ptr(addr_i64):
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), as_ir_value(addr_i64)).result


@functools.cache
def _compile(m: int):
    key = min((c for c in CONFIGS if c >= m), default=max(CONFIGS))
    KS, BLOCK_K, STAGES = CONFIGS[key]
    SPLIT = KS > 1
    TAGD = key in TAGGED_PLANES
    INTERLEAVE = key in DMA_INTERLEAVE
    BT = WAVES * WARP
    KB16 = BLOCK_K * 2 // CHUNK_BYTES  # chunks per tile row
    ROW_BYTES = BLOCK_K * 2
    TILE_M = -(-m // MFMA_DIM) * MFMA_DIM
    while (TILE_M * KB16) % BT:
        TILE_M += MFMA_DIM
    # Split-K waves own one MFMA column each over the whole stage K; otherwise the waves split K and
    # the tile keeps N_DIM // NUmUS valid columns, one tile per CU.
    NW = WAVES if SPLIT else 1
    TILE_N = NW * MFMA_DIM
    TNV = TILE_N if SPLIT else N_DIM // NUmUS
    N_TILES = N_DIM // TNV
    GRID = N_TILES * KS
    assert N_DIM % TNV == 0 and N_TILES % XCDS == 0 and N_TILES <= _READER_TAG
    assert (TILE_N * KB16) % BT == 0
    # A DMA instructions whose rows all lie past m are not issued (uniform over waves)
    A_CNT = min(TILE_M * KB16 // BT, -(-m * KB16 // BT))
    B_CNT = TILE_N * KB16 // BT
    WAIT = A_CNT + B_CNT
    assert (STAGES - 2) * WAIT < 63
    K_LOOPS = K_DIM // (KS * BLOCK_K)
    assert K_LOOPS >= STAGES
    KWK = WAVES // NW  # waves along K
    K_SLICE = BLOCK_K // KWK
    WK_STEPS = K_SLICE // 32
    M_STEPS = TILE_M // MFMA_DIM
    A_STAGE = TILE_M * ROW_BYTES
    STAGE_BYTES = A_STAGE + TILE_N * ROW_BYTES
    C_STRIDE = TILE_N + 4  # f32 per scratch row; the pad spreads rows over banks
    LDS_BYTES = max(STAGES * STAGE_BYTES, KWK * TILE_M * C_STRIDE * 4)
    assert LDS_BYTES <= 160 * 1024

    # Split-K planes are tile-major [KS][N tile][half][m][VPRW] chunks, half h holding columns
    # 8i + 4h .. + 4, so every plane access covers whole cache lines.
    VPRW = TILE_N // 8
    TILE_BYTES = m * TILE_N * 4
    WL_HALF = TILE_BYTES // 2
    PLANE_BYTES = N_TILES * TILE_BYTES
    FLAG_OFF = KS * PLANE_BYTES
    WS_WORDS = (FLAG_OFF + N_TILES * LINE_BYTES) // 4 if SPLIT else 0
    PLANE_OOB = _OOB - FLAG_OFF - 2 * WL_HALF
    RS_R = (m + KS - 1) // KS  # output rows each split reduces
    if SPLIT:
        assert KS == 4 and (m < _TILE_TAG or not TAGD)
        assert RS_R * VPRW <= BT
        assert ((KS - 1) * RS_R + BT // VPRW) * C_STRIDE * 4 <= LDS_BYTES

    def _count_tags(w_rsrc, base_i32, key_i32):
        """Number of splits sp whose word at base + 4 * sp holds MAGIC ^ sp * SPLIT_TAG ^ key."""
        words = rocdl_d.RawPtrBufferLoadOp(
            T.vec(KS, T.i32), w_rsrc, as_ir_value(base_i32), _c32(0), aux=_aux(_LD_AUX)
        ).result
        magic_u = std_arith.XOrIOp(_c32(_MAGIC), as_ir_value(key_i32)).result
        cnt = None
        for sp in range(KS):
            v = llvm.ExtractElementOp(words, _c32(sp)).result
            want = std_arith.XOrIOp(magic_u, _c32(sp * _SPLIT_TAG)).result
            eq = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, v, want).result
            c = std_arith.ExtUIOp(T.i32, eq).result
            cnt = c if cnt is None else std_arith.AddIOp(cnt, c).result
        return cnt

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, LDS_BYTES // 2, 16]

    @flyc.kernel(known_block_size=[BT, 1, 1])
    def gemm_n3584_k7168_kernel(
        C: fx.Pointer,
        W: fx.Pointer,
        A: fx.Pointer,
        B: fx.Pointer,
    ):
        lds = fx.SharedAllocator().allocate(SharedStorage)
        lds_base = fx.Int64(fx.ptrtoint(lds.buf.peek().ptr))

        tid = fx.thread_idx.x
        wid = tid // WARP
        lane = tid % WARP
        bid = fx.Index(fx.block_idx.x)
        w_rsrc = _make_rsrc(fx.Int64(fx.ptrtoint(W)), fx.Int64(WS_WORDS * 4))
        # Workgroup i runs on XCD i % XCDS: all K splits of an N tile share an XCD and its L2.
        j = bid // XCDS
        ks = j % KS
        n_tile = (j // KS) * XCDS + bid % XCDS
        k_base = ks * (K_DIM // KS * 2)
        if const_expr(SPLIT):
            plane_bytes = fx.Int64(PLANE_BYTES)
            c_rsrc = _make_rsrc(
                fx.Int64(fx.ptrtoint(W))
                + plane_bytes * fx.Int64(arith.index_cast(T.i64, ks)),
                plane_bytes,
            )
        n_off = n_tile * TNV

        def out_rsrc():
            return _make_rsrc(fx.Int64(fx.ptrtoint(C)), fx.Int64(m * N_DIM * 2))

        a_rsrc = _make_rsrc(fx.Int64(fx.ptrtoint(A)), fx.Int64(m * K_DIM * 2))
        b_rsrc = _make_rsrc(fx.Int64(fx.ptrtoint(B)), fx.Int64(N_DIM * K_DIM * 2))

        warp_off = rocdl.readfirstlane(
            T.i64, arith.index_cast(T.i64, fx.Index(wid) * (WARP * CHUNK_BYTES))
        )

        # Per-thread global byte offsets (excluding the K offset) of each DMA chunk.
        a_goff = []
        for i in range_constexpr(A_CNT):
            g = BT * i + tid
            row = g // KB16
            ch = (g % KB16) ^ (row % KB16)
            a_goff.append(
                _i32(fx.Index(row) * (K_DIM * 2) + fx.Index(ch) * CHUNK_BYTES + k_base)
            )

        b_goff = []
        for i in range_constexpr(B_CNT):
            g = BT * i + tid
            row = g // KB16
            ch = (g % KB16) ^ (row % KB16)
            bo = _i32(
                (n_off + fx.Index(row)) * (K_DIM * 2)
                + fx.Index(ch) * CHUNK_BYTES
                + k_base
            )
            if const_expr(TNV < TILE_N):
                bo = arith.select(
                    arith.cmpi(arith.CmpIPredicate.ult, fx.Index(row), fx.Index(TNV)),
                    bo,
                    fx.Int32(_OOB - K_DIM * 2),
                )
            b_goff.append(bo)

        def dma(rsrc, lds_ptr, goff, pol="sc0"):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, goff, rsrc],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen "
                + pol
                + " lds",
                "s,v,s",
                has_side_effects=True,
            )

        def stage_base_of(stage):
            return lds_base + fx.Int64(
                arith.index_cast(T.i64, fx.Index(stage) * STAGE_BYTES)
            )

        def issue_list(kt, stage):
            """One emitter per DMA instruction of a stage (A first, then B)."""
            k_off_bytes_i32 = kt * fx.Int32(BLOCK_K * 2)
            stage_base = stage_base_of(stage)
            a_base = _lds_ptr(stage_base + fx.Int64(warp_off))
            b_base = _lds_ptr(stage_base + fx.Int64(A_STAGE) + fx.Int64(warp_off))

            def em_a(i):
                def f():
                    p = llvm.GEPOp(
                        a_base.type, a_base, [], [i * BT * CHUNK_BYTES], T.i8, None
                    ).result
                    dma(a_rsrc, p, as_ir_value(a_goff[i] + k_off_bytes_i32))

                return f

            def em_b(i):
                def f():
                    p = llvm.GEPOp(
                        b_base.type, b_base, [], [i * BT * CHUNK_BYTES], T.i8, None
                    ).result
                    # B is read once per call: stream it (nt) instead of keeping it in cache
                    dma(
                        b_rsrc,
                        p,
                        as_ir_value(b_goff[i] + k_off_bytes_i32),
                        pol="sc0 nt",
                    )

                return f

            return [em_b(i) for i in range(B_CNT)] + [em_a(i) for i in range(A_CNT)]

        def issue_stage(kt, stage):
            for f in issue_list(kt, stage):
                f()

        def barrier(vmcnt):
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier",
                "",
                has_side_effects=True,
            )

        # LDS read offsets (bytes, within a stage) for the MFMA operands.
        lrow = lane % MFMA_DIM
        lk = lane // MFMA_DIM
        wk = wid % KWK
        wn = wid // KWK
        b_roff = []
        a_roff = []
        for kk in range_constexpr(WK_STEPS):
            chunk = wk * (K_SLICE // 8) + kk * 4 + lk
            r = wn * MFMA_DIM + lrow
            b_roff.append(A_STAGE + r * ROW_BYTES + (chunk ^ (r % KB16)) * CHUNK_BYTES)
            offs = []
            for mi in range_constexpr(M_STEPS):
                r = mi * MFMA_DIM + lrow
                offs.append(r * ROW_BYTES + (chunk ^ (r % KB16)) * CHUNK_BYTES)
            a_roff.append(offs)

        vec8_bf16 = T.vec(8, T.bf16)
        vec4_f32 = T.vec(4, T.f32)

        def lds_load(addr_i64, ty, alignment=16):
            return llvm.LoadOp(ty, _lds_ptr(addr_i64), alignment=alignment).result

        def lds_at(base, off):
            return base + fx.Int64(arith.index_cast(T.i64, fx.Index(off)))

        def compute_stage(stage, accs, ems=()):
            stage_base = stage_base_of(stage)
            new = list(accs)
            n_em = len(ems)
            for kk in range_constexpr(WK_STEPS):
                bf = lds_load(lds_at(stage_base, b_roff[kk]), vec8_bf16)
                afs = []
                for mi in range_constexpr(M_STEPS):
                    afs.append(lds_load(lds_at(stage_base, a_roff[kk][mi]), vec8_bf16))
                rocdl.sched_barrier(0)
                for f in ems[kk * n_em // WK_STEPS : (kk + 1) * n_em // WK_STEPS]:
                    f()
                if const_expr(n_em > 0):
                    rocdl.sched_barrier(0)
                for mi in range_constexpr(M_STEPS):
                    new[mi] = rocdl.mfma_f32_16x16x32_bf16(
                        vec4_f32, [afs[mi], bf, new[mi], 0, 0, 0]
                    )
            return new

        def hot_loop_scheduler():
            for _ in range_constexpr(WAIT):
                rocdl.sched_vmem(1)
            for _ in range_constexpr(WK_STEPS):
                rocdl.sched_dsrd(1 + M_STEPS)
                rocdl.sched_mfma(M_STEPS)
            rocdl.sched_barrier(0)

        accs = [arith.constant_vector(0.0, vec4_f32)] * M_STEPS

        for s in range_constexpr(STAGES - 1):
            issue_stage(fx.Int32(s), s)
        rocdl.sched_barrier(0)

        init_state = [fx.Int32(0), arith.constant(0, index=True)] + accs
        for _, state in range(0, K_LOOPS - (STAGES - 1), 1, init=init_state):
            k_off = state[0]
            cur = fx.Index(state[1])
            cs = state[2:]
            nxt = (cur + 1) % STAGES
            wr = (cur + STAGES - 1) % STAGES
            barrier((STAGES - 2) * WAIT)
            if const_expr(INTERLEAVE):
                cs_new = compute_stage(
                    cur, cs, issue_list(k_off + fx.Int32(STAGES - 1), wr)
                )
                rocdl.sched_barrier(0)
            else:
                issue_stage(k_off + fx.Int32(STAGES - 1), wr)
                cs_new = compute_stage(cur, cs)
                hot_loop_scheduler()
            results = yield [k_off + fx.Int32(1), nxt] + cs_new
        cur = fx.Index(results[1])
        accs = results[2:]
        for s in range_constexpr(STAGES - 1):
            barrier((STAGES - 2 - s) * WAIT)
            accs = compute_stage(cur, accs)
            cur = (cur + 1) % STAGES

        # Per-wave f32 partials -> LDS scratch [wave][row][C_STRIDE].
        barrier(0)
        for mi in range_constexpr(M_STEPS):
            val = as_ir_value(accs[mi])
            for i in range_constexpr(4):
                row = mi * MFMA_DIM + lk * 4 + i
                off = ((wk * TILE_M + row) * C_STRIDE + wn * MFMA_DIM + lrow) * 4
                v = llvm.ExtractElementOp(val, _c32(i)).result
                llvm.StoreOp(v, _lds_ptr(lds_at(lds_base, off)), alignment=4)
        barrier(0)

        if const_expr(not SPLIT):
            # Fixed-order sum over the K waves of the TNV valid columns, two at a time.
            PPR = TNV // 2
            assert TILE_M * PPR <= BT
            orow = tid // PPR
            pc = (tid % PPR) * 2
            tot = None
            for w in range_constexpr(KWK):
                off = (
                    (fx.Index(w * TILE_M) + fx.Index(orow)) * C_STRIDE + fx.Index(pc)
                ) * 4
                v = lds_load(lds_at(lds_base, off), T.vec(2, T.f32), alignment=8)
                tot = v if tot is None else std_arith.AddFOp(tot, v).result
            out = std_arith.TruncFOp(T.vec(2, T.bf16), tot).result
            ok = arith.cmpi(
                arith.CmpIPredicate.ult, fx.Index(tid), fx.Index(TILE_M * PPR)
            )
            c_off = _i32((fx.Index(orow) * N_DIM + n_off + fx.Index(pc)) * 2)
            c_off = arith.select(ok, c_off, fx.Int32(_OOB))
            rocdl_d.RawPtrBufferStoreOp(out, out_rsrc(), as_ir_value(c_off), _c32(0))

        else:
            # This split's plane, without the rows it reduces itself (those stay in LDS).
            OUT_VECS = TILE_M * VPRW
            if const_expr(TAGD):
                wtag = std_arith.XOrIOp(
                    _c32(_MAGIC),
                    as_ir_value(_i32(ks * _SPLIT_TAG + n_tile * _TILE_TAG + m)),
                ).result
            for p in range_constexpr((OUT_VECS + BT - 1) // BT):
                t = tid + p * BT
                t_c = t % OUT_VECS
                orow = t_c // VPRW
                ocol = (t_c % VPRW) * 8
                parts = [
                    lds_load(
                        lds_at(lds_base, (orow * C_STRIDE + ocol + h * 4) * 4), vec4_f32
                    )
                    for h in range(2)
                ]
                ok = arith.cmpi(
                    arith.CmpIPredicate.ult, fx.Index(t), fx.Index(OUT_VECS)
                )
                c_off = _i32(
                    n_tile * TILE_BYTES
                    + (fx.Index(orow) * VPRW + fx.Index(ocol) // 8) * CHUNK_BYTES
                )
                ok = arith.select(
                    arith.cmpi(arith.CmpIPredicate.ult, fx.Index(orow), fx.Index(m)),
                    ok,
                    False,
                )
                own = arith.select(
                    arith.cmpi(arith.CmpIPredicate.uge, fx.Index(orow), ks * RS_R),
                    arith.cmpi(
                        arith.CmpIPredicate.ult, fx.Index(orow), ks * RS_R + RS_R
                    ),
                    False,
                )
                ok = arith.select(own, False, ok)
                c_off = arith.select(ok, c_off, fx.Int32(PLANE_OOB))
                for h in range_constexpr(2):
                    rocdl_d.RawPtrBufferStoreOp(
                        _pack24(parts[h], wtag) if TAGD else parts[h],
                        c_rsrc,
                        as_ir_value(c_off + fx.Int32(WL_HALF * h)),
                        _c32(0),
                    )

            if const_expr(not TAGD):
                # Partials must land before the ready flags go up; word r * KS + sp of the tile's
                # flag line is split sp's ready flag for reader split r.
                barrier(0)
                line = _i32(n_tile * LINE_BYTES + FLAG_OFF)
                if tid < fx.Int32(KS):
                    tag = std_arith.XOrIOp(
                        _c32(_MAGIC),
                        as_ir_value(
                            _i32(ks * _SPLIT_TAG + n_tile + fx.Index(tid) * _READER_TAG)
                        ),
                    ).result
                    rocdl_d.RawPtrBufferStoreOp(
                        tag,
                        w_rsrc,
                        as_ir_value(line + _i32((fx.Index(tid) * KS + ks) * 4)),
                        _c32(0),
                    )
                my_line = line + _i32(ks * (KS * 4))
                my_key = _i32(n_tile + ks * _READER_TAG)
                nready = fx.Int32(_count_tags(w_rsrc, my_line, my_key))
                polls = fx.Int32(0)
                while (nready != fx.Int32(KS)) & (polls < fx.Int32(_MAX_POLLS)):
                    rocdl_d.s_sleep(1)
                    nready = fx.Int32(_count_tags(w_rsrc, my_line, my_key))
                    polls = polls + fx.Int32(1)
                llvm.InlineAsmOp(None, [], "", "~{memory}", has_side_effects=True)
                ready = arith.cmpi(arith.CmpIPredicate.eq, nready, fx.Int32(KS))

            # Split ks sums rows [ks * RS_R, (ks + 1) * RS_R) of the tile over planes 0..KS-1, its
            # own term taken from LDS.
            nan4 = arith.constant_vector(float("nan"), vec4_f32)
            row = ks * RS_R + fx.Index(tid // VPRW)
            col = n_off + fx.Index((tid % VPRW) * 8)
            ok = arith.select(
                arith.cmpi(arith.CmpIPredicate.ult, row, fx.Index(m)),
                arith.cmpi(
                    arith.CmpIPredicate.ult, fx.Index(tid // VPRW), fx.Index(RS_R)
                ),
                False,
            )
            w_off_v = _i32(
                n_tile * TILE_BYTES + (row * VPRW + fx.Index(tid % VPRW)) * CHUNK_BYTES
            )
            w_off = arith.select(ok, w_off_v, fx.Int32(PLANE_OOB))
            st_off = arith.select(ok, _i32((row * N_DIM + col) * 2), fx.Int32(_OOB))
            own_v = []
            for h in range_constexpr(2):
                off = (row * C_STRIDE + fx.Index((tid % VPRW) * 8 + h * 4)) * 4
                own_v.append(lds_load(lds_at(lds_base, off), vec4_f32))
            offs = []
            owns = []
            for sp in range_constexpr(KS):
                is_own = arith.cmpi(arith.CmpIPredicate.eq, ks, fx.Index(sp))
                sp_off = arith.select(
                    is_own, fx.Int32(PLANE_OOB), w_off + fx.Int32(sp * PLANE_BYTES)
                )
                for h in range_constexpr(2):
                    offs.append(sp_off + fx.Int32(WL_HALF * h))
                    owns.append(is_own)

            if const_expr(TAGD):
                # No ready flags: each chunk's tag names its writer, so the reader polls the chunks.
                skips = [arith.select(ok, owns[i], True) for i in range(KS * 2)]
                exps = [
                    std_arith.XOrIOp(
                        _c32(_MAGIC),
                        as_ir_value(
                            _i32(n_tile * _TILE_TAG + (i // 2 * _SPLIT_TAG + m))
                        ),
                    ).result
                    for i in range(KS * 2)
                ]

                def load_all():
                    return tuple(
                        rocdl_d.RawPtrBufferLoadOp(
                            T.vec(4, T.i32),
                            w_rsrc,
                            as_ir_value(o),
                            _c32(0),
                            aux=_aux(_LD_AUX),
                        ).result
                        for o in offs
                    )

                def count_bad(vals):
                    cnt = None
                    for i in range_constexpr(len(vals)):
                        tg = llvm.ExtractElementOp(vals[i], _c32(3)).result
                        good = std_arith.CmpIOp(
                            std_arith.CmpIPredicate.eq, tg, exps[i]
                        ).result
                        good = std_arith.OrIOp(good, as_ir_value(skips[i])).result
                        g = std_arith.ExtUIOp(T.i32, good).result
                        cnt = g if cnt is None else std_arith.AddIOp(cnt, g).result
                    return fx.Int32(std_arith.SubIOp(_c32(len(vals)), cnt).result)

                l0, l1, l2, l3, l4, l5, l6, l7 = load_all()
                nbad = count_bad((l0, l1, l2, l3, l4, l5, l6, l7))
                polls = fx.Int32(0)
                while (nbad != fx.Int32(0)) & (polls < fx.Int32(_MAX_POLLS)):
                    rocdl_d.s_sleep(1)
                    l0, l1, l2, l3, l4, l5, l6, l7 = load_all()
                    nbad = count_bad((l0, l1, l2, l3, l4, l5, l6, l7))
                    polls = polls + fx.Int32(1)
                ready = arith.cmpi(arith.CmpIPredicate.eq, nbad, fx.Int32(0))
                terms = [_unpack24(v) for v in (l0, l1, l2, l3, l4, l5, l6, l7)]
            else:
                terms = [
                    rocdl_d.RawPtrBufferLoadOp(
                        vec4_f32, w_rsrc, as_ir_value(o), _c32(0), aux=_aux(_PLD_AUX)
                    ).result
                    for o in offs
                ]
            vals = [
                std_arith.SelectOp(
                    as_ir_value(owns[i]), as_ir_value(own_v[i % 2]), terms[i]
                ).result
                for i in range(KS * 2)
            ]
            halves = []
            for h in range_constexpr(2):
                tot = vals[h]
                for sp in range_constexpr(1, KS):
                    tot = std_arith.AddFOp(tot, vals[sp * 2 + h]).result
                tot = std_arith.SelectOp(
                    as_ir_value(ready), tot, as_ir_value(nan4)
                ).result
                halves.append(tot)
            full = llvm.ShuffleVectorOp(
                T.vec(8, T.f32), halves[0], halves[1], [0, 1, 2, 3, 4, 5, 6, 7]
            ).result
            out = std_arith.TruncFOp(vec8_bf16, full).result
            rocdl_d.RawPtrBufferStoreOp(out, out_rsrc(), as_ir_value(st_off), _c32(0))
            # Consumed: clear the tags or flags for the next call.
            if const_expr(TAGD):
                for o in offs:
                    rocdl_d.RawPtrBufferStoreOp(
                        _c32(0), w_rsrc, as_ir_value(o + fx.Int32(12)), _c32(0)
                    )
            else:
                barrier(63)
                if tid < fx.Int32(KS):
                    rocdl_d.RawPtrBufferStoreOp(
                        _c32(0),
                        w_rsrc,
                        as_ir_value(my_line + _i32(fx.Index(tid) * 4)),
                        _c32(0),
                    )

    @flyc.jit
    def launch(
        C: fx.Pointer,
        W: fx.Pointer,
        A: fx.Pointer,
        B: fx.Pointer,
        stream: fx.Stream,
    ):
        gemm_n3584_k7168_kernel(C, W, A, B).launch(
            grid=(GRID, 1, 1),
            block=(BT, 1, 1),
            stream=stream,
        )

    return launch, WS_WORDS


def _ptr(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr())


def run(*, a, b, trans_b, bias, out_dtype, out):
    launch, ws_words = _compile(a.shape[0])
    ws = (
        torch.empty((ws_words,), dtype=torch.float32, device=a.device)
        if ws_words
        else out
    )
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    launch(_ptr(out), _ptr(ws), _ptr(a), _ptr(b), stream)
