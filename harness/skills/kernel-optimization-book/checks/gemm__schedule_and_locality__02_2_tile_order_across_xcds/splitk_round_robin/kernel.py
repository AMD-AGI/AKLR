"""FlyDSL bf16 GEMM out[m, _N] = a[m, _K] @ b[_N, _K]^T without atomics.

A and B tiles stream into LDS through buffer_load ... lds DMA over a multi-stage
pipeline, and MFMA 16x16x32 accumulates in fp32. Small m splits K across
workgroups: splits write fp32 fragments to a workspace and raise flags, and a
flag-gated reducer (the last split, every split for a slice, or dedicated reducer
workgroups dispatched after all producers) sums the partials in fixed order before
it rounds once to bf16."""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 2112
_K = 7168

# m upper bound -> (tile_m, tile_n, m_warps, n_warps, stages, split_k[, bk, dist_fold, xcd_remap,
#                   b_cache_policy, red_k, lds_pad_bytes])
# dist_fold: True -> every split stores its partial and reduces 1/split_k of the tile in
# fixed order; "red" -> every split stores its partial and flags each fragment, and
# reducer workgroups launched after the producers (red_k waves each, one fragment per
# wave where the grid allows) sum the splits in fixed order; False -> the last split
# waits on the others and reduces the whole tile.
# xcd_remap (split_k 1): each XCD takes a contiguous run of tiles for L2 reuse.
# b_cache_policy: small m reads B once, so its loads stream past the caches (nt).
# A row may instead hold a tuple of split-K-1 segments; the 13th field of a segment is its
# first row and the 14th of the first segment its row count (whole blocks). The segments
# are cut into rounds of at most 253 tiles that one persistent launch runs in turn: each
# workgroup takes its tile of every round, so no CU waits for a launch boundary.
_NT = "sc0 nt"
_RED = "red"
_CONFIGS = types.MappingProxyType(
    {
        16: (16, 64, 1, 2, 7, 7, 64, False, False, _NT),
        32: (32, 64, 1, 4, 6, 7, 64, False, False, _NT),
        48: (48, 64, 1, 2, 7, 7, 64, _RED, False, _NT, 2),
        64: (64, 64, 2, 2, 8, 7, 64, _RED, False, _NT, 4),
        96: (96, 64, 2, 2, 5, 7, 64, _RED, False, _NT, 4),
        112: (128, 64, 2, 2, 4, 7, 64, _RED, False, _NT, 4),
        960: (192, 192, 2, 4, 3, 4, 64, True),
        4096: (128, 192, 2, 4, 3, 1, 64, False, True),
        # one round of 253 tiles of 416 rows: each CU streams 416+192 rows of A and B
        # per K step once instead of (224+192) + (192+192) over two rounds; the DMA fill
        # rate per CU is the bound, so fewer bytes per CU is less time. 2 stages fit LDS.
        12288: (416, 192, 2, 4, 2, 1, 64, False, True, "sc0"),
        # two rounds of large tiles (fewer A+B bytes per CU); m=16384 runs the exact
        # 256 x (384 + 320)-row schedule of _balanced_rounds
        1 << 30: (
            (384, 192, 2, 4, 2, 1, 64, False, True, "sc0", 2, 0, 0, 23 * 384),
            (352, 192, 2, 4, 2, 1, 64, False, True, "sc0", 2, 0, 23 * 384),
        ),
    }
)

_MAGIC = 0x5A17C0DE
_SPLIT_TAG = 1 << 16
_SC01 = 17  # sc0 | sc1: device-coherent access that bypasses the non-coherent caches
_MAX_POLLS = 1 << 16
_FLAG_LINE = 32  # dwords per tile: one 128 B line


def _as_i32(v):
    if isinstance(v, int):
        return fx.arith.constant(v)
    v = fx.arith.unwrap(v)
    t = v.type
    if isinstance(t, ir.IntegerType):
        if t.width == 32:
            return v
        if t.width > 32:
            return std_arith.TruncIOp(T.i32, v).result
        return std_arith.ExtSIOp(T.i32, v).result
    return std_arith.IndexCastOp(T.i32, v).result


def _rsrc(tensor, num_records_bytes):
    buf = rocdl.make_buffer_tensor(
        tensor, max_size=False, num_records_bytes=num_records_bytes
    )
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _aux(v):
    return ir.IntegerAttr.get(T.i32, v)


def _bload(res_ty, rsrc, byte_off, aux=0):
    return rocdl_d.RawPtrBufferLoadOp(
        res_ty, rsrc, _as_i32(byte_off), fx.arith.constant(0), aux=_aux(aux)
    ).result


def _bstore(data, rsrc, byte_off, aux=0):
    rocdl_d.RawPtrBufferStoreOp(
        fx.arith.unwrap(data),
        rsrc,
        _as_i32(byte_off),
        fx.arith.constant(0),
        aux=_aux(aux),
    )


def _lds_ptr(addr_i64):
    v = fx.arith.unwrap(addr_i64)
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), v).result


def _gep(base_ptr, byte_offset=None, static_byte_offset=0):
    base_ptr = fx.arith.unwrap(base_ptr)
    i8 = ir.IntegerType.get_signless(8)
    if byte_offset is None:
        return llvm.GEPOp(
            base_ptr.type, base_ptr, [], [int(static_byte_offset)], i8, None
        ).result
    off = fx.arith.unwrap(byte_offset)
    return llvm.GEPOp(base_ptr.type, base_ptr, [off], [-(2**31)], i8, None).result


@functools.cache
def _launcher(m):
    cfg = _CONFIGS[min(bound for bound in _CONFIGS if m <= bound)]
    segs = cfg if isinstance(cfg[0], tuple) else (cfg,)
    if len(segs) > 1 and m <= segs[0][13]:
        segs = ((segs[0][:13]),)
    if len(segs) > 1:
        # one launch: every workgroup runs its tile of each round in turn
        rounds = []
        for i, seg in enumerate(segs):
            bm, row0 = seg[0], seg[12]
            end = row0 + seg[13] if len(seg) > 13 else m
            per = (256 // (_N // seg[1])) * bm  # rows per full round
            r = row0
            while r < end:
                rows = min(per, end - r)
                tiles = (rows + bm - 1) // bm * (_N // seg[1])
                rounds.append((bm, tiles, 0, ((0, _N // seg[1], 0, r, 0, _N // seg[1]),)))
                r += rows
        s0 = segs[0]
        bal = _balanced_rounds(m, s0[1])
        if bal is not None:
            rounds = bal
        return (_build_persistent(m, tuple(rounds), s0[1], s0[2], s0[3], s0[4], s0[6], s0[9]),)
    return tuple(_build(m, *seg) for seg in segs)


def _balanced_rounds(m, BN):
    """m=16384: 256 workgroups x (one 384-row + one 320-row tile) cover the output
    exactly (6x + 5y = 256 rows-of-64 per column). Columns 0-5 hold 21 blocks of 384
    then 26 of 320; columns 6-10 hold 26 of 384 then 20 of 320. A round is (tile_m,
    tiles, t offset, pieces); a piece (t0, ncols, col0, row_base, delta, dcol) maps
    tile t >= t0 to column col0 + (t-t0) % ncols and row
    row_base + (t-t0) // ncols * tile_m (+delta in columns >= dcol)."""
    nb = _N // BN
    if m != 16384 or nb != 11:
        return None
    p384 = ((0, 11, 0, 0, 0, nb), (231, 5, 6, 21 * 384, 0, nb))
    p320 = ((0, 11, 0, 21 * 384, (26 - 21) * 384, 6), (220, 6, 0, 21 * 384 + 20 * 320, 0, nb))
    rounds = ((384, 256, 0, p384), (320, 256, 0, p320))
    # every (column, row) is covered exactly once
    cover = [[0] * m for _ in range(nb)]
    for bm, tiles, toff, pieces in rounds:
        for t in range(toff, toff + tiles):
            pc = [p for p in pieces if t >= p[0]][-1]
            col = pc[2] + (t - pc[0]) % pc[1]
            row = pc[3] + (t - pc[0]) // pc[1] * bm + (pc[4] if col >= pc[5] else 0)
            for rr in range(row, row + bm):
                cover[col][rr] += 1
    assert all(c == 1 for col in cover for c in col)
    return rounds


def _count_ready(rsrc, flag_byte_base, tile, nprod):
    """Count the producer flags of `tile` that hold this call's tag."""
    nvec = (nprod + 3) // 4
    loads = [
        _bload(T.i32x4, rsrc, flag_byte_base + q * 16, _SC01) for q in range(nvec)
    ]
    magic_t = std_arith.XOrIOp(fx.arith.constant(_MAGIC), _as_i32(tile)).result
    cnt = None
    for sp in range(nprod):
        v = _as_i32(Vector(loads[sp // 4])[sp % 4])
        want = std_arith.XOrIOp(magic_t, fx.arith.constant(sp * _SPLIT_TAG)).result
        eq = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, v, want).result
        c = std_arith.ExtUIOp(T.i32, eq).result
        cnt = c if cnt is None else std_arith.AddIOp(cnt, c).result
    return cnt


def _build(
    m, BM, BN, WM, WN, STAGES, SPLIT, BK=64, DIST=False, XCD=False, BPOL="sc0", RED_K=2, LDS_PAD=0, ROW0=0, ROWS=None
):
    n, k = _N, _K
    WAVES = WM * WN
    THREADS = WAVES * 64
    WARP_M = BM // WM
    WARP_N = BN // WN
    MS = WARP_M // 16
    NS = WARP_N // 16
    assert MS * 16 * WM == BM and NS * 16 * WN == BN
    NF = MS * NS
    N_BLOCKS = n // BN
    assert N_BLOCKS * BN == n
    # rows ROW0 .. ROW0+ROWS-1 (default: through m); another launch covers the rest
    ROWS = m - ROW0 if ROWS is None else ROWS
    assert ROW0 == 0 or SPLIT == 1
    M_BLOCKS = (ROWS + BM - 1) // BM
    TILES = M_BLOCKS * N_BLOCKS
    ks = k // SPLIT
    assert ks * SPLIT == k and ks % BK == 0
    LOOPS = ks // BK
    assert LOOPS >= STAGES >= 2
    K_STEPS = BK // 32
    KV = BK // 8  # 16-byte vectors per LDS row
    # 16-byte chunks per tile; the last pass may cover only the first waves
    A_CH = BM * KV
    B_CH = BN * KV
    C_CH = BM * BN // 8
    A_DMA = (A_CH + THREADS - 1) // THREADS
    B_DMA = (B_CH + THREADS - 1) // THREADS
    C_VECS = (C_CH + THREADS - 1) // THREADS
    for ch in (A_CH, B_CH, C_CH):
        assert ch % 64 == 0 and ch >= THREADS
    A_TAIL = (A_CH - (A_DMA - 1) * THREADS) // 64  # waves issuing the last pass
    B_TAIL = (B_CH - (B_DMA - 1) * THREADS) // 64
    # vmcnt is per wave: wait on the fewest loads any wave issues per stage
    WAIT = A_DMA - (A_TAIL < WAVES) + B_DMA - (B_TAIL < WAVES)
    assert (STAGES - 2) * (A_DMA + B_DMA) < 63
    C_XV = BN // 8
    NPROD = SPLIT - 1
    assert NPROD < _FLAG_LINE
    PART = BM * BN  # floats per tile partial
    part_numel = NPROD * TILES * PART
    flag_base_bytes = part_numel * 4
    ws_numel = part_numel + TILES * _FLAG_LINE if SPLIT > 1 else 0
    RED = DIST == "red" and SPLIT > 1
    DIST = DIST is True and SPLIT > 1
    PROD = TILES * SPLIT
    GRID = (TILES, SPLIT, 1)
    if RED:
        # Producers are the first PROD workgroups of a 1-D grid; reducers follow. 1-D
        # workgroups dispatch in order, so every producer is resident before any reducer
        # is dispatched and producers never wait on a reducer. (Were that ever false, a
        # reducer would time out its poll and write NaN, which correctness catches.)
        assert SPLIT <= 8 and PROD <= 256 and RED_K <= WAVES
        FRAGS = TILES * WAVES * NF
        assert FRAGS < _SPLIT_TAG
        FPW = 1
        while (FRAGS + RED_K * FPW - 1) // (RED_K * FPW) > 256:
            FPW += 1
        RED_WGS = (FRAGS + RED_K * FPW - 1) // (RED_K * FPW)
        flag_base_bytes = SPLIT * TILES * PART * 4
        ws_numel = SPLIT * TILES * PART + FRAGS * 8
        GRID = (PROD + RED_WGS, 1, 1)
    if DIST:
        # every split stores a plane; each reduces 1/SPLIT of the tile's f32x4 vectors
        assert SPLIT <= 8 and SPLIT * TILES <= 256
        flag_base_bytes = SPLIT * TILES * PART * 4
        ws_numel = SPLIT * TILES * PART + TILES * 2 * _FLAG_LINE
        DV = PART // 4
        DQ = (DV + SPLIT - 1) // SPLIT
        DRI = (DQ + THREADS - 1) // THREADS

    AS_ELEMS = STAGES * BM * BK
    BS_ELEMS = STAGES * BN * BK
    CS_ELEMS = BM * BN

    # The A/B pipeline and the C staging tile are live at disjoint times: one
    # LDS array holds both.
    LDS_ELEMS = max(AS_ELEMS + BS_ELEMS, CS_ELEMS, LDS_PAD // 2)

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n2112_k7168_hgemm(
        A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor
    ):
        bf16x8 = fx.Vector.make_type(8, fx.BFloat16)
        a_rsrc = _rsrc(A, m * k * 2)
        b_rsrc = _rsrc(B, n * k * 2)
        c_rsrc = _rsrc(C, m * n * 2)
        lds = fx.SharedAllocator().allocate(SharedStorage)
        a_lds_ptr = lds.buf.peek().ptr
        b_lds_ptr = a_lds_ptr + fx.Int64(AS_ELEMS)
        c_lds_ptr = a_lds_ptr
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = fx.Int64(fx.ptrtoint(b_lds_ptr))

        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        bid = fx.block_idx.x
        s_idx = fx.block_idx.y
        if const_expr(RED):
            tile_id = bid % TILES
            s_idx = bid // TILES
            block_m = tile_id // N_BLOCKS
            block_n = tile_id % N_BLOCKS
        elif const_expr(DIST):
            # (tile, split) pairs dispatch round-robin over 8 XCDs: give each XCD a
            # contiguous split-major run so its L2 shares one K-slice of A and B tiles
            lin = bid + s_idx * TILES
            x_q, x_r = PROD // 8, PROD % 8
            xcd = lin % 8
            logical = xcd * x_q + arith.select(xcd < x_r, xcd, x_r) + lin // 8
            # check variant: no remap, (tile, split) pairs dealt round-robin over the XCDs in split-major order
            logical = lin
            s_idx = logical // TILES
            tile_id = logical % TILES
            block_m = tile_id // N_BLOCKS
            block_n = tile_id % N_BLOCKS
        elif const_expr(XCD and SPLIT == 1):
            # workgroups dispatch round-robin over 8 XCDs: give each XCD a
            # contiguous run of tiles so its L2 sees shared A rows / B columns
            x_q, x_r = TILES // 8, TILES % 8
            xcd = bid % 8
            logical = xcd * x_q + arith.select(xcd < x_r, xcd, x_r) + bid // 8
            block_m = logical // N_BLOCKS
            block_n = logical % N_BLOCKS
        else:
            block_m = bid // N_BLOCKS
            block_n = bid % N_BLOCKS
        m_off = block_m * BM + ROW0
        n_off = block_n * BN
        ks_begin = _as_i32(s_idx * ks)
        def kpos(j):
            return ks_begin + _as_i32(fx.Int32(j) * BK)

        warp_m = wid // WN * WARP_M
        warp_n = wid % WN * WARP_N
        frag_r = lane % 16
        frag_k = lane // 16 * 8

        acc_init = arith.constant_vector(0.0, T.vec(4, T.f32))
        c_frags = [acc_init] * NF

        warp_offset = rocdl.readfirstlane(
            T.i64, arith.index_cast(T.i64, fx.Index(wid) * fx.Index(64 * 16))
        )
        wid_s = None
        if const_expr(A_TAIL < WAVES or B_TAIL < WAVES):
            wid_s = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(wid)))

        def barrier(vmcnt):
            llvm.InlineAsmOp(
                None, [], f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier", "", has_side_effects=True
            )

        def dma(rsrc, lds_ptr, goff, pol="sc0"):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, goff, rsrc],
                f"s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen {pol} lds",
                "s,v,s",
                has_side_effects=True,
            )

        def dma_tile(rsrc, lds_i64, rows, row_off, row_lim, count, tail, k_off, stage, pol="sc0"):
            lds_p = None
            for ii in range_constexpr(count):
                gtid = THREADS * ii + tid
                r = gtid // KV
                col_bytes = (gtid % KV * 16) ^ (r % KV * 16)
                row = row_off + r
                if const_expr(row_lim is not None):
                    row = arith.select(
                        arith.cmpi(arith.CmpIPredicate.ult, fx.Index(row), fx.Index(row_lim)),
                        fx.Index(row),
                        fx.Index(0),
                    )
                goff = _as_i32(fx.Index(row) * fx.Index(k * 2)) + _as_i32(
                    k_off * 2
                ) + _as_i32(col_bytes)
                if const_expr(lds_p is None):
                    base = lds_i64 + fx.Int64(
                        arith.index_cast(T.i64, fx.Index(stage) * fx.Index(rows * BK * 2))
                    )
                    lds_p = _gep(_lds_ptr(base), warp_offset)
                else:
                    lds_p = _gep(lds_p, static_byte_offset=THREADS * 16)
                if const_expr(ii == count - 1 and tail < WAVES):
                    if wid_s < fx.Int32(tail):
                        dma(rsrc, lds_p, goff, pol)
                else:
                    dma(rsrc, lds_p, goff, pol)

        def dma_a(k_off, stage):
            dma_tile(a_rsrc, a_lds_i64, BM, m_off, m, A_DMA, A_TAIL, k_off, stage)

        def dma_b(k_off, stage):
            dma_tile(b_rsrc, b_lds_i64, BN, n_off, None, B_DMA, B_TAIL, k_off, stage, BPOL)

        def lds_frag(base_ptr, rows, stage, row, kcol):
            col_bytes = (kcol * 2) ^ (row % KV * 16)
            off = (
                fx.Int64(stage) * (rows * BK)
                + fx.Int64(row) * BK
                + fx.Int64(col_bytes // 2)
            )
            return fx.ptr_load(base_ptr + off, result_type=bf16x8)

        def compute(stage, frags):
            s = fx.Index(stage)
            out = [x for x in frags]
            for kk in range_constexpr(K_STEPS):
                kcol = kk * 32 + frag_k
                b_fr = [
                    lds_frag(b_lds_ptr, BN, s, warp_n + j * 16 + frag_r, kcol)
                    for j in range_constexpr(NS)
                ]
                a_fr = [
                    lds_frag(a_lds_ptr, BM, s, warp_m + i * 16 + frag_r, kcol)
                    for i in range_constexpr(MS)
                ]
                rocdl.sched_barrier(0)
                for i in range_constexpr(MS):
                    for j in range_constexpr(NS):
                        out[i * NS + j] = rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [a_fr[i], b_fr[j], out[i * NS + j], 0, 0, 0]
                        )
            return out

        def hot_loop_scheduler():
            for _ in range_constexpr(B_DMA + A_DMA):
                rocdl.sched_vmem(1)
            for _ in range_constexpr(K_STEPS):
                for _ in range_constexpr(NS + MS):
                    rocdl.sched_dsrd(1)
                for _ in range_constexpr(MS):
                    rocdl.sched_mfma(NS)
            rocdl.sched_barrier(0)

        def mainloop():
            for st in range_constexpr(STAGES - 1):
                dma_b(kpos(st), st)
                dma_a(kpos(st), st)
            rocdl.sched_barrier(0)

            init_state = [fx.Int32(0), arith.constant(0, index=True)] + acc0
            for bki, state in range(0, LOOPS - (STAGES - 1), 1, init=init_state):
                k_offset = state[0]
                cur = fx.Index(state[1])
                frags = state[2:]
                nxt = (cur + 1) % STAGES
                wst = (cur + STAGES - 1) % STAGES
                barrier((STAGES - 2) * WAIT)
                dma_b(kpos(k_offset + (STAGES - 1)), wst)
                dma_a(kpos(k_offset + (STAGES - 1)), wst)
                new = compute(cur, frags)
                hot_loop_scheduler()
                results = yield [k_offset + fx.Int32(1), nxt] + new
            cur = fx.Index(results[1])
            m_frags = results[2:]
            for st in range_constexpr(STAGES - 1):
                barrier((STAGES - 2 - st) * WAIT)
                m_frags = compute(cur, m_frags)
                cur = (cur + 1) % STAGES
            return m_frags

        acc0 = c_frags
        if const_expr(not RED):
            c_frags = mainloop()

        def store_c(frags):
            gpu.barrier()
            c_m = lane // 16 * 4
            c_n = lane % 16
            for i in range_constexpr(MS):
                for j in range_constexpr(NS):
                    cast = Vector(frags[i * NS + j]).to(fx.BFloat16)
                    for e in range_constexpr(4):
                        row = warp_m + i * 16 + c_m + e
                        col = warp_n + j * 16 + c_n
                        fx.ptr_store(cast[e], c_lds_ptr + fx.Int64(row * BN + col))
            gpu.barrier()
            for i in range_constexpr(C_VECS):
                g = THREADS * i + tid
                r = g // C_XV
                cc = g % C_XV * 8
                row = m_off + r
                if const_expr(i == C_VECS - 1 and C_CH % THREADS != 0):
                    row = arith.select(
                        g < fx.Int32(C_CH), fx.Int32(row), fx.Int32(m)
                    )
                if row < fx.Int32(m):
                    v = fx.ptr_load(c_lds_ptr + fx.Int64(r * BN + cc), result_type=bf16x8)
                    _bstore(v, c_rsrc, (row * n + n_off + cc) * 2)

        def red_produce():
            w_rsrc = _rsrc(W, ws_numel * 4)
            p_frags = mainloop()
            # fragment-major planes: (split, tile, wave, frag, lane) x f32x4
            p_base = (tile_id * WAVES + wid) * NF
            for f in range_constexpr(NF):
                off = ((s_idx * (TILES * WAVES * NF) + p_base + f) * 64 + lane) * 16
                _bstore(Vector(p_frags[f]), w_rsrc, off, _SC01)
            # each tag covers only stores its own wave has seen acknowledged
            rocdl.s_waitcnt(vmcnt=0)
            if lane < fx.Int32(NF):
                fi = p_base + lane
                p_tag = std_arith.XOrIOp(
                    fx.arith.constant(_MAGIC), _as_i32(s_idx * _SPLIT_TAG + fi)
                ).result
                _bstore(p_tag, w_rsrc, flag_base_bytes + fi * 32 + s_idx * 4, _SC01)

        def red_reduce():
            w_rsrc = _rsrc(W, ws_numel * 4)
            g = (bid - PROD) * RED_K + wid
            fi0 = g * FPW
            if fi0 < fx.Int32(FRAGS):
                fis = []
                for j in range_constexpr(FPW):
                    fis.append(
                        arith.select(
                            fi0 + j < fx.Int32(FRAGS), fx.Int32(fi0 + j), fx.Int32(fi0)
                        )
                    )

                def nready_all():
                    tot = None
                    for j in range_constexpr(FPW):
                        c = _count_ready(w_rsrc, flag_base_bytes + fis[j] * 32, fis[j], SPLIT)
                        tot = c if tot is None else std_arith.AddIOp(tot, c).result
                    return fx.Int32(tot)

                r_n = nready_all()
                r_polls = fx.Int32(0)
                while (r_n != fx.Int32(FPW * SPLIT)) & (r_polls < fx.Int32(_MAX_POLLS)):
                    rocdl_d.s_sleep(1)
                    r_n = nready_all()
                    r_polls = r_polls + fx.Int32(1)
                r_ready = std_arith.CmpIOp(
                    std_arith.CmpIPredicate.eq, _as_i32(r_n), fx.arith.constant(FPW * SPLIT)
                ).result
                r_nan4 = fx.arith.unwrap(fx.constant_vector(float("nan"), T.f32x4))
                r_vals = [
                    [
                        Vector(
                            _bload(
                                T.f32x4,
                                w_rsrc,
                                ((fx.Int32(sp * TILES * WAVES * NF) + fis[j]) * 64 + lane) * 16,
                                _SC01,
                            )
                        )
                        for sp in range_constexpr(SPLIT)
                    ]
                    for j in range_constexpr(FPW)
                ]
                for j in range_constexpr(FPW):
                    r_tot = r_vals[j][0]
                    for sp in range_constexpr(1, SPLIT):
                        r_tot = r_tot + r_vals[j][sp]
                    r_tot = Vector(
                        std_arith.SelectOp(r_ready, fx.arith.unwrap(r_tot), r_nan4).result
                    )
                    r_cast = r_tot.to(fx.BFloat16)
                    fi = fis[j]
                    r_tile = fi // (WAVES * NF)
                    wv = fi // NF % WAVES
                    ff = fi % NF
                    rm_off = r_tile // N_BLOCKS * BM
                    rn_off = r_tile % N_BLOCKS * BN
                    r0 = rm_off + (wv // WN) * WARP_M + (ff // NS) * 16 + (lane // 16) * 4
                    col = rn_off + (wv % WN) * WARP_N + (ff % NS) * 16 + lane % 16
                    j_ok = fi0 + j < fx.Int32(FRAGS)
                    for e in range_constexpr(4):
                        row = r0 + e
                        ok = j_ok & (row < fx.Int32(m))
                        coff = arith.select(
                            ok, fx.Int32((row * n + col) * 2), fx.Int32(0x7FFFFFF0)
                        )
                        _bstore(r_cast[e], c_rsrc, coff)
                if lane < fx.Int32(SPLIT):
                    for j in range_constexpr(FPW):
                        _bstore(fx.Int32(0), w_rsrc, flag_base_bytes + fis[j] * 32 + lane * 4)

        if const_expr(RED):
            if bid < fx.Int32(PROD):
                red_produce()
            else:
                if const_expr(RED_K < WAVES):
                    if wid < fx.Int32(RED_K):
                        red_reduce()
                else:
                    red_reduce()
        elif const_expr(SPLIT == 1):
            store_c(c_frags)
        elif const_expr(DIST):
            w_rsrc = _rsrc(W, ws_numel * 4)
            # fragment-major planes: (split, tile, wave, frag, lane) x f32x4
            tile_vec0 = tile_id * (WAVES * NF * 64)
            frag_base = (tile_id * WAVES + wid) * NF
            for f in range_constexpr(NF):
                off = ((s_idx * (TILES * WAVES * NF) + frag_base + f) * 64 + lane) * 16
                _bstore(Vector(c_frags[f]), w_rsrc, off, _SC01)
            rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            arr_bytes = flag_base_bytes + tile_id * (2 * _FLAG_LINE * 4)
            con_bytes = arr_bytes + _FLAG_LINE * 4
            if tid == fx.Int32(0):
                d_tag = std_arith.XOrIOp(
                    fx.arith.constant(_MAGIC), _as_i32(s_idx * _SPLIT_TAG + tile_id)
                ).result
                _bstore(d_tag, w_rsrc, arr_bytes + s_idx * 4, _SC01)
            d_nready = fx.Int32(_count_ready(w_rsrc, arr_bytes, tile_id, SPLIT))
            d_polls = fx.Int32(0)
            while (d_nready != fx.Int32(SPLIT)) & (d_polls < fx.Int32(_MAX_POLLS)):
                rocdl_d.s_sleep(1)
                d_nready = fx.Int32(_count_ready(w_rsrc, arr_bytes, tile_id, SPLIT))
                d_polls = d_polls + fx.Int32(1)
            d_ready = std_arith.CmpIOp(
                std_arith.CmpIPredicate.eq,
                _as_i32(d_nready),
                fx.arith.constant(SPLIT),
            ).result
            # every wave has seen the arrivals before this tile's split posts consumed
            gpu.barrier()
            if tid == fx.Int32(0):
                ctag = std_arith.XOrIOp(
                    fx.arith.constant(_MAGIC), _as_i32(s_idx * _SPLIT_TAG + tile_id)
                ).result
                _bstore(ctag, w_rsrc, con_bytes + s_idx * 4, _SC01)
            d_nan4 = fx.arith.unwrap(fx.constant_vector(float("nan"), T.f32x4))
            v_lo = s_idx * DQ
            d_vals = []
            d_vcs = []
            d_oks = []
            for i in range_constexpr(DRI):
                v = v_lo + tid + i * THREADS
                v_ok = (v < v_lo + DQ) & (v < fx.Int32(DV))
                vc = arith.select(v_ok, fx.Int32(v), fx.Int32(0))
                d_vcs.append(vc)
                d_oks.append(v_ok)
                d_vals.append(
                    [
                        Vector(
                            _bload(
                                T.f32x4,
                                w_rsrc,
                                (fx.Int32(sp * TILES * WAVES * NF * 64) + tile_vec0 + vc) * 16,
                                _SC01,
                            )
                        )
                        for sp in range_constexpr(SPLIT)
                    ]
                )
            for i in range_constexpr(DRI):
                d_tot = d_vals[i][0]
                for sp in range_constexpr(1, SPLIT):
                    d_tot = d_tot + d_vals[i][sp]
                d_tot = Vector(std_arith.SelectOp(d_ready, fx.arith.unwrap(d_tot), d_nan4).result)
                d_cast = d_tot.to(fx.BFloat16)
                vc = d_vcs[i]
                ln = vc % 64
                fw = vc // 64
                wv = fw // NF
                ff = fw % NF
                r0 = (wv // WN) * WARP_M + (ff // NS) * 16 + (ln // 16) * 4
                col = n_off + (wv % WN) * WARP_N + (ff % NS) * 16 + ln % 16
                for e in range_constexpr(4):
                    row = m_off + r0 + e
                    ok = d_oks[i] & (row < fx.Int32(m))
                    coff = arith.select(ok, fx.Int32((row * n + col) * 2), fx.Int32(0x7FFFFFF0))
                    _bstore(d_cast[e], c_rsrc, coff)
            if s_idx == fx.Int32(SPLIT - 1):
                d_ncon = fx.Int32(_count_ready(w_rsrc, con_bytes, tile_id, SPLIT))
                d_polls = fx.Int32(0)
                while (d_ncon != fx.Int32(SPLIT)) & (d_polls < fx.Int32(_MAX_POLLS)):
                    rocdl_d.s_sleep(1)
                    d_ncon = fx.Int32(_count_ready(w_rsrc, con_bytes, tile_id, SPLIT))
                    d_polls = d_polls + fx.Int32(1)
                # every wave has left its poll before the lines are cleared
                gpu.barrier()
                if tid < fx.Int32(SPLIT):
                    _bstore(fx.Int32(0), w_rsrc, arr_bytes + tid * 4, _SC01)
                    _bstore(fx.Int32(0), w_rsrc, con_bytes + tid * 4, _SC01)
        else:
            w_rsrc = _rsrc(W, ws_numel * 4)
            # fragment-major partial: (split, tile, wave, frag, lane) x f32x4
            frag_base = (bid * WAVES + wid) * NF
            flag_bytes = flag_base_bytes + bid * (_FLAG_LINE * 4)
            if s_idx == fx.Int32(NPROD):
                nready = fx.Int32(_count_ready(w_rsrc, flag_bytes, bid, NPROD))
                polls = fx.Int32(0)
                while (nready != fx.Int32(NPROD)) & (polls < fx.Int32(_MAX_POLLS)):
                    rocdl_d.s_sleep(1)
                    nready = fx.Int32(_count_ready(w_rsrc, flag_bytes, bid, NPROD))
                    polls = polls + fx.Int32(1)
                ready = std_arith.CmpIOp(
                    std_arith.CmpIPredicate.eq,
                    _as_i32(nready),
                    fx.arith.constant(NPROD),
                ).result
                nan4 = fx.arith.unwrap(fx.constant_vector(float("nan"), T.f32x4))
                sums = []
                for f in range_constexpr(NF):
                    tot = None
                    for sp in range_constexpr(NPROD):
                        off = (((sp * TILES * WAVES * NF) + frag_base + f) * 64 + lane) * 16
                        v = Vector(_bload(T.f32x4, w_rsrc, off, _SC01))
                        tot = v if tot is None else tot + v
                    tot = tot + Vector(c_frags[f])
                    sums.append(
                        Vector(
                            std_arith.SelectOp(ready, fx.arith.unwrap(tot), nan4).result
                        )
                    )
                # bf16 straight from the fragments: no LDS staging, no barriers
                for f in range_constexpr(NF):
                    cast = sums[f].to(fx.BFloat16)
                    r0 = m_off + warp_m + (f // NS) * 16 + lane // 16 * 4
                    col = n_off + warp_n + (f % NS) * 16 + lane % 16
                    for e in range_constexpr(4):
                        row = r0 + e
                        coff = arith.select(
                            row < fx.Int32(m), fx.Int32((row * n + col) * 2), fx.Int32(0x7FFFFFF0)
                        )
                        _bstore(cast[e], c_rsrc, coff)
                if tid < fx.Int32(NPROD):
                    _bstore(fx.Int32(0), w_rsrc, flag_bytes + tid * 4)
            else:
                for f in range_constexpr(NF):
                    off = ((s_idx * (TILES * WAVES * NF) + frag_base + f) * 64 + lane) * 16
                    _bstore(Vector(c_frags[f]), w_rsrc, off, _SC01)
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                if tid == fx.Int32(0):
                    tag = std_arith.XOrIOp(
                        fx.arith.constant(_MAGIC), _as_i32(s_idx * _SPLIT_TAG + bid)
                    ).result
                    _bstore(tag, w_rsrc, flag_bytes + s_idx * 4, _SC01)

    @flyc.jit
    def launch(
        A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, stream: fx.Stream
    ):
        gemm_n2112_k7168_hgemm(A, B, C, W).launch(
            grid=GRID, block=(THREADS, 1, 1), stream=stream
        )

    return launch, ws_numel


def _build_persistent(m, rounds, BN, WM, WN, STAGES, BK, BPOL):
    """Split-K-1 GEMM whose workgroups each run one tile of every round in turn;
    rounds are (tile_m, tiles, t offset, pieces) (see _balanced_rounds), each with
    its own XCD-contiguous order."""
    n, k = _N, _K
    WAVES = WM * WN
    THREADS = WAVES * 64
    WARP_N = BN // WN
    NS = WARP_N // 16
    N_BLOCKS = n // BN
    assert N_BLOCKS * BN == n and NS * 16 * WN == BN
    LOOPS = k // BK
    assert LOOPS >= STAGES >= 2
    K_STEPS = BK // 32
    KV = BK // 8
    B_CH = BN * KV
    B_DMA = (B_CH + THREADS - 1) // THREADS
    B_TAIL = (B_CH - (B_DMA - 1) * THREADS) // 64
    C_XV = BN // 8
    geo = []
    lds_elems = 0
    for BM, TILES, T_OFF, PIECES in rounds:
        WARP_M = BM // WM
        MS = WARP_M // 16
        assert MS * 16 * WM == BM
        assert TILES <= 256
        A_CH = BM * KV
        A_DMA = (A_CH + THREADS - 1) // THREADS
        A_TAIL = (A_CH - (A_DMA - 1) * THREADS) // 64
        C_CH = BM * BN // 8
        for ch in (A_CH, B_CH, C_CH):
            assert ch % 64 == 0 and ch >= THREADS
        WAIT = A_DMA - (A_TAIL < WAVES) + B_DMA - (B_TAIL < WAVES)
        assert (STAGES - 2) * (A_DMA + B_DMA) < 63
        geo.append(
            types.SimpleNamespace(
                BM=BM, T_OFF=T_OFF, PIECES=PIECES, WARP_M=WARP_M, MS=MS, NF=MS * NS, TILES=TILES,
                A_DMA=A_DMA, A_TAIL=A_TAIL, C_CH=C_CH,
                C_VECS=(C_CH + THREADS - 1) // THREADS, WAIT=WAIT,
                AS_ELEMS=STAGES * BM * BK,
            )
        )
        lds_elems = max(lds_elems, STAGES * (BM + BN) * BK, BM * BN)
    GRID = max(g.TILES for g in geo)
    NEED_WID_S = any(g.A_TAIL < WAVES for g in geo) or B_TAIL < WAVES

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, lds_elems, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n2112_k7168_hgemm(
        A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor
    ):
        bf16x8 = fx.Vector.make_type(8, fx.BFloat16)
        a_rsrc = _rsrc(A, m * k * 2)
        b_rsrc = _rsrc(B, n * k * 2)
        c_rsrc = _rsrc(C, m * n * 2)
        lds = fx.SharedAllocator().allocate(SharedStorage)
        a_lds_ptr = lds.buf.peek().ptr
        c_lds_ptr = a_lds_ptr
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))

        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        bid = fx.block_idx.x
        warp_n = wid % WN * WARP_N
        frag_r = lane % 16
        frag_k = lane // 16 * 8
        warp_offset = rocdl.readfirstlane(
            T.i64, arith.index_cast(T.i64, fx.Index(wid) * fx.Index(64 * 16))
        )
        wid_s = None
        if const_expr(NEED_WID_S):
            wid_s = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(wid)))

        def barrier(vmcnt):
            llvm.InlineAsmOp(
                None, [], f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier", "", has_side_effects=True
            )

        def dma(rsrc, lds_ptr, goff, pol):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, goff, rsrc],
                f"s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen {pol} lds",
                "s,v,s",
                has_side_effects=True,
            )

        def dma_tile(rsrc, lds_i64, rows, row_off, row_lim, count, tail, k_off, stage, pol):
            lds_p = None
            for ii in range_constexpr(count):
                gtid = THREADS * ii + tid
                r = gtid // KV
                col_bytes = (gtid % KV * 16) ^ (r % KV * 16)
                row = row_off + r
                if const_expr(row_lim is not None):
                    row = arith.select(
                        arith.cmpi(arith.CmpIPredicate.ult, fx.Index(row), fx.Index(row_lim)),
                        fx.Index(row),
                        fx.Index(0),
                    )
                goff = _as_i32(fx.Index(row) * fx.Index(k * 2)) + _as_i32(
                    k_off * 2
                ) + _as_i32(col_bytes)
                if const_expr(lds_p is None):
                    base = lds_i64 + fx.Int64(
                        arith.index_cast(T.i64, fx.Index(stage) * fx.Index(rows * BK * 2))
                    )
                    lds_p = _gep(_lds_ptr(base), warp_offset)
                else:
                    lds_p = _gep(lds_p, static_byte_offset=THREADS * 16)
                if const_expr(ii == count - 1 and tail < WAVES):
                    if wid_s < fx.Int32(tail):
                        dma(rsrc, lds_p, goff, pol)
                else:
                    dma(rsrc, lds_p, goff, pol)

        def lds_frag(base_ptr, rows, stage, row, kcol):
            col_bytes = (kcol * 2) ^ (row % KV * 16)
            off = (
                fx.Int64(stage) * (rows * BK)
                + fx.Int64(row) * BK
                + fx.Int64(col_bytes // 2)
            )
            return fx.ptr_load(base_ptr + off, result_type=bf16x8)

        def run_round(g):
            BM, MS, NF = g.BM, g.MS, g.NF
            x_q, x_r = g.TILES // 8, g.TILES % 8
            xcd = bid % 8
            logical = xcd * x_q + arith.select(xcd < x_r, xcd, x_r) + bid // 8
            t = logical + g.T_OFF
            m_off = None
            block_n = None
            for t0, nc, c0, rbase, dlast, dcol in g.PIECES:
                if const_expr(t0 >= g.T_OFF + g.TILES):
                    continue
                u = t - t0
                p_n = u % nc + c0 if nc > 1 else fx.Int32(c0)
                p_m = (u // nc) * BM + rbase
                if const_expr(dlast != 0):
                    p_m = p_m + arith.select(
                        p_n >= fx.Int32(dcol), fx.Int32(dlast), fx.Int32(0)
                    )
                if const_expr(m_off is None or t0 <= g.T_OFF):
                    m_off, block_n = p_m, p_n
                else:
                    hit = t >= fx.Int32(t0)
                    m_off = arith.select(hit, fx.Int32(p_m), fx.Int32(m_off))
                    block_n = arith.select(hit, fx.Int32(p_n), fx.Int32(block_n))
            n_off = block_n * BN
            warp_m = wid // WN * g.WARP_M
            b_lds_ptr = a_lds_ptr + fx.Int64(g.AS_ELEMS)
            b_lds_i64 = fx.Int64(fx.ptrtoint(b_lds_ptr))

            def dma_a(k_off, stage):
                dma_tile(a_rsrc, a_lds_i64, BM, m_off, m, g.A_DMA, g.A_TAIL, k_off, stage, "sc0")

            def dma_b(k_off, stage):
                dma_tile(b_rsrc, b_lds_i64, BN, n_off, None, B_DMA, B_TAIL, k_off, stage, BPOL)

            def compute(stage, frags):
                s_ = fx.Index(stage)
                out = [x for x in frags]
                for kk in range_constexpr(K_STEPS):
                    kcol = kk * 32 + frag_k
                    b_fr = [
                        lds_frag(b_lds_ptr, BN, s_, warp_n + j * 16 + frag_r, kcol)
                        for j in range_constexpr(NS)
                    ]
                    a_fr = [
                        lds_frag(a_lds_ptr, BM, s_, warp_m + i * 16 + frag_r, kcol)
                        for i in range_constexpr(MS)
                    ]
                    rocdl.sched_barrier(0)
                    for i in range_constexpr(MS):
                        for j in range_constexpr(NS):
                            out[i * NS + j] = rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [a_fr[i], b_fr[j], out[i * NS + j], 0, 0, 0]
                            )
                return out

            def hot_loop_scheduler():
                for _ in range_constexpr(B_DMA + g.A_DMA):
                    rocdl.sched_vmem(1)
                for _ in range_constexpr(K_STEPS):
                    for _ in range_constexpr(NS + MS):
                        rocdl.sched_dsrd(1)
                    for _ in range_constexpr(MS):
                        rocdl.sched_mfma(NS)
                rocdl.sched_barrier(0)

            acc0 = [arith.constant_vector(0.0, T.vec(4, T.f32))] * NF
            for st in range_constexpr(STAGES - 1):
                dma_b(fx.Int32(st * BK), st)
                dma_a(fx.Int32(st * BK), st)
            rocdl.sched_barrier(0)
            init_state = [fx.Int32(0), arith.constant(0, index=True)] + acc0
            for bki, state in range(0, LOOPS - (STAGES - 1), 1, init=init_state):
                k_offset = state[0]
                cur = fx.Index(state[1])
                frags = state[2:]
                nxt = (cur + 1) % STAGES
                wst = (cur + STAGES - 1) % STAGES
                barrier((STAGES - 2) * g.WAIT)
                kp = _as_i32((k_offset + (STAGES - 1)) * BK)
                dma_b(kp, wst)
                dma_a(kp, wst)
                new = compute(cur, frags)
                hot_loop_scheduler()
                results = yield [k_offset + fx.Int32(1), nxt] + new
            cur = fx.Index(results[1])
            frags = results[2:]
            for st in range_constexpr(STAGES - 1):
                barrier((STAGES - 2 - st) * g.WAIT)
                frags = compute(cur, frags)
                cur = (cur + 1) % STAGES

            gpu.barrier()
            c_m = lane // 16 * 4
            c_n = lane % 16
            for i in range_constexpr(MS):
                for j in range_constexpr(NS):
                    cast = Vector(frags[i * NS + j]).to(fx.BFloat16)
                    for e in range_constexpr(4):
                        row = warp_m + i * 16 + c_m + e
                        col = warp_n + j * 16 + c_n
                        fx.ptr_store(cast[e], c_lds_ptr + fx.Int64(row * BN + col))
            gpu.barrier()
            for i in range_constexpr(g.C_VECS):
                gg = THREADS * i + tid
                r = gg // C_XV
                cc = gg % C_XV * 8
                row = m_off + r
                if const_expr(i == g.C_VECS - 1 and g.C_CH % THREADS != 0):
                    row = arith.select(gg < fx.Int32(g.C_CH), fx.Int32(row), fx.Int32(m))
                if row < fx.Int32(m):
                    v = fx.ptr_load(c_lds_ptr + fx.Int64(r * BN + cc), result_type=bf16x8)
                    _bstore(v, c_rsrc, (row * n + n_off + cc) * 2)
            # every wave has read its C rows out of LDS before the next round's DMA
            gpu.barrier()

        for ri in range_constexpr(len(geo)):
            if const_expr(geo[ri].TILES < GRID):
                if bid < fx.Int32(geo[ri].TILES):
                    run_round(geo[ri])
            else:
                run_round(geo[ri])

    @flyc.jit
    def launch(
        A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, stream: fx.Stream
    ):
        gemm_n2112_k7168_hgemm(A, B, C, W).launch(
            grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch, 0


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("gemm_n2112_k7168 expects trans_b=True and no bias")
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    for launch, ws_numel in _launcher(a.shape[0]):
        if ws_numel:
            ws = torch.empty((ws_numel,), dtype=torch.float32, device=a.device)
            launch(a, b, out, ws, stream=stream)
        else:
            launch(a, b, out, out, stream=stream)
