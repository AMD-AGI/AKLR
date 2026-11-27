"""FlyDSL bf16 GEMM out[m, 4096] = a[m, 8192] @ b[4096, 8192]^T for gfx950, without atomics.

A and B tiles stream into LDS through `buffer_load ... lds` DMA (16 B chunks XOR-swizzled
per row) over a multi-stage ring, and MFMA 16x16x32 accumulates in fp32. Every m picks a
row of _CONFIGS: tile, wave grid, ring depth, K split and how the splits are folded.

- split_k 1: one output tile per workgroup; each XCD takes a contiguous run of tiles so
  its L2 shares A rows and B columns.
- split_k > 1 (decode and short prefill): every split stores its fp32 partial to a
  workspace and raises flags, and a flag-gated reducer sums the partials in split order
  before rounding once to bf16 -- the last split ("False"), every split for 1/split_k of
  the tile ("True"), or reducer workgroups dispatched after all producers ("red", one
  fragment per wave). Each (tile or fragment, split) has its own flag slot, and a flag is
  the launch's full dispatch id and queue pointer, which no earlier launch shares: a
  workspace from `torch.empty` never needs clearing. Decode reads B once with
  non-temporal loads.
- "gemv" (m <= 16): no split and no workspace. Each workgroup owns ROWS (<= 16) rows of B over
  the full K; every K stage of those rows and of A lands in an LDS ring by DMA, the waves
  take disjoint 32-K slices of the stage, and their fp32 sums are added in LDS. The K start
  rotates per workgroup so CUs do not fetch the same A lines at once.
- "big" (the rows marked so): 4 waves, BK 64 through a 3- or 4-deep ring; the
  MFMAs are emitted in program order with every accumulator pinned to an AGPR (inline
  asm), and the stage's DMA issues and the next K step's LDS reads sit at fixed MFMA
  slots. Split-K partials fold as "True" above, or (split_k 2) as "False": the last split
  of a tile has a higher workgroup id than the others, so it never waits on a workgroup
  that cannot be dispatched.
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
from flydsl._mlir.dialects import vector as _vector
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 4096
_K = 8192

# m upper bound -> (tile_m, tile_n, m_warps, n_warps, stages, split_k[, bk, fold, xcd_remap,
#                   b_cache_policy, red_k]); fold as in the module docstring.
# "gemv" rows: ("gemv", waves, 32-K slices per wave and stage, ring depth, K rotation,
#              B rows per workgroup).
# "big" rows: ("big", tile_m, tile_n, m_warps, n_warps, ring depth, DMA slots, LDS-read
#              slots, split_k[, bk, fold loads in flight, last-split fold, b_cache_policy]); the
#              slots place a stage's DMA issues / next-step fragment reads over its MFMAs
#              as fractions of the stage.
_NT = "sc0 nt"
_RED = "red"
_GEMV = "gemv"
_BIG = "big"
_CONFIGS = types.MappingProxyType(
    {
        1: (_GEMV, 4, 2, 8, 1, 16),
        2: (_GEMV, 2, 4, 3, 1, 16),
        4: (_GEMV, 4, 1, 8, 3, 8),
        8: (_GEMV, 2, 4, 8, 1, 16),
        16: (16, 64, 1, 2, 3, 8, 64, False, False, _NT),
        24: (32, 64, 2, 2, 2, 8, 128, False, False, _NT),
        32: (32, 64, 2, 1, 8, 4, 64, False, False, _NT),
        40: (48, 128, 1, 2, 4, 8, 64, _RED, True, _NT, 2),
        48: (48, 64, 1, 1, 6, 4, 64, False, False, _NT),
        56: (64, 128, 2, 2, 6, 8, 64, True, False, _NT),
        64: (64, 128, 2, 2, 6, 8, 64, True, False, _NT),
        72: (80, 64, 1, 4, 3, 4, 128, False, False, _NT),
        80: (80, 64, 1, 4, 6, 4, 64, _RED, True, _NT, 4),
        88: (96, 128, 1, 4, 3, 8, 64, _RED, False, _NT, 4),
        96: (96, 128, 1, 4, 3, 8, 64, _RED, False, _NT, 4),
        104: (128, 128, 1, 4, 4, 8, 64, False, False, _NT),
        112: (64, 128, 4, 1, 3, 4, 128, _RED, True, _NT, 4),
        120: (128, 128, 1, 4, 4, 8, 64, False, False, _NT),
        128: (128, 128, 1, 4, 3, 8, 64, _RED, True, _NT, 2),
        136: (160, 64, 2, 2, 3, 4, 64, False, False, _NT),
        144: (160, 64, 2, 2, 3, 4, 64, False, False, _NT),
        152: (160, 64, 1, 4, 4, 4, 64, False, False, _NT),
        160: (80, 64, 1, 4, 4, 2, 128, False, False, _NT),
        168: (192, 128, 2, 4, 2, 8, 128, True, False, _NT),
        176: (192, 128, 2, 4, 3, 8, 64, True, False, _NT),
        184: (192, 128, 2, 4, 3, 8, 64, True, False, _NT),
        192: (96, 256, 1, 4, 3, 8, 64, True, False, 'sc0'),
        200: (112, 128, 1, 4, 4, 4, 64, _RED, False, _NT, 2),
        208: (112, 128, 1, 4, 4, 4, 64, _RED, False, _NT, 2),
        216: (112, 128, 1, 4, 4, 4, 64, _RED, False, _NT, 2),
        224: (112, 256, 1, 4, 3, 8, 64, _RED, True, _NT, 4),
        232: (128, 64, 4, 1, 4, 2, 64, False, False, _NT),
        240: (128, 64, 4, 1, 4, 2, 64, False, False, _NT),
        248: (128, 64, 4, 1, 4, 2, 64, False, False, _NT),
        256: (128, 64, 4, 1, 4, 2, 64, False, False, _NT),
        272: (160, 128, 2, 2, 4, 4, 64, _RED, False, 'sc0', 2),
        288: (160, 128, 2, 2, 4, 4, 64, _RED, False, 'sc0', 2),
        304: (160, 128, 2, 2, 4, 4, 64, _RED, False, 'sc0', 2),
        320: (128, 128, 2, 4, 4, 2, 64, False, False, _NT),
        336: (192, 128, 2, 4, 3, 4, 64, _RED, True, _NT, 4),
        352: (192, 128, 2, 4, 2, 4, 128, False, False, _NT),
        368: (192, 128, 2, 4, 2, 4, 128, False, False, _NT),
        384: (192, 128, 2, 4, 2, 4, 128, False, False, _NT),
        400: (128, 128, 4, 2, 3, 2, 64, False, False, 'sc0'),
        416: (128, 128, 4, 2, 3, 2, 64, False, False, 'sc0'),
        432: (128, 128, 4, 2, 3, 2, 64, False, False, 'sc0'),
        448: (128, 128, 4, 2, 3, 2, 64, False, False, 'sc0'),
        464: (128, 128, 4, 2, 3, 2, 64, False, False, 'sc0'),
        480: (128, 128, 4, 2, 3, 2, 64, False, False, 'sc0'),
        496: (128, 128, 4, 2, 3, 2, 64, False, False, 'sc0'),
        512: (256, 128, 2, 2, 3, 4, 64, False, False, 'sc0'),
        1024: (128, 256, 2, 4, 3, 2, 64, False, False, 'sc0'),
        1 << 30: (128, 256, 2, 4, 3, 2, 64, False, False, 'sc0'),
    }
)

_SC01 = 17  # sc0 | sc1: device-coherent access that bypasses the non-coherent caches
_MAX_POLLS = 1 << 16
_TAG_B = 16  # bytes per flag: the launch tag


def _flag_line(nflags):
    """Bytes of one tile's flags, padded to whole 128 B lines."""
    return (nflags * _TAG_B + 127) // 128 * 128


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
    if cfg[0] == _GEMV:
        return _build_gemv(m, *cfg[1:]), 0
    if cfg[0] == _BIG:
        return _build_big(m, *cfg[1:])
    return _build(m, *cfg)


def _launch_tag():
    """This launch's (dispatch id, queue pointer) as 4 uniform dwords. Dispatch ids are
    unique per queue, so a flag left in the workspace by any earlier launch never
    equals it; the flag's position, not its value, names the tile and split."""
    did = llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
    qptr = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
    words = []
    for v in (did, llvm.PtrToIntOp(T.i64, qptr).result):
        v = fx.Int64(v)
        words += [fx.Int32(v), fx.Int32(v >> 32)]
    return [rocdl.readfirstlane(T.i32, _as_i32(w)) for w in words]


def _store_tag(rsrc, byte_off, tag):
    _bstore(_vector.from_elements(T.i32x4, tag), rsrc, byte_off, _SC01)


def _count_ready(rsrc, flag_byte_base, nprod, tag):
    """Count the flags at flag_byte_base[0 .. nprod) that hold this launch's tag."""
    loads = [
        Vector(_bload(T.i32x4, rsrc, flag_byte_base + sp * _TAG_B, _SC01)) for sp in range(nprod)
    ]
    cnt = None
    for v in loads:
        diff = None
        for w in range(4):
            d = std_arith.XOrIOp(_as_i32(v[w]), tag[w]).result
            diff = d if diff is None else std_arith.OrIOp(diff, d).result
        eq = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, diff, fx.arith.constant(0)).result
        c = std_arith.ExtUIOp(T.i32, eq).result
        cnt = c if cnt is None else std_arith.AddIOp(cnt, c).result
    return cnt


def _build(
    m, BM, BN, WM, WN, STAGES, SPLIT, BK=64, DIST=False, XCD=False, BPOL="sc0", RED_K=2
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
    M_BLOCKS = (m + BM - 1) // BM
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
    PART = BM * BN  # floats per tile partial
    part_numel = NPROD * TILES * PART
    flag_base_bytes = part_numel * 4
    FLB = _flag_line(SPLIT)
    ws_numel = part_numel + TILES * FLB // 4 if SPLIT > 1 else 0
    RED = DIST == "red" and SPLIT > 1
    DIST = DIST is True and SPLIT > 1
    PROD = TILES * SPLIT
    GRID = (TILES, SPLIT, 1)
    if RED:
        # Producers are the first PROD workgroups of a 1-D grid; reducers follow. 1-D
        # workgroups dispatch in order, so every producer is resident before any reducer
        # is dispatched and producers never wait on a reducer. (Were that ever false, a
        # reducer would time out its poll and write NaN, which correctness catches.)
        assert SPLIT <= 16 and PROD <= 256 and RED_K <= WAVES
        FRAGS = TILES * WAVES * NF
        FPW = 1
        while (FRAGS + RED_K * FPW - 1) // (RED_K * FPW) > 256:
            FPW += 1
        RED_WGS = (FRAGS + RED_K * FPW - 1) // (RED_K * FPW)
        flag_base_bytes = SPLIT * TILES * PART * 4
        # one flag per (fragment, split)
        ws_numel = SPLIT * TILES * PART + FRAGS * SPLIT * _TAG_B // 4
        GRID = (PROD + RED_WGS, 1, 1)
    if DIST:
        # every split stores a plane; each reduces 1/SPLIT of the tile's f32x4 vectors
        assert SPLIT <= 8 and SPLIT * TILES <= 256
        flag_base_bytes = SPLIT * TILES * PART * 4
        ws_numel = SPLIT * TILES * PART + TILES * FLB // 4
        DV = PART // 4
        DQ = (DV + SPLIT - 1) // SPLIT
        DRI = (DQ + THREADS - 1) // THREADS

    AS_ELEMS = STAGES * BM * BK
    BS_ELEMS = STAGES * BN * BK
    CS_ELEMS = BM * BN

    # The A/B pipeline and the C staging tile are live at disjoint times: one
    # LDS array holds both.
    LDS_ELEMS = max(AS_ELEMS + BS_ELEMS, CS_ELEMS)

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n4096_k8192_hgemm(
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
        tag = _launch_tag() if const_expr(SPLIT > 1) else None
        if const_expr(RED and XCD):
            # workgroups dispatch round-robin over 8 XCDs: split-minor ids give each XCD
            # its own K slices, so every XCD reads only its slices of A and B
            tile_id = bid // SPLIT
            s_idx = bid % SPLIT
            block_m = tile_id // N_BLOCKS
            block_n = tile_id % N_BLOCKS
        elif const_expr(RED):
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
        m_off = block_m * BM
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
                None, [], f"s_waitcnt vmcnt({vmcnt}) lgkmcnt(0)\n\ts_barrier", "", has_side_effects=True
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
                _store_tag(w_rsrc, flag_base_bytes + (fi * SPLIT + s_idx) * _TAG_B, tag)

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
                        c = _count_ready(w_rsrc, flag_base_bytes + fis[j] * (SPLIT * _TAG_B), SPLIT, tag)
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
            arr_bytes = flag_base_bytes + tile_id * FLB
            if tid == fx.Int32(0):
                _store_tag(w_rsrc, arr_bytes + s_idx * _TAG_B, tag)
            d_nready = fx.Int32(_count_ready(w_rsrc, arr_bytes, SPLIT, tag))
            d_polls = fx.Int32(0)
            while (d_nready != fx.Int32(SPLIT)) & (d_polls < fx.Int32(_MAX_POLLS)):
                rocdl_d.s_sleep(1)
                d_nready = fx.Int32(_count_ready(w_rsrc, arr_bytes, SPLIT, tag))
                d_polls = d_polls + fx.Int32(1)
            d_ready = std_arith.CmpIOp(
                std_arith.CmpIPredicate.eq,
                _as_i32(d_nready),
                fx.arith.constant(SPLIT),
            ).result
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
        else:
            w_rsrc = _rsrc(W, ws_numel * 4)
            # fragment-major partial: (split, tile, wave, frag, lane) x f32x4
            frag_base = (bid * WAVES + wid) * NF
            flag_bytes = flag_base_bytes + bid * FLB
            if s_idx == fx.Int32(NPROD):
                nready = fx.Int32(_count_ready(w_rsrc, flag_bytes, NPROD, tag))
                polls = fx.Int32(0)
                while (nready != fx.Int32(NPROD)) & (polls < fx.Int32(_MAX_POLLS)):
                    rocdl_d.s_sleep(1)
                    nready = fx.Int32(_count_ready(w_rsrc, flag_bytes, NPROD, tag))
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
            else:
                for f in range_constexpr(NF):
                    off = ((s_idx * (TILES * WAVES * NF) + frag_base + f) * 64 + lane) * 16
                    _bstore(Vector(c_frags[f]), w_rsrc, off, _SC01)
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                if tid == fx.Int32(0):
                    _store_tag(w_rsrc, flag_bytes + s_idx * _TAG_B, tag)

    @flyc.jit
    def launch(
        A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, stream: fx.Stream
    ):
        gemm_n4096_k8192_hgemm(A, B, C, W).launch(
            grid=GRID, block=(THREADS, 1, 1), stream=stream
        )

    return launch, ws_numel


def _build_gemv(m, WAVES, U, NS, ROT, ROWS=16):
    n, k = _N, _K
    assert ROWS <= 16
    WGS = n // ROWS
    MF = (m + 15) // 16
    AR = (m + 7) // 8 * 8  # A rows staged per stage
    THREADS = WAVES * 64
    BK = 32 * U * WAVES
    KV = BK // 8
    STAGES = k // BK
    assert WGS * ROWS == n and STAGES * BK == k and 2 <= NS <= STAGES
    # stage slot: B rows, then A rows, as 16 B chunks in DMA order (row-major, XOR-swizzled)
    CH = (ROWS + AR) * KV
    PASSES = (CH + THREADS - 1) // THREADS
    ST_E = PASSES * THREADS * 8
    RED_E = WAVES * MF * 256
    assert NS * ST_E * 2 + RED_E * 4 <= 160 * 1024 and MF * 64 <= THREADS

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, NS * ST_E, 16]
        red: fx.Array[fx.Float32, RED_E, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n4096_k8192_gemv(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        bf16x8 = fx.Vector.make_type(8, fx.BFloat16)
        a_rsrc = _rsrc(A, m * k * 2)
        b_rsrc = _rsrc(B, n * k * 2)
        c_rsrc = _rsrc(C, m * n * 2)
        lds = fx.SharedAllocator().allocate(SharedStorage)
        lp = lds.buf.peek().ptr
        rp = lds.red.peek().ptr
        lds_i64 = fx.Int64(fx.ptrtoint(lp))
        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        bid = fx.block_idx.x
        n0 = bid * ROWS
        rot = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(bid * ROT)))
        warp_off = rocdl.readfirstlane(
            T.i64, arith.index_cast(T.i64, fx.Index(wid) * fx.Index(1024))
        )

        goffs = []
        for p in range_constexpr(PASSES):
            g = tid + p * THREADS
            ga = g - ROWS * KV
            rb = g // KV
            ra = ga // KV
            ob = fx.Int32((n0 + rb) * (k * 2) + ((g % KV) ^ (rb % KV)) * 16)
            oa = arith.select(
                (ra < fx.Int32(m)) & (g < fx.Int32(CH)),
                fx.Int32(ra * (k * 2) + ((ga % KV) ^ (ra % KV)) * 16),
                fx.Int32(0x7FFFFFF0),
            )
            goffs.append((g < fx.Int32(ROWS * KV), ob, oa))

        def dma(rsrc, ptr, goff, pol):
            # the intrinsic LDS DMA (the compiler sees it and inserts its own vmcnt waits before LDS reads)
            rocdl.raw_ptr_buffer_load_lds(
                rsrc, ptr, fx.arith.constant(16), _as_i32(goff), fx.arith.constant(0), fx.arith.constant(0),
                3 if pol else 0,
            )

        def issue(st):
            kb = (rot + st) % STAGES * (BK * 2)
            for p in range_constexpr(PASSES):
                is_b, ob, oa = goffs[p]
                base = lds_i64 + fx.Int64((st % NS * ST_E + p * THREADS * 8) * 2)
                ptr = _gep(_lds_ptr(base), warp_off)
                # every wave issues every pass, so vmcnt counts agree across waves
                if const_expr(p * THREADS + THREADS <= ROWS * KV):
                    dma(b_rsrc, ptr, ob + kb, _NT)
                elif const_expr(p * THREADS >= ROWS * KV):
                    dma(a_rsrc, ptr, oa + kb, "")
                else:
                    if is_b:
                        dma(b_rsrc, ptr, ob + kb, _NT)
                    else:
                        dma(a_rsrc, ptr, oa + kb, "")

        r = lane % 16
        kc = lane // 16
        rb_rd = arith.select(r < fx.Int32(ROWS), fx.Int32(r), fx.Int32(ROWS - 1))
        ra_rd = [
            arith.select(r + 16 * i < fx.Int32(AR), fx.Int32(r + 16 * i), fx.Int32(AR - 1))
            for i in range_constexpr(MF)
        ]

        def frag(slot, chunk0, row, u):
            ch = wid * (4 * U) + u * 4 + kc
            off = slot * ST_E + (chunk0 + row * KV + (ch ^ (row % KV))) * 8
            return fx.ptr_load(lp + fx.Int64(off), result_type=bf16x8)

        acc = [arith.constant_vector(0.0, T.vec(4, T.f32))] * MF
        for st in range_constexpr(NS - 1):
            issue(st)
        for st in range_constexpr(STAGES):
            vm = min(NS - 2, STAGES - 1 - st) * PASSES
            llvm.InlineAsmOp(
                None, [], f"s_waitcnt vmcnt({vm}) lgkmcnt(0)\n\ts_barrier", "", has_side_effects=True
            )
            if const_expr(st + NS - 1 < STAGES):
                issue(st + NS - 1)
            for u in range_constexpr(U):
                bf = frag(st % NS, 0, rb_rd, u)
                afs = [frag(st % NS, ROWS * KV, ra_rd[i], u) for i in range_constexpr(MF)]
                for i in range_constexpr(MF):
                    acc[i] = rocdl.mfma_f32_16x16x32_bf16(
                        T.vec(4, T.f32), [afs[i], bf, acc[i], 0, 0, 0]
                    )

        for i in range_constexpr(MF):
            fx.ptr_store(Vector(acc[i]), rp + fx.Int64(((wid * MF + i) * 64 + lane) * 4))
        gpu.barrier()
        if tid < fx.Int32(MF * 64):
            i = tid // 64
            tot = None
            for w in range_constexpr(WAVES):
                v = Vector(
                    fx.ptr_load(
                        rp + fx.Int64(((w * MF + i) * 64 + lane) * 4), result_type=T.vec(4, T.f32)
                    )
                )
                tot = v if tot is None else tot + v
            cast = tot.to(fx.BFloat16)
            col = lane % 16
            row0 = i * 16 + lane // 16 * 4
            for e in range_constexpr(4):
                row = row0 + e
                ok = (col < fx.Int32(ROWS)) & (row < fx.Int32(m))
                coff = arith.select(ok, fx.Int32((row * n + n0 + col) * 2), fx.Int32(0x7FFFFFF0))
                _bstore(cast[e], c_rsrc, coff)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, stream: fx.Stream):
        gemm_n4096_k8192_gemv(A, B, C).launch(
            grid=(WGS, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch



def _xcd_logical(PROD):
    """Logical index of each workgroup id under the XCD remap of _build_big."""
    x_q, x_r = PROD // 8, PROD % 8
    return [(b % 8) * x_q + min(b % 8, x_r) + b // 8 for b in range(PROD)]


def _build_big(
    m, BM, BN, WM, WN, NBUF, SCHED_D, SCHED_R, SPLIT, BK=64, RG=4, LAST=False, BPOL="sc0"
):
    n, k = _N, _K
    K_STEPS = BK // 32
    WAVES = WM * WN
    THREADS = WAVES * 64
    WARP_M = BM // WM
    WARP_N = BN // WN
    MS = WARP_M // 16
    NS = WARP_N // 16
    NF = MS * NS
    NR = MS + NS
    N_BLOCKS = n // BN
    M_BLOCKS = (m + BM - 1) // BM
    TILES = M_BLOCKS * N_BLOCKS
    KS = k // SPLIT
    LOOPS = KS // BK
    assert LOOPS * BK * SPLIT == k
    PROD = TILES * SPLIT
    assert SPLIT == 1 or LAST or PROD <= 256
    if LAST and SPLIT > 1:
        # only a tile's last split waits, and only on smaller workgroup ids; each XCD
        # dispatches in id order, so the lowest unfinished workgroup always runs and no
        # set of waiting workgroups can keep the ones they wait on from being dispatched
        bid_of = {lg: b for b, lg in enumerate(_xcd_logical(PROD))}
        for t in range(TILES):
            last = bid_of[(SPLIT - 1) * TILES + t]
            assert all(bid_of[s * TILES + t] < last for s in range(SPLIT - 1))
    PART = BM * BN
    DV = PART // 4
    DQ = (DV + SPLIT - 1) // SPLIT
    DRI = (DQ + THREADS - 1) // THREADS
    FLB = _flag_line(SPLIT)
    WS = SPLIT * TILES * PART + TILES * FLB // 4 if SPLIT > 1 else 0
    FLAG_B = SPLIT * TILES * PART * 4
    KV = BK // 8
    A_CH = BM * KV
    B_CH = BN * KV
    A_DMA = (A_CH + THREADS - 1) // THREADS
    B_DMA = (B_CH + THREADS - 1) // THREADS
    A_TAIL = (A_CH - (A_DMA - 1) * THREADS) // 64
    B_TAIL = (B_CH - (B_DMA - 1) * THREADS) // 64
    for ch in (A_CH, B_CH):
        assert ch % 64 == 0
    # vmcnt is per wave: count the fewest loads any wave issues per stage
    D_MIN = A_DMA - (A_TAIL < WAVES) + B_DMA - (B_TAIL < WAVES)
    assert (NBUF - 2) * D_MIN < 63 and LOOPS > NBUF + 1
    C_CH = BM * BN // 8
    C_VECS = (C_CH + THREADS - 1) // THREADS
    C_XV = BN // 8
    AS_ELEMS = NBUF * BM * BK
    BS_ELEMS = NBUF * BN * BK
    LDS_ELEMS = max(AS_ELEMS + BS_ELEMS, BM * BN)
    assert LDS_ELEMS * 2 <= 163840

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n4096_k8192_big(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor):
        bf16x8 = fx.Vector.make_type(8, fx.BFloat16)
        _flags = (SCHED_D, SCHED_R, NBUF, K_STEPS, SPLIT, RG, LAST)  # closure constants used by nested defs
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
        # workgroups dispatch round-robin over 8 XCDs: each XCD takes a contiguous
        # split-major run so its L2 shares one K slice of A rows and B columns
        x_q, x_r = PROD // 8, PROD % 8
        xcd = bid % 8
        logical = xcd * x_q + arith.select(xcd < x_r, xcd, x_r) + bid // 8
        s_idx = logical // TILES
        tile_id = logical % TILES
        block_m = tile_id // N_BLOCKS
        block_n = tile_id % N_BLOCKS
        ks_begin = s_idx * KS
        m_off = block_m * BM
        n_off = block_n * BN

        warp_m = wid // WN * WARP_M
        warp_n = wid % WN * WARP_N
        frag_r = lane % 16
        frag_k = lane // 16 * 8

        warp_offset = rocdl.readfirstlane(
            T.i64, arith.index_cast(T.i64, fx.Index(wid) * fx.Index(64 * 16))
        )
        wid_s = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(wid)))

        def barrier(vmcnt):
            llvm.InlineAsmOp(
                None, [], f"s_waitcnt vmcnt({vmcnt}) lgkmcnt(0)\n\ts_barrier", "", has_side_effects=True
            )

        def dma(rsrc, lds_ptr, goff, tail, pol):
            if const_expr(tail is None):
                llvm.InlineAsmOp(
                    None, [lds_ptr, goff, rsrc],
                    f"s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen {pol} lds",
                    "s,v,s", has_side_effects=True,
                )
            else:
                if wid_s < fx.Int32(tail):
                    llvm.InlineAsmOp(
                        None, [lds_ptr, goff, rsrc],
                        f"s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen {pol} lds",
                        "s,v,s", has_side_effects=True,
                    )

        def dma_tile(ops, rsrc, lds_i64, rows, row_off, row_lim, count, tail, k_off, buf, pol):
            lds_p = None
            for ii in range_constexpr(count):
                gtid = THREADS * ii + tid
                r = gtid // KV
                col_bytes = (gtid % KV * 16) ^ (r % KV * 16)
                row = row_off + r
                if const_expr(row_lim is not None):
                    row = arith.select(
                        arith.cmpi(arith.CmpIPredicate.ult, fx.Index(row), fx.Index(row_lim)),
                        fx.Index(row), fx.Index(0),
                    )
                goff = _as_i32(fx.Index(row) * fx.Index(k * 2)) + _as_i32(k_off * 2) + _as_i32(col_bytes)
                if const_expr(lds_p is None):
                    base = lds_i64 + fx.Int64(
                        arith.index_cast(T.i64, fx.Index(buf) * fx.Index(rows * BK * 2))
                    )
                    lds_p = _gep(_lds_ptr(base), warp_offset)
                else:
                    lds_p = _gep(lds_p, static_byte_offset=THREADS * 16)
                t = tail if (ii == count - 1 and tail < WAVES) else None
                ops.append((rsrc, lds_p, goff, t, pol))

        def dma_ops(kb, buf):
            ops = []
            k_off = _as_i32(fx.Int32(kb) * BK + ks_begin)
            dma_tile(ops, b_rsrc, b_lds_i64, BN, n_off, None, B_DMA, B_TAIL, k_off, buf, BPOL)
            dma_tile(ops, a_rsrc, a_lds_i64, BM, m_off, m, A_DMA, A_TAIL, k_off, buf, "sc0")
            return ops

        def lds_frag(base_ptr, rows, buf, row, kcol):
            col_bytes = (kcol * 2) ^ (row % KV * 16)
            off = fx.Int64(buf) * (rows * BK) + fx.Int64(row) * BK + fx.Int64(col_bytes // 2)
            return fx.ptr_load(base_ptr + off, result_type=bf16x8)

        def read_frags(buf, ks=0):
            b = fx.Index(buf)
            kc = ks * 32 + frag_k
            fr = [lds_frag(a_lds_ptr, BM, b, warp_m + i * 16 + frag_r, kc) for i in range_constexpr(MS)]
            fr += [lds_frag(b_lds_ptr, BN, b, warp_n + j * 16 + frag_r, kc) for j in range_constexpr(NS)]
            return fr

        def mma(a, b, c, in_agpr):
            cls = "a" if in_agpr else "v"
            if const_expr(c is None):
                return llvm.InlineAsmOp(
                    T.vec(4, T.f32), [fx.arith.unwrap(a), fx.arith.unwrap(b)],
                    "v_mfma_f32_16x16x32_bf16 $0, $1, $2, 0", f"=&{cls},v,v",
                ).result
            return llvm.InlineAsmOp(
                T.vec(4, T.f32), [fx.arith.unwrap(a), fx.arith.unwrap(b), fx.arith.unwrap(c)],
                "v_mfma_f32_16x16x32_bf16 $0, $1, $2, $3", f"={cls},v,v,0",
            ).result

        def step(fr, acc, ops, read_buf, read_ks=0):
            """One K stage of MFMAs in program order; the DMA issues and the next stage's
            fragment reads sit at fixed MFMA slots."""
            out = list(acc)
            nfr = []
            d_at, r_at = {}, {}
            for q in range_constexpr(len(ops)):
                d_at.setdefault(int(ops[q][0] * NF), []).append(q)
            ops = [o for _, o in ops]
            rd = []
            if const_expr(read_buf is not None):
                r_lo, r_hi = SCHED_R
                for q in range_constexpr(NR):
                    r_at.setdefault(int(r_lo * NF + q * (r_hi - r_lo) * NF / NR), []).append(q)
                b = fx.Index(read_buf)
                rd = [(a_lds_ptr, BM, warp_m + i * 16 + frag_r) for i in range_constexpr(MS)]
                rd += [(b_lds_ptr, BN, warp_n + j * 16 + frag_r) for j in range_constexpr(NS)]
            idx = 0
            for i in range_constexpr(MS):
                for j in range_constexpr(NS):
                    for q in d_at.get(idx, []):
                        dma(*ops[q])
                    for q in r_at.get(idx, []):
                        p, rows, row = rd[q]
                        nfr.append(lds_frag(p, rows, b, row, read_ks * 32 + frag_k))
                    f = i * NS + j
                    out[f] = mma(fr[i], fr[MS + j], out[f], f < 64)
                    rocdl.sched_barrier(0)
                    idx += 1
            return out, nfr

        # prologue: stages 0..NBUF-1 in flight, stage 0 read into registers
        for s in range_constexpr(NBUF):
            for op in dma_ops(s, s):
                dma(*op)
        barrier((NBUF - 1) * D_MIN)
        fr = read_frags(0)
        rocdl.sched_barrier(0)
        # the first MFMAs write the accumulators with src2 = 0
        acc = [None] * NF
        for ks in range_constexpr(K_STEPS - 1):
            acc, fr = step(fr, acc, [], 0, ks + 1)

        def body(kb, fr, acc, issue, vm):
            """Enters holding stage kb's last K step; leaves holding stage kb+1's."""
            cur = fx.Index(kb) % NBUF
            nxt = (cur + 1) % NBUF
            # stage kb+1 landed in every wave; every wave has read stage kb
            barrier(vm)
            ops = dma_ops(kb + NBUF, cur) if issue else []
            # SCHED_D spans the stage's K steps: [0, K_STEPS)
            d_lo, d_hi = SCHED_D
            parts = [[] for _ in range(K_STEPS)]
            for q in range_constexpr(len(ops)):
                pos = d_lo + q * (d_hi - d_lo) / max(1, len(ops))
                parts[min(K_STEPS - 1, int(pos))].append((pos - int(pos), ops[q]))
            acc, fr = step(fr, acc, parts[0], nxt, 0)
            for ks in range_constexpr(K_STEPS - 1):
                acc, fr = step(fr, acc, parts[ks + 1], nxt, ks + 1)
            return acc, fr

        acc, fr = body(fx.Int32(0), fr, acc, True, (NBUF - 2) * D_MIN)
        init = [fx.Int32(1)] + fr + acc
        for it, st in range(1, LOOPS - NBUF, 1, init=init):
            kb = st[0]
            acc, nfr = body(kb, st[1 : 1 + NR], st[1 + NR :], True, (NBUF - 2) * D_MIN)
            res = yield [kb + fx.Int32(1)] + nfr + acc
        fr = res[1 : 1 + NR]
        acc = res[1 + NR :]
        for t in range_constexpr(NBUF - 1):
            kb = LOOPS - NBUF + t
            acc, fr = body(fx.Int32(kb), fr, acc, False, (NBUF - 2 - t) * D_MIN)
        acc, _ = step(fr, acc, [], None)
        # the hazard recognizer cannot see MFMAs inside inline asm
        llvm.InlineAsmOp(None, [], "s_nop 7\n\ts_nop 7\n\ts_nop 7", "", has_side_effects=True)
        # pass every accumulator through an ordered no-op so no read moves above the nops
        acc = [
            llvm.InlineAsmOp(
                T.vec(4, T.f32), [fx.arith.unwrap(x)], "", "=a,0" if f < 64 else "=v,0",
                has_side_effects=True,
            ).result
            for f, x in enumerate(acc)
        ]

        def store_c(acc):
            # C: fragments -> LDS (bf16) -> 16 B rows
            gpu.barrier()
            c_m = lane // 16 * 4
            c_n = lane % 16
            for i in range_constexpr(MS):
                for j in range_constexpr(NS):
                    cast = Vector(acc[i * NS + j]).to(fx.BFloat16)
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
                    row = arith.select(g < fx.Int32(C_CH), fx.Int32(row), fx.Int32(m))
                if row < fx.Int32(m):
                    v = fx.ptr_load(c_lds_ptr + fx.Int64(r * BN + cc), result_type=bf16x8)
                    _bstore(v, c_rsrc, (row * n + n_off + cc) * 2)

        def fold(acc):
            w_rsrc = _rsrc(W, WS * 4)
            tag = _launch_tag()
            tile_vec0 = tile_id * (WAVES * NF * 64)
            frag_base = (tile_id * WAVES + wid) * NF
            for f in range_constexpr(NF):
                off = ((s_idx * (TILES * WAVES * NF) + frag_base + f) * 64 + lane) * 16
                _bstore(Vector(acc[f]), w_rsrc, off, _SC01)
            rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            arr = FLAG_B + tile_id * FLB
            if tid == fx.Int32(0):
                _store_tag(w_rsrc, arr + s_idx * _TAG_B, tag)

            def nready():
                return fx.Int32(_count_ready(w_rsrc, arr, SPLIT, tag))

            nr = nready()
            polls = fx.Int32(0)
            while (nr != fx.Int32(SPLIT)) & (polls < fx.Int32(1 << 16)):
                rocdl_d.s_sleep(1)
                nr = nready()
                polls = polls + fx.Int32(1)
            ready = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, _as_i32(nr), fx.arith.constant(SPLIT)).result
            nan4 = fx.arith.unwrap(fx.constant_vector(float("nan"), T.f32x4))
            v_lo = s_idx * DQ
            for g0 in range_constexpr(0, DRI, RG):
                grp = []
                for i in range_constexpr(g0, min(DRI, g0 + RG)):
                    v = v_lo + tid + i * THREADS
                    ok = (v < v_lo + DQ) & (v < fx.Int32(DV))
                    vc = arith.select(ok, fx.Int32(v), fx.Int32(0))
                    vals = [
                        Vector(_bload(T.f32x4, w_rsrc, (fx.Int32(sp * TILES * WAVES * NF * 64) + tile_vec0 + vc) * 16, _SC01))
                        for sp in range_constexpr(SPLIT)
                    ]
                    grp.append((vc, ok, vals))
                for vc, ok, vals in grp:
                    tot = vals[0]
                    for sp in range_constexpr(1, SPLIT):
                        tot = tot + vals[sp]
                    tot = Vector(std_arith.SelectOp(ready, fx.arith.unwrap(tot), nan4).result)
                    cast = tot.to(fx.BFloat16)
                    ln = vc % 64
                    fw = vc // 64
                    wv = fw // NF
                    ff = fw % NF
                    r0 = m_off + (wv // WN) * WARP_M + (ff // NS) * 16 + (ln // 16) * 4
                    col = n_off + (wv % WN) * WARP_N + (ff % NS) * 16 + ln % 16
                    for e in range_constexpr(4):
                        row = r0 + e
                        okr = ok & (row < fx.Int32(m))
                        _bstore(cast[e], c_rsrc, arith.select(okr, fx.Int32((row * n + col) * 2), fx.Int32(0x7FFFFFF0)))

        def fold_last(acc):
            w_rsrc = _rsrc(W, WS * 4)
            tag = _launch_tag()
            frag_base = (tile_id * WAVES + wid) * NF
            arr = FLAG_B + tile_id * FLB
            if s_idx == fx.Int32(SPLIT - 1):
                nr = fx.Int32(_count_ready(w_rsrc, arr, SPLIT - 1, tag))
                polls = fx.Int32(0)
                while (nr != fx.Int32(SPLIT - 1)) & (polls < fx.Int32(_MAX_POLLS)):
                    rocdl_d.s_sleep(1)
                    nr = fx.Int32(_count_ready(w_rsrc, arr, SPLIT - 1, tag))
                    polls = polls + fx.Int32(1)
                ready = std_arith.CmpIOp(
                    std_arith.CmpIPredicate.eq, _as_i32(nr), fx.arith.constant(SPLIT - 1)
                ).result
                nan4 = fx.arith.unwrap(fx.constant_vector(float("nan"), T.f32x4))
                sums = []
                for f in range_constexpr(NF):
                    tot = None
                    for sp in range_constexpr(SPLIT - 1):
                        off = ((sp * (TILES * WAVES * NF) + frag_base + f) * 64 + lane) * 16
                        v = Vector(_bload(T.f32x4, w_rsrc, off, _SC01))
                        tot = v if tot is None else tot + v
                    tot = tot + Vector(acc[f])
                    sums.append(Vector(std_arith.SelectOp(ready, fx.arith.unwrap(tot), nan4).result))
                store_c(sums)
            else:
                for f in range_constexpr(NF):
                    off = ((s_idx * (TILES * WAVES * NF) + frag_base + f) * 64 + lane) * 16
                    _bstore(Vector(acc[f]), w_rsrc, off, _SC01)
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                if tid == fx.Int32(0):
                    _store_tag(w_rsrc, arr + s_idx * _TAG_B, tag)

        if const_expr(SPLIT == 1):
            store_c(acc)
        elif const_expr(LAST):
            fold_last(acc)
        else:
            fold(acc)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, stream: fx.Stream):
        gemm_n4096_k8192_big(A, B, C, W).launch(grid=(PROD, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch, WS


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("gemm_n4096_k8192 expects trans_b=True and no bias")
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    launch, ws_numel = _launcher(a.shape[0])
    ws = torch.empty((ws_numel,), dtype=torch.float32, device=a.device) if ws_numel else out
    launch(a, b, out, ws, stream=stream)
