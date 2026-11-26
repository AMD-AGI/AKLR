"""FlyDSL bf16 GEMM out[m, _N] = a[m, _K] @ b[_N, _K]^T in one launch of one workgroup per CU.
Small m streams a strip of B per workgroup; larger m runs MFMA tiles split over K: each split
publishes its packed partial and counts itself in, and the last to arrive folds all in split order.
"""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, vector
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.compiler import from_c_void_p
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector, as_ir_value

_N = 6144
_K = 16384
_BK = 64  # K elements per pipeline stage

# m upper bound -> (tile_m, tile_n, m_warps, n_warps, stages, split_k, stagger)
# of _build; each row fills every CU once. A tile starts its K walk at block (tile * stagger) mod the
# loop count, so concurrent tiles spread their B reads over the HBM channels.
_CONFIGS = types.MappingProxyType(
    {
        32: (32, 96, 2, 2, 8, 4, 1),
        64: (64, 96, 4, 2, 6, 4, 1),
        128: (128, 192, 4, 2, 4, 8, 3),
    }
)
# small m: m upper bound -> (BLOCK_K, STAGES, TILE_N, stagger) of _build_skinny; short K blocks and
# a deep ring keep more of B's stream in flight per CU
_SKINNY = types.MappingProxyType({16: (128, 12, 32, 1)})

_XCDS = 8
_CUS = 256
_WARP = 64
_OOB = 0x7FFFFFF0  # buffer offset past every descriptor: the access is dropped
# vmcnt counts at most this many outstanding loads, so a stage's DMAs must fit under it
_VMCNT_LIMIT = 63
_LDS_LIMIT = 160 * 1024
_NT = "sc0 nt"  # B is read once: stream it past the caches

# sc0 | sc1: system-scope access that bypasses the non-coherent caches, so a split's partials and
# the arrival counters meet across XCDs without an L2 writeback or invalidate
_SC01 = 17
_COUNTER_LINE = 32  # dwords per tile counter: one cache line
# Per-call counter workspace, zeroed before the GEMM launch.
_COUNTER_BYTES = 64 * _COUNTER_LINE * 4
# packed fold: fragments whose plane loads are issued before any is unpacked
_FOLD_BATCH = 3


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


def _rsrc(ptr, nbytes):
    """Buffer descriptor of nbytes built straight from a raw pointer argument."""
    addr = fx.Int64(fx.ptrtoint(ptr))
    base = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), fx.arith.unwrap(addr)).result
    return rocdl.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"),
        base,
        fx.arith.unwrap(arith.constant(0, type=T.i16)),
        fx.arith.unwrap(arith.constant(nbytes, type=T.i64)),
        fx.arith.unwrap(arith.constant((7 << 12) | (4 << 15), type=T.i32)),
    ).result


def _ptr(tensor, dtype):
    return from_c_void_p(dtype, tensor.data_ptr(), assumed_align=16)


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


def _dma(rsrc, lds_ptr, goff, pol):
    llvm.InlineAsmOp(
        None,
        [lds_ptr, goff, rsrc],
        f"s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen {pol} lds",
        "s,v,s",
        has_side_effects=True,
    )


def _barrier(vmcnt):
    llvm.InlineAsmOp(
        None, [], f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier", "", has_side_effects=True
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


def _ci(v):
    return fx.arith.constant(v)


def _perm(hi, lo, sel):
    """v_perm_b32: byte i of the result is byte sel[i] of the eight bytes (lo, hi); selector
    byte twelve gives a zero byte."""
    return llvm.call_intrinsic(T.i32, "llvm.amdgcn.perm", [hi, lo, _ci(sel)], [], [])


def _pack24(frag):
    """Four fp32 rounded half away from zero to their top 24 bits, packed into three dwords.
    Inf stays Inf; a NaN keeps its exponent unless its mantissa is all ones in its top 16
    bits, which neither finite bf16 inputs nor the MFMA's canonical NaN can produce."""
    u = [
        std_arith.AddIOp(
            std_arith.BitcastOp(T.i32, vector.extract(frag, [], [e])).result, _ci(0x80)
        ).result
        for e in range(4)
    ]
    d0 = _perm(u[1], u[0], 0x05030201)
    d1 = _perm(u[2], u[1], 0x06050302)
    d2 = _perm(u[3], u[2], 0x07060503)
    return vector.from_elements(T.vec(3, T.i32), [d0, d1, d2])


def _unpack24(d):
    """The inverse of _pack24: three dwords back to four fp32."""
    d0, d1, d2 = (vector.extract(d, [], [i]) for i in range(3))
    f = [
        _perm(d0, d0, 0x0201000C),
        _perm(d1, d0, 0x0504030C),
        _perm(d2, d1, 0x0403020C),
        _perm(d2, d2, 0x0302010C),
    ]
    iv = vector.from_elements(T.vec(4, T.i32), f)
    return vector.BitCastOp(T.f32x4, iv).result


def _global_ptr(ptr, byte_off):
    addr = fx.Int64(fx.ptrtoint(ptr)) + fx.Int64(byte_off)
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<1>"), fx.arith.unwrap(addr)).result


def _build(m, BM, BN, WM, WN, STAGES, SPLIT, STAGGER):
    n, k = _N, _K
    # every byte offset fits an i32 and stays below the dropped-access offset
    assert n * k * 2 < _OOB and m * k * 2 < _OOB
    WAVES = WM * WN
    THREADS = WAVES * _WARP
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
    assert ks * SPLIT == k and ks % _BK == 0
    LOOPS = ks // _BK
    assert LOOPS >= STAGES >= 2 and LOOPS & (LOOPS - 1) == 0
    K_STEPS = _BK // 32
    KV = _BK // 8  # 16-byte vectors per LDS row
    # 16-byte chunks per tile; the last pass may cover only the first waves
    A_CH = BM * KV
    B_CH = BN * KV
    A_DMA = (A_CH + THREADS - 1) // THREADS
    B_DMA = (B_CH + THREADS - 1) // THREADS
    for ch in (A_CH, B_CH):
        assert ch % _WARP == 0 and ch >= THREADS
    A_TAIL = (A_CH - (A_DMA - 1) * THREADS) // _WARP  # waves issuing the last pass
    B_TAIL = (B_CH - (B_DMA - 1) * THREADS) // _WARP
    # vmcnt is per wave: wait on the fewest loads any wave issues per stage
    WAIT = A_DMA - (A_TAIL < WAVES) + B_DMA - (B_TAIL < WAVES)
    assert (STAGES - 2) * (A_DMA + B_DMA) < _VMCNT_LIMIT
    # split-major: workgroup L runs on XCD L mod _XCDS and each K split owns XPS of them, so each
    # XCD's L2 holds one K slice of A
    assert _XCDS % SPLIT == 0 and (TILES * SPLIT) % _XCDS == 0
    XPS = _XCDS // SPLIT
    SLOTS = TILES * SPLIT // _XCDS  # workgroups per XCD
    assert XPS * SLOTS == TILES
    PLANE = TILES * WAVES * NF  # fragments per partial plane, one plane per split
    LANE_BYTES = 12  # bytes per lane and fragment: three packed dwords
    ws_numel = SPLIT * PLANE * _WARP * LANE_BYTES // 4
    assert TILES * _COUNTER_LINE * 4 <= _COUNTER_BYTES
    AS_ELEMS = STAGES * BM * _BK
    BS_ELEMS = STAGES * BN * _BK

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, AS_ELEMS + BS_ELEMS, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n6144_k16384_hgemm(
        A: fx.Pointer, B: fx.Pointer, C: fx.Pointer, W: fx.Pointer, S: fx.Pointer
    ):
        bf16x8 = fx.Vector.make_type(8, fx.BFloat16)
        a_rsrc = _rsrc(A, m * k * 2)
        b_rsrc = _rsrc(B, n * k * 2)
        c_rsrc = _rsrc(C, m * n * 2)
        lds = fx.SharedAllocator().allocate(SharedStorage)
        a_lds_ptr = lds.buf.peek().ptr
        b_lds_ptr = a_lds_ptr + fx.Int64(AS_ELEMS)
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = fx.Int64(fx.ptrtoint(b_lds_ptr))

        tid = fx.thread_idx.x
        wid = tid // _WARP
        lane = tid % _WARP
        lin = fx.Int32(fx.block_idx.x)
        xcd_l = lin % _XCDS
        bid = fx.Int32(
            rocdl.readfirstlane(T.i32, _as_i32(xcd_l % XPS * SLOTS + lin // _XCDS))
        )
        s_idx = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(xcd_l // XPS)))
        block_m = bid // N_BLOCKS
        block_n = bid % N_BLOCKS
        m_off = block_m * BM
        n_off = block_n * BN
        ks_begin = _as_i32(s_idx * ks)
        k0 = rocdl.readfirstlane(
            T.i32, _as_i32((bid * fx.Int32(STAGGER)) & fx.Int32(LOOPS - 1))
        )

        def kpos(j):
            j = (fx.Int32(j) + fx.Int32(k0)) & fx.Int32(LOOPS - 1)
            return ks_begin + _as_i32(j * _BK)

        warp_m = wid // WN * WARP_M
        warp_n = wid % WN * WARP_N
        frag_r = lane % 16
        frag_k = lane // 16 * 8

        warp_offset = rocdl.readfirstlane(
            T.i64, arith.index_cast(T.i64, fx.Index(wid) * fx.Index(_WARP * 16))
        )
        wid_s = None
        if const_expr(A_TAIL < WAVES or B_TAIL < WAVES):
            wid_s = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(wid)))

        def dma_tile(
            rsrc, lds_i64, rows, row_off, row_lim, count, tail, k_off, stage, pol="sc0"
        ):
            lds_p = None
            for ii in range_constexpr(count):
                gtid = THREADS * ii + tid
                r = gtid // KV
                col_bytes = (gtid % KV * 16) ^ (r % KV * 16)
                row = row_off + r
                if const_expr(row_lim is not None):
                    row = arith.select(
                        arith.cmpi(
                            arith.CmpIPredicate.ult, fx.Index(row), fx.Index(row_lim)
                        ),
                        fx.Index(row),
                        fx.Index(0),
                    )
                goff = (
                    _as_i32(fx.Index(row) * fx.Index(k * 2))
                    + _as_i32(k_off * 2)
                    + _as_i32(col_bytes)
                )
                if const_expr(lds_p is None):
                    base = lds_i64 + fx.Int64(
                        arith.index_cast(
                            T.i64, fx.Index(stage) * fx.Index(rows * _BK * 2)
                        )
                    )
                    lds_p = _gep(_lds_ptr(base), warp_offset)
                else:
                    lds_p = _gep(lds_p, static_byte_offset=THREADS * 16)
                if const_expr(ii == count - 1 and tail < WAVES):
                    if wid_s < fx.Int32(tail):
                        _dma(rsrc, lds_p, goff, pol)
                else:
                    _dma(rsrc, lds_p, goff, pol)

        def dma_a(k_off, stage):
            dma_tile(a_rsrc, a_lds_i64, BM, m_off, m, A_DMA, A_TAIL, k_off, stage)

        def dma_b(k_off, stage):
            dma_tile(
                b_rsrc, b_lds_i64, BN, n_off, None, B_DMA, B_TAIL, k_off, stage, _NT
            )

        def lds_frag(base_ptr, rows, stage, row, kcol):
            col_bytes = (kcol * 2) ^ (row % KV * 16)
            off = (
                fx.Int64(stage) * (rows * _BK)
                + fx.Int64(row) * _BK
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
                            T.vec(4, T.f32),
                            [a_fr[i], b_fr[j], out[i * NS + j], 0, 0, 0],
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

            acc0 = [arith.constant_vector(0.0, T.vec(4, T.f32))] * NF
            init_state = [fx.Int32(0), arith.constant(0, index=True)] + acc0
            for _, state in range(0, LOOPS - (STAGES - 1), 1, init=init_state):
                k_offset = state[0]
                cur = fx.Index(state[1])
                frags = state[2:]
                nxt = (cur + 1) % STAGES
                wst = (cur + STAGES - 1) % STAGES
                _barrier((STAGES - 2) * WAIT)
                dma_b(kpos(k_offset + (STAGES - 1)), wst)
                dma_a(kpos(k_offset + (STAGES - 1)), wst)
                new = compute(cur, frags)
                hot_loop_scheduler()
                results = yield [k_offset + fx.Int32(1), nxt] + new
            cur = fx.Index(results[1])
            m_frags = results[2:]
            for st in range_constexpr(STAGES - 1):
                _barrier((STAGES - 2 - st) * WAIT)
                m_frags = compute(cur, m_frags)
                cur = (cur + 1) % STAGES
            return m_frags

        w_rsrc = _rsrc(W, ws_numel * 4)

        c_frags = mainloop()

        frag_base = (bid * WAVES + wid) * NF

        def row0(wave_m, f):
            return m_off + wave_m + (f // NS) * 16 + lane // 16 * 4

        def own_off(plane, f):
            """This wave's fragment f in a plane; rows past m go to the dropped offset."""
            off = ((plane * PLANE + frag_base + f) * _WARP + lane) * LANE_BYTES
            if const_expr(M_BLOCKS * BM > m):
                live = row0(warp_m, f) < fx.Int32(m)
                off = arith.select(live, fx.Int32(off), fx.Int32(_OOB))
            return off

        def store_frag(cast, r0, col):
            for e in range_constexpr(4):
                row = r0 + e
                ok = row < fx.Int32(m)
                coff = arith.select(ok, fx.Int32((row * n + col) * 2), fx.Int32(_OOB))
                _bstore(cast[e], c_rsrc, coff)

        counter = _global_ptr(S, bid * (_COUNTER_LINE * 4))
        packed = [_pack24(fx.arith.unwrap(c_frags[f])) for f in range_constexpr(NF)]
        for f in range_constexpr(NF):
            _bstore(packed[f], w_rsrc, own_off(s_idx, f), _SC01)
        # the partials bypass the non-coherent caches: once stored they are visible on every XCD
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        arrived_lds = _lds_ptr(a_lds_i64)
        if tid == fx.Int32(0):
            before = llvm.atomicrmw(
                llvm.AtomicBinOp.add,
                counter,
                fx.arith.constant(1, type=T.i64),
                llvm.AtomicOrdering.monotonic,
                syncscope="agent",
            )
            llvm.StoreOp(std_arith.TruncIOp(T.i32, before).result, arrived_lds)
        gpu.barrier()
        arrived = rocdl.readfirstlane(T.i32, llvm.LoadOp(T.i32, arrived_lds).result)
        if fx.Int32(arrived) == fx.Int32(SPLIT - 1):
            if tid == fx.Int32(0):
                llvm.atomicrmw(
                    llvm.AtomicBinOp.xchg,
                    counter,
                    fx.arith.constant(0, type=T.i64),
                    llvm.AtomicOrdering.monotonic,
                    syncscope="agent",
                )
            for f0 in range_constexpr(0, NF, _FOLD_BATCH):
                fs = list(range_constexpr(f0, min(f0 + _FOLD_BATCH, NF)))
                raw = {}
                for f in fs:
                    for sp in range_constexpr(SPLIT):
                        mine = s_idx == fx.Int32(sp)
                        off = arith.select(
                            mine, fx.Int32(_OOB), fx.Int32(own_off(sp, f))
                        )
                        raw[f, sp] = _bload(T.vec(3, T.i32), w_rsrc, off, _SC01)
                for f in fs:
                    tot = None
                    for sp in range_constexpr(SPLIT):
                        mine = as_ir_value(s_idx == fx.Int32(sp))
                        part = std_arith.SelectOp(mine, packed[f], raw[f, sp]).result
                        v = Vector(_unpack24(part))
                        tot = v if tot is None else tot + v
                    cast = tot.to(fx.BFloat16)
                    col = n_off + warp_n + (f % NS) * 16 + lane % 16
                    store_frag(cast, row0(warp_m, f), col)

    @flyc.jit
    def launch(
        A: fx.Pointer,
        B: fx.Pointer,
        C: fx.Pointer,
        W: fx.Pointer,
        S: fx.Pointer,
        stream: fx.Stream,
    ):
        gemm_n6144_k16384_hgemm(A, B, C, W, S).launch(
            grid=(TILES * SPLIT, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch, ws_numel


def _build_skinny(m, BLOCK_K, STAGES, TILE_N, STAGGER):
    WAVES = 4
    BT = WAVES * _WARP
    KB16 = BLOCK_K * 2 // 16  # 16-byte chunks per tile row
    ROW_BYTES = BLOCK_K * 2
    TILE_M = -(-m // 16) * 16
    assert (TILE_M * KB16) % BT == 0
    NJ = TILE_N // 16
    SW = _N // _CUS  # columns of B per strip: one strip per CU
    assert SW * _CUS == _N and SW <= TILE_N
    A_CNT = min(TILE_M * KB16 // BT, -(-m * KB16 // BT))
    B_CNT = TILE_N * KB16 // BT
    assert B_CNT * BT == TILE_N * KB16
    WAIT = A_CNT + B_CNT
    assert (STAGES - 2) * WAIT < _VMCNT_LIMIT
    K_LOOPS = _K // BLOCK_K
    assert K_LOOPS * BLOCK_K == _K
    assert K_LOOPS >= STAGES and K_LOOPS & (K_LOOPS - 1) == 0
    K_SLICE = BLOCK_K // WAVES
    WK_STEPS = K_SLICE // 32
    assert WK_STEPS >= 1
    M_STEPS = TILE_M // 16
    A_STAGE = TILE_M * ROW_BYTES
    STAGE_BYTES = A_STAGE + TILE_N * ROW_BYTES
    C_STRIDE = TILE_N + 4
    SCR_BYTES = WAVES * TILE_M * C_STRIDE * 4
    LDS_BYTES = max(STAGES * STAGE_BYTES, SCR_BYTES)
    assert LDS_BYTES <= _LDS_LIMIT
    OUT_ELEMS = TILE_M * TILE_N
    OUT_PASSES = OUT_ELEMS // BT
    assert OUT_PASSES * BT == OUT_ELEMS

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, LDS_BYTES // 2, 16]

    @flyc.kernel(known_block_size=[BT, 1, 1])
    def gemm_n6144_k16384_skinny(
        A: fx.Pointer, B: fx.Pointer, C: fx.Pointer, W: fx.Pointer
    ):
        lds = fx.SharedAllocator().allocate(SharedStorage)
        lds_base = fx.Int64(fx.ptrtoint(lds.buf.peek().ptr))
        tid = fx.thread_idx.x
        wid = tid // _WARP
        lane = tid % _WARP
        t = fx.Int32(fx.block_idx.x)
        a_rsrc = _rsrc(A, m * _K * 2)
        b_rsrc = _rsrc(B, _N * _K * 2)
        c_rsrc = _rsrc(C, m * _N * 2)
        n_off = t * SW

        warp_off = rocdl.readfirstlane(
            T.i64, arith.index_cast(T.i64, fx.Index(wid) * (_WARP * 16))
        )

        a_goff = []
        for i in range_constexpr(A_CNT):
            g = BT * i + tid
            row = g // KB16
            ch = (g % KB16) ^ (row % KB16)
            a_goff.append(_as_i32(fx.Int32(row) * (_K * 2) + fx.Int32(ch) * 16))
        b_goff = []
        for i in range_constexpr(B_CNT):
            g = BT * i + tid
            row = fx.Int32(g // KB16)
            ch = (g % KB16) ^ (g // KB16 % KB16)
            bo = (n_off + row) * (_K * 2) + fx.Int32(ch) * 16
            bo = arith.select(row < fx.Int32(SW), fx.Int32(bo), fx.Int32(_OOB - _K * 2))
            b_goff.append(_as_i32(bo))

        def stage_base_of(stage):
            return lds_base + fx.Int64(
                arith.index_cast(T.i64, fx.Index(stage) * STAGE_BYTES)
            )

        # strip t starts its K walk at block (t * stagger) mod the loop count: an odd stagger
        # keeps every block-sized column offset of B's rows in flight at once
        k0 = rocdl.readfirstlane(
            T.i32, _as_i32((t * fx.Int32(STAGGER)) & fx.Int32(K_LOOPS - 1))
        )

        def issue_stage(kt, stage):
            kt = (fx.Int32(kt) + fx.Int32(k0)) & fx.Int32(K_LOOPS - 1)
            k_bytes = _as_i32(kt * fx.Int32(BLOCK_K * 2))
            sb = stage_base_of(stage)
            a_base = _lds_ptr(sb + fx.Int64(warp_off))
            b_base = _lds_ptr(sb + fx.Int64(A_STAGE) + fx.Int64(warp_off))
            for i in range_constexpr(A_CNT):
                p = _gep(a_base, static_byte_offset=i * BT * 16)
                _dma(a_rsrc, p, std_arith.AddIOp(a_goff[i], k_bytes).result, "sc0")
            for i in range_constexpr(B_CNT):
                p = _gep(b_base, static_byte_offset=i * BT * 16)
                _dma(b_rsrc, p, std_arith.AddIOp(b_goff[i], k_bytes).result, _NT)

        lrow = lane % 16
        lk = lane // 16
        wk = wid
        b_roff = []
        a_roff = []
        for kk in range_constexpr(WK_STEPS):
            chunk = wk * (K_SLICE // 8) + kk * 4 + lk
            bo = []
            for j in range_constexpr(NJ):
                r = j * 16 + lrow
                bo.append(A_STAGE + r * ROW_BYTES + (chunk ^ (r % KB16)) * 16)
            b_roff.append(bo)
            offs = []
            for mi in range_constexpr(M_STEPS):
                r = mi * 16 + lrow
                offs.append(r * ROW_BYTES + (chunk ^ (r % KB16)) * 16)
            a_roff.append(offs)

        vec8_bf16 = T.vec(8, T.bf16)
        vec4_f32 = T.vec(4, T.f32)

        def lds_load(addr_i64, ty, alignment=16):
            return llvm.LoadOp(ty, _lds_ptr(addr_i64), alignment=alignment).result

        def lds_at(base, off):
            return base + fx.Int64(arith.index_cast(T.i64, fx.Index(off)))

        def compute_stage(stage, accs):
            sb = stage_base_of(stage)
            new = list(accs)
            for kk in range_constexpr(WK_STEPS):
                bfs = [
                    lds_load(lds_at(sb, b_roff[kk][j]), vec8_bf16)
                    for j in range_constexpr(NJ)
                ]
                afs = [
                    lds_load(lds_at(sb, a_roff[kk][mi]), vec8_bf16)
                    for mi in range_constexpr(M_STEPS)
                ]
                rocdl.sched_barrier(0)
                for mi in range_constexpr(M_STEPS):
                    for j in range_constexpr(NJ):
                        new[mi * NJ + j] = rocdl.mfma_f32_16x16x32_bf16(
                            vec4_f32, [afs[mi], bfs[j], new[mi * NJ + j], 0, 0, 0]
                        )
            return new

        def hot_loop_scheduler():
            for _ in range_constexpr(WAIT):
                rocdl.sched_vmem(1)
            for _ in range_constexpr(WK_STEPS):
                rocdl.sched_dsrd(NJ + M_STEPS)
                rocdl.sched_mfma(M_STEPS * NJ)
            rocdl.sched_barrier(0)

        accs = [arith.constant_vector(0.0, vec4_f32)] * (M_STEPS * NJ)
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
            _barrier((STAGES - 2) * WAIT)
            issue_stage(k_off + fx.Int32(STAGES - 1), wr)
            cs_new = compute_stage(cur, cs)
            hot_loop_scheduler()
            results = yield [k_off + fx.Int32(1), nxt] + cs_new
        cur = fx.Index(results[1])
        accs = results[2:]
        for s in range_constexpr(STAGES - 1):
            _barrier((STAGES - 2 - s) * WAIT)
            accs = compute_stage(cur, accs)
            cur = (cur + 1) % STAGES

        # per-wave fp32 partials -> LDS scratch [wave][row][C_STRIDE], then a fixed-order sum
        # over the K waves, one bf16 element per thread and pass
        _barrier(0)
        for mi in range_constexpr(M_STEPS):
            for j in range_constexpr(NJ):
                val = as_ir_value(accs[mi * NJ + j])
                for i in range_constexpr(4):
                    row = mi * 16 + lk * 4 + i
                    off = ((wk * TILE_M + row) * C_STRIDE + j * 16 + lrow) * 4
                    v = llvm.ExtractElementOp(val, _ci(i)).result
                    llvm.StoreOp(v, _lds_ptr(lds_at(lds_base, off)), alignment=4)
        _barrier(0)
        for p in range_constexpr(OUT_PASSES):
            e = tid + p * BT
            orow = e // TILE_N
            ocol = e % TILE_N
            tot = None
            for w in range_constexpr(WAVES):
                off = (
                    (fx.Index(w * TILE_M) + fx.Index(orow)) * C_STRIDE + fx.Index(ocol)
                ) * 4
                v = lds_load(lds_at(lds_base, off), T.f32, alignment=4)
                tot = v if tot is None else std_arith.AddFOp(tot, v).result
            outv = std_arith.TruncFOp(T.bf16, tot).result
            ok = (fx.Int32(orow) < fx.Int32(m)) & (fx.Int32(ocol) < fx.Int32(SW))
            c_off = arith.select(
                ok,
                fx.Int32((fx.Int32(orow) * _N + n_off + fx.Int32(ocol)) * 2),
                fx.Int32(_OOB),
            )
            _bstore(outv, c_rsrc, c_off)

    @flyc.jit
    def launch(
        A: fx.Pointer,
        B: fx.Pointer,
        C: fx.Pointer,
        W: fx.Pointer,
        S: fx.Pointer,
        stream: fx.Stream,
    ):
        gemm_n6144_k16384_skinny(A, B, C, W).launch(
            grid=(_CUS, 1, 1), block=(BT, 1, 1), stream=stream
        )

    return launch, 0


@functools.cache
def _compiled(m, device):
    """Compile the kernel for this m once, with its first four pointer arguments (eight dwords)
    preloaded into user SGPRs so the first DMA need not wait on kernarg loads."""
    opts = {"amdgpu-kernarg-preload-count": 8}
    if m <= max(_SKINNY):
        launch, ws_numel = _build_skinny(
            m, *_SKINNY[min(bound for bound in _SKINNY if m <= bound)]
        )
    else:
        launch, ws_numel = _build(
            m, *_CONFIGS[min(bound for bound in _CONFIGS if m <= bound)]
        )
    a_ex = torch.empty((m, _K), device=device, dtype=torch.bfloat16)
    b_ex = torch.empty((_N, _K), device=device, dtype=torch.bfloat16)
    c_ex = torch.empty((m, _N), device=device, dtype=torch.bfloat16)
    w_ex = torch.empty((max(ws_numel, 1),), device=device, dtype=torch.float32)
    s_ex = torch.empty((_COUNTER_BYTES,), device=device, dtype=torch.uint8)
    compiled = flyc.compile[{"llvm_options": opts}](
        launch,
        _ptr(a_ex, fx.BFloat16),
        _ptr(b_ex, fx.BFloat16),
        _ptr(c_ex, fx.BFloat16),
        _ptr(w_ex, fx.Float32),
        _ptr(s_ex, fx.Float32),
        fx.Stream(torch.cuda.current_stream(device)),
    )
    return compiled, ws_numel


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None or a.shape[0] > max(_CONFIGS):
        torch.matmul(a, b.t() if trans_b else b, out=out)
        if bias is not None:
            out.add_(bias)
        return
    compiled, ws_numel = _compiled(a.shape[0], a.device)
    # the strip kernel never reads the workspace argument
    ws = out
    counters = out  # the strip kernel never reads the counters
    if ws_numel:
        # kbcheck variant: partials and counters cached per (device, stream, m), the counters zeroed once
        # and returned to 0 by the folding split (no zero kernel per call)
        if torch.cuda.is_current_stream_capturing():
            # kbcheck variant: each capture takes its own slice of a region zeroed once before any capture;
            # the folding split returns each counter to 0, so no zeroing is captured
            ws, counters = _carve(a.shape[0], a.device, ws_numel)
        else:
            ws, counters = _workspace(a.shape[0], a.device, torch.cuda.current_stream(a.device).cuda_stream, ws_numel)
    compiled(
        _ptr(a, fx.BFloat16),
        _ptr(b, fx.BFloat16),
        _ptr(out, fx.BFloat16),
        _ptr(ws, fx.Float32),
        _ptr(counters, fx.Float32),
        fx.Stream(torch.cuda.current_stream(a.device)),
    )


@functools.cache
def _workspace(m, device, stream, ws_numel):
    return (torch.empty((ws_numel,), dtype=torch.float32, device=device),
            torch.zeros((_COUNTER_BYTES,), dtype=torch.uint8, device=device))


_SLICES = 8
_carved = {}


def _pool(m, device, ws_numel):
    """_SLICES (partials, counters) slices, zeroed once; allocate it with an eager call before capturing."""
    return _workspace(m, device, "carve-pool", ws_numel * _SLICES + _COUNTER_BYTES * _SLICES // 4)


def _carve(m, device, ws_numel):
    key = (m, device)
    if key not in _carved:
        raise RuntimeError("make one eager call before capturing: the carve pool is zeroed then")
    i = _carved[key]
    _carved[key] = i + 1
    if i >= _SLICES:
        raise RuntimeError("carve pool exhausted")
    pool = _workspace(m, device, "carve-pool", ws_numel * _SLICES + _COUNTER_BYTES * _SLICES // 4)[0]
    ws = pool[i * ws_numel:(i + 1) * ws_numel]
    base = ws_numel * _SLICES + i * (_COUNTER_BYTES // 4)
    counters = pool[base: base + _COUNTER_BYTES // 4].view(torch.uint8)
    return ws, counters


def prepare_capture(m, device):
    """Zero the carve pool for m (outside any capture)."""
    _, ws_numel = _compiled(m, device)
    pool = _pool(m, device, ws_numel)[0]
    pool.zero_()
    _carved[(m, device)] = 0
