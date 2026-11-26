"""FlyDSL bf16 GEMM out = a @ b^T for small m: a one-launch strip kernel streaming B through an LDS DMA ring, or
split K summed in fixed order by a second launch."""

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

_N = 6144
_K = 6144

# m upper bound -> (BLOCK_K, STAGES) of the strip kernel
_STRIP = types.MappingProxyType(
    {
        8: (256, 10),
        16: (512, 4),
        32: (256, 4),
    }
)

# m -> (BLOCK_K, STAGES, FOLD) of the split-K kernel; m not in either table runs torch.matmul
_SPLITK = types.MappingProxyType(
    {
        64: (128, 3, "launch"),
        128: (64, 5, "launch"),
    }
)
_KSPLIT = 4
_WM = 4
_WN = 2

# byte offset past every buffer: a buffer access there is dropped
_OOB = 0x7FFFFFC0
_B_POL = "sc0 nt"
_CUS = 256
# workgroup ids are dealt round-robin over 1 << _XCD_BITS XCDs
_XCD_BITS = 3
_WARP = 64
_WAVES = 8
_TILE_N = 32
_VMCNT_LIMIT = 63
_LDS_LIMIT = 160 * 1024


def _c32(v):
    return arith.constant(v, type=T.i32)


def _rsrc(tensor, num_records_bytes):
    buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=num_records_bytes)
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _lds_ptr(addr_i64):
    v = fx.arith.unwrap(addr_i64)
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), v).result


def _gep(base_ptr, static_byte_offset):
    base_ptr = fx.arith.unwrap(base_ptr)
    i8 = ir.IntegerType.get_signless(8)
    return llvm.GEPOp(base_ptr.type, base_ptr, [], [int(static_byte_offset)], i8, None).result


def _dma(rsrc, lds_ptr, goff, pol):
    llvm.InlineAsmOp(
        None,
        [lds_ptr, goff, rsrc],
        f"s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen {pol} lds",
        "s,v,s",
        has_side_effects=True,
    )


def _barrier(vmcnt):
    llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier", "", has_side_effects=True)


def _lds_load(addr_i64, ty, alignment=16):
    return llvm.LoadOp(ty, _lds_ptr(addr_i64), alignment=alignment).result


def _lds_at(base, off):
    return base + fx.Int64(arith.index_cast(T.i64, fx.Index(off)))


def _mfma_stage(sb, accs, a_roff, b_roff):
    new = list(accs)
    nj = len(b_roff[0])
    for kk in range_constexpr(len(a_roff)):
        bfs = [_lds_load(_lds_at(sb, off), T.vec(8, T.bf16)) for off in b_roff[kk]]
        afs = [_lds_load(_lds_at(sb, off), T.vec(8, T.bf16)) for off in a_roff[kk]]
        rocdl.sched_barrier(0)
        for mi in range_constexpr(len(afs)):
            for j in range_constexpr(nj):
                new[mi * nj + j] = rocdl.mfma_f32_16x16x32_bf16(
                    T.vec(4, T.f32), [afs[mi], bfs[j], new[mi * nj + j], 0, 0, 0]
                )
    return new


def _schedule_stage(wait, wk_steps, m_steps, nj):
    for _ in range_constexpr(wait):
        rocdl.sched_vmem(1)
    for _ in range_constexpr(wk_steps):
        rocdl.sched_dsrd(nj + m_steps)
        rocdl.sched_mfma(m_steps * nj)
    rocdl.sched_barrier(0)


@functools.cache
def _launcher(m):
    if m <= max(_STRIP):
        return False, _build_strip(m, *_STRIP[min(b for b in _STRIP if m <= b)])
    if m in _SPLITK:
        return True, _build_splitk(m, *_SPLITK[m])
    return None


def _build_strip(m, BLOCK_K, STAGES):
    WAVES = _WAVES
    BT = WAVES * _WARP
    TILE_N = _TILE_N
    KB16 = BLOCK_K * 2 // 16  # 16-byte chunks per tile row
    ROW_BYTES = BLOCK_K * 2
    TILE_M = -(-m // 16) * 16
    NJ = TILE_N // 16
    SW = _N // _CUS
    assert SW * _CUS == _N and SW <= TILE_N
    # 16-byte chunks each operand's stage carries, in whole waves: A only up to row m
    A_CH = min(TILE_M * KB16, -(-m * KB16 // _WARP) * _WARP)
    B_CH = SW * KB16
    assert B_CH % _WARP == 0
    A_CNT = -(-A_CH // BT)
    B_CNT = -(-B_CH // BT)
    A_TAIL = (A_CH - (A_CNT - 1) * BT) // _WARP
    B_TAIL = (B_CH - (B_CNT - 1) * BT) // _WARP
    # the fewest DMAs any wave issues per stage: a wave that issues more waits stricter
    WAIT = A_CNT - (A_TAIL < WAVES) + B_CNT - (B_TAIL < WAVES)
    assert (STAGES - 2) * (A_CNT + B_CNT) < _VMCNT_LIMIT
    K_LOOPS = _K // BLOCK_K
    assert K_LOOPS * BLOCK_K == _K
    assert K_LOOPS >= STAGES
    K_SLICE = BLOCK_K // WAVES
    WK_STEPS = K_SLICE // 32
    assert WK_STEPS >= 1
    M_STEPS = TILE_M // 16
    # each stage holds exactly what its DMAs write; MFMA rows past it read the next stage's
    # bytes (or zeros past LDS) into A rows >= m and B columns >= SW, which are never stored
    A_STAGE = A_CH * 16
    assert A_STAGE >= m * ROW_BYTES
    STAGE_BYTES = A_STAGE + B_CH * 16
    C_STRIDE = TILE_N + 4
    SCR_BYTES = WAVES * TILE_M * C_STRIDE * 4
    LDS_BYTES = max(STAGES * STAGE_BYTES, SCR_BYTES)
    assert LDS_BYTES <= _LDS_LIMIT
    OUT_ELEMS = TILE_M * TILE_N
    OUT_PASSES = -(-OUT_ELEMS // BT)

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, LDS_BYTES // 2, 16]

    @flyc.kernel(known_block_size=[BT, 1, 1])
    def gemm_n6144_k6144_strip(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        lds = fx.SharedAllocator().allocate(SharedStorage)
        lds_base = fx.Int64(fx.ptrtoint(lds.buf.peek().ptr))
        tid = fx.thread_idx.x
        wid = tid // _WARP
        lane = tid % _WARP
        bid = fx.Int32(fx.block_idx.x)
        a_rsrc = _rsrc(A, m * _K * 2)
        b_rsrc = _rsrc(B, _N * _K * 2)
        c_rsrc = _rsrc(C, m * _N * 2)
        n_off = bid * SW

        warp_off = rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * (_WARP * 16)))

        wid_s = fx.Int32(rocdl.readfirstlane(T.i32, fx.arith.unwrap(wid)))
        a_goff = []
        for i in range_constexpr(A_CNT):
            g = BT * i + tid
            row = g // KB16
            ch = (g % KB16) ^ (row % KB16)
            ao = fx.Int32(row) * (_K * 2) + fx.Int32(ch) * 16
            a_goff.append(fx.arith.unwrap(ao))
        b_goff = []
        for i in range_constexpr(B_CNT):
            g = BT * i + tid
            row = fx.Int32(g // KB16)
            ch = (g % KB16) ^ (g // KB16 % KB16)
            bo = (n_off + row) * (_K * 2) + fx.Int32(ch) * 16
            b_goff.append(fx.arith.unwrap(bo))

        # staggered K start: workgroups dispatched together (one per XCD) start on the same K tile,
        # successive dispatch rounds on successive tiles, so the B stream does not camp in lockstep
        kstart = (bid >> fx.Int32(_XCD_BITS)) % fx.Int32(K_LOOPS)

        def stage_base_of(stage):
            return lds_base + fx.Int64(arith.index_cast(T.i64, fx.Index(stage) * STAGE_BYTES))

        def issue_stage(kt, stage):
            kk = kt + kstart
            kk = arith.select(kk >= fx.Int32(K_LOOPS), kk - fx.Int32(K_LOOPS), kk)
            k_bytes = fx.arith.unwrap(fx.Int32(kk) * fx.Int32(BLOCK_K * 2))
            sb = stage_base_of(stage)
            a_base = _lds_ptr(sb + fx.Int64(warp_off))
            b_base = _lds_ptr(sb + fx.Int64(A_STAGE) + fx.Int64(warp_off))
            for i in range_constexpr(A_CNT):
                p = _gep(a_base, static_byte_offset=i * BT * 16)
                if const_expr(i == A_CNT - 1 and A_TAIL < WAVES):
                    if wid_s < fx.Int32(A_TAIL):
                        _dma(a_rsrc, p, std_arith.AddIOp(a_goff[i], k_bytes).result, "sc0")
                else:
                    _dma(a_rsrc, p, std_arith.AddIOp(a_goff[i], k_bytes).result, "sc0")
            for i in range_constexpr(B_CNT):
                p = _gep(b_base, static_byte_offset=i * BT * 16)
                if const_expr(i == B_CNT - 1 and B_TAIL < WAVES):
                    if wid_s < fx.Int32(B_TAIL):
                        _dma(b_rsrc, p, std_arith.AddIOp(b_goff[i], k_bytes).result, _B_POL)
                else:
                    _dma(b_rsrc, p, std_arith.AddIOp(b_goff[i], k_bytes).result, _B_POL)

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

        vec4_f32 = T.vec(4, T.f32)

        def compute_stage(stage, accs):
            return _mfma_stage(stage_base_of(stage), accs, a_roff, b_roff)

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
            _schedule_stage(WAIT, WK_STEPS, M_STEPS, NJ)
            results = yield [k_off + fx.Int32(1), nxt] + cs_new
        cur = fx.Index(results[1])
        accs = results[2:]
        for s in range_constexpr(STAGES - 1):
            _barrier((STAGES - 2 - s) * WAIT)
            accs = compute_stage(cur, accs)
            cur = (cur + 1) % STAGES

        _barrier(0)
        for mi in range_constexpr(M_STEPS):
            for j in range_constexpr(NJ):
                val = as_ir_value(accs[mi * NJ + j])
                for i in range_constexpr(4):
                    row = mi * 16 + lk * 4 + i
                    off = ((wk * TILE_M + row) * C_STRIDE + j * 16 + lrow) * 4
                    v = llvm.ExtractElementOp(val, _c32(i)).result
                    llvm.StoreOp(v, _lds_ptr(_lds_at(lds_base, off)), alignment=4)
        _barrier(0)
        # fixed-order sum over the K waves, one bf16 element per thread and pass
        for p in range_constexpr(OUT_PASSES):
            e = tid + p * BT
            orow = e // TILE_N
            ocol = e % TILE_N
            tot = None
            for w in range_constexpr(WAVES):
                off = ((fx.Index(w * TILE_M) + fx.Index(orow)) * C_STRIDE + fx.Index(ocol)) * 4
                v = _lds_load(_lds_at(lds_base, off), T.f32, alignment=4)
                tot = v if tot is None else std_arith.AddFOp(tot, v).result
            outv = std_arith.TruncFOp(T.bf16, tot).result
            ok = (fx.Int32(orow) < fx.Int32(m)) & (fx.Int32(ocol) < fx.Int32(SW))
            if const_expr(OUT_ELEMS % BT != 0):
                ok = ok & (fx.Int32(e) < fx.Int32(OUT_ELEMS))
            c_off = arith.select(
                ok,
                fx.Int32((fx.Int32(orow) * _N + n_off + fx.Int32(ocol)) * 2),
                fx.Int32(_OOB),
            )
            rocdl_d.RawPtrBufferStoreOp(outv, c_rsrc, fx.arith.unwrap(c_off), _c32(0))

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemm_n6144_k6144_strip(A, B, C).launch(grid=(_CUS, 1, 1), block=(BT, 1, 1), stream=stream)

    return launch


def _aux(v):
    return ir.IntegerAttr.get(T.i32, v)


def _build_splitk(m, BLOCK_K, STAGES, FOLD):
    """K split in KSPLIT slices: workgroup (g, q) owns SW columns and K slice q and writes fp32 partials.
    FOLD "launch" sums the slices in a second launch."""
    WAVES = _WAVES
    WM, WN = _WM, _WN
    assert WM * WN == WAVES
    BT = WAVES * _WARP
    KSPLIT = _KSPLIT
    NG = _CUS // KSPLIT
    SW = _N // NG
    assert NG * SW == _N
    KB16 = BLOCK_K * 2 // 16
    ROW_BYTES = BLOCK_K * 2
    TILE_M = m
    assert m % (16 * WM) == 0
    WROWS = TILE_M // WM
    WCOLS = SW // WN
    assert WCOLS % 16 == 0
    M_STEPS = WROWS // 16
    NJ = WCOLS // 16
    A_CH = TILE_M * KB16
    B_CH = SW * KB16
    assert A_CH % _WARP == 0 and B_CH % _WARP == 0
    A_CNT = -(-A_CH // BT)
    B_CNT = -(-B_CH // BT)
    A_TAIL = (A_CH - (A_CNT - 1) * BT) // _WARP
    B_TAIL = (B_CH - (B_CNT - 1) * BT) // _WARP
    WAIT = A_CNT - (A_TAIL < WAVES) + B_CNT - (B_TAIL < WAVES)
    assert (STAGES - 2) * (A_CNT + B_CNT) < _VMCNT_LIMIT
    K_SPAN = _K // KSPLIT
    K_LOOPS = K_SPAN // BLOCK_K
    assert K_LOOPS * BLOCK_K == K_SPAN and K_LOOPS >= STAGES
    WK_STEPS = BLOCK_K // 32
    assert WK_STEPS >= 1 and WK_STEPS * 32 == BLOCK_K
    A_STAGE = A_CH * 16
    STAGE_BYTES = A_STAGE + B_CH * 16
    C_STRIDE = SW + 4
    SCR_BYTES = TILE_M * C_STRIDE * 4
    LDS_BYTES = max(STAGES * STAGE_BYTES, SCR_BYTES)
    assert LDS_BYTES <= _LDS_LIMIT
    V4_ROW = SW // 4
    OUT_V4 = TILE_M * V4_ROW
    OUT_PASSES = -(-OUT_V4 // BT)
    PLANE = m * _N
    F_ROWS = 16
    FBT = F_ROWS * V4_ROW
    assert m % F_ROWS == 0
    XCD_GROUPS = (1 << _XCD_BITS) // KSPLIT

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, LDS_BYTES // 2, 16]

    @flyc.kernel(known_block_size=[BT, 1, 1])
    def gemm_n6144_k6144_splitk(A: fx.Tensor, B: fx.Tensor, W: fx.Tensor, C: fx.Tensor):
        lds = fx.SharedAllocator().allocate(SharedStorage)
        lds_base = fx.Int64(fx.ptrtoint(lds.buf.peek().ptr))
        tid = fx.thread_idx.x
        wid = tid // _WARP
        lane = tid % _WARP
        bid = fx.Int32(fx.block_idx.x)
        a_rsrc = _rsrc(A, m * _K * 2)
        b_rsrc = _rsrc(B, _N * _K * 2)
        w_rsrc = _rsrc(W, KSPLIT * PLANE * 4)
        # the groups sharing a K slice are dispatched to the same XCD, a placement hint only
        xcd = bid & fx.Int32((1 << _XCD_BITS) - 1)
        q = xcd // fx.Int32(XCD_GROUPS)
        g = (bid >> fx.Int32(_XCD_BITS)) * fx.Int32(XCD_GROUPS) + xcd % fx.Int32(XCD_GROUPS)
        n_off = g * SW
        k0 = q * fx.Int32(K_SPAN * 2)

        warp_off = rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * (_WARP * 16)))
        wid_s = fx.Int32(rocdl.readfirstlane(T.i32, fx.arith.unwrap(wid)))
        a_goff = []
        for i in range_constexpr(A_CNT):
            gg = BT * i + tid
            row = gg // KB16
            ch = (gg % KB16) ^ (row % KB16)
            ao = fx.Int32(row) * (_K * 2) + fx.Int32(ch) * 16 + k0
            a_goff.append(fx.arith.unwrap(ao))
        b_goff = []
        for i in range_constexpr(B_CNT):
            gg = BT * i + tid
            row = fx.Int32(gg // KB16)
            ch = (gg % KB16) ^ (gg // KB16 % KB16)
            bo = (n_off + row) * (_K * 2) + fx.Int32(ch) * 16 + k0
            b_goff.append(fx.arith.unwrap(bo))

        kstart = (bid >> fx.Int32(_XCD_BITS)) % fx.Int32(K_LOOPS)

        def stage_base_of(stage):
            return lds_base + fx.Int64(arith.index_cast(T.i64, fx.Index(stage) * STAGE_BYTES))

        def issue_stage(kt, stage):
            kk = kt + kstart
            kk = arith.select(kk >= fx.Int32(K_LOOPS), kk - fx.Int32(K_LOOPS), kk)
            k_bytes = fx.arith.unwrap(fx.Int32(kk) * fx.Int32(BLOCK_K * 2))
            sb = stage_base_of(stage)
            a_base = _lds_ptr(sb + fx.Int64(warp_off))
            b_base = _lds_ptr(sb + fx.Int64(A_STAGE) + fx.Int64(warp_off))
            for i in range_constexpr(A_CNT):
                p = _gep(a_base, static_byte_offset=i * BT * 16)
                if const_expr(i == A_CNT - 1 and A_TAIL < WAVES):
                    if wid_s < fx.Int32(A_TAIL):
                        _dma(a_rsrc, p, std_arith.AddIOp(a_goff[i], k_bytes).result, "sc0")
                else:
                    _dma(a_rsrc, p, std_arith.AddIOp(a_goff[i], k_bytes).result, "sc0")
            for i in range_constexpr(B_CNT):
                p = _gep(b_base, static_byte_offset=i * BT * 16)
                if const_expr(i == B_CNT - 1 and B_TAIL < WAVES):
                    if wid_s < fx.Int32(B_TAIL):
                        _dma(b_rsrc, p, std_arith.AddIOp(b_goff[i], k_bytes).result, _B_POL)
                else:
                    _dma(b_rsrc, p, std_arith.AddIOp(b_goff[i], k_bytes).result, _B_POL)

        lrow = lane % 16
        lk = lane // 16
        wm = wid // WN
        wn = wid % WN
        b_roff = []
        a_roff = []
        for kk in range_constexpr(WK_STEPS):
            chunk = kk * 4 + lk
            bo = []
            for j in range_constexpr(NJ):
                r = wn * WCOLS + j * 16 + lrow
                bo.append(A_STAGE + r * ROW_BYTES + (chunk ^ (r % KB16)) * 16)
            b_roff.append(bo)
            offs = []
            for mi in range_constexpr(M_STEPS):
                r = wm * WROWS + mi * 16 + lrow
                offs.append(r * ROW_BYTES + (chunk ^ (r % KB16)) * 16)
            a_roff.append(offs)

        vec4_f32 = T.vec(4, T.f32)

        def compute_stage(stage, accs):
            return _mfma_stage(stage_base_of(stage), accs, a_roff, b_roff)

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
            _schedule_stage(WAIT, WK_STEPS, M_STEPS, NJ)
            results = yield [k_off + fx.Int32(1), nxt] + cs_new
        cur = fx.Index(results[1])
        accs = results[2:]
        for s in range_constexpr(STAGES - 1):
            _barrier((STAGES - 2 - s) * WAIT)
            accs = compute_stage(cur, accs)
            cur = (cur + 1) % STAGES

        _barrier(0)
        for mi in range_constexpr(M_STEPS):
            for j in range_constexpr(NJ):
                val = as_ir_value(accs[mi * NJ + j])
                for i in range_constexpr(4):
                    row = wm * WROWS + mi * 16 + lk * 4 + i
                    col = wn * WCOLS + j * 16 + lrow
                    off = (row * C_STRIDE + col) * 4
                    v = llvm.ExtractElementOp(val, _c32(i)).result
                    llvm.StoreOp(v, _lds_ptr(_lds_at(lds_base, off)), alignment=4)
        _barrier(0)
        for p in range_constexpr(OUT_PASSES):
            e = tid + p * BT
            orow = e // V4_ROW
            oc = (e % V4_ROW) * 4
            off = (fx.Index(orow) * C_STRIDE + fx.Index(oc)) * 4
            tot = _lds_load(_lds_at(lds_base, off), vec4_f32)
            w_off = (q * fx.Int32(PLANE) + fx.Int32(orow) * _N + n_off + fx.Int32(oc)) * 4
            if const_expr(OUT_V4 % BT != 0):
                w_off = arith.select(fx.Int32(e) < fx.Int32(OUT_V4), w_off, fx.Int32(_OOB))
            rocdl_d.RawPtrBufferStoreOp(tot, w_rsrc, fx.arith.unwrap(w_off), _c32(0), aux=_aux(0))

    @flyc.kernel(known_block_size=[FBT, 1, 1])
    def gemm_n6144_k6144_fold(W: fx.Tensor, C: fx.Tensor):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        w_rsrc = _rsrc(W, KSPLIT * PLANE * 4)
        c_rsrc = _rsrc(C, PLANE * 2)
        # workgroup -> (row block, column group g = bid % NG), so a group is folded where it was written
        g = bid % fx.Int32(NG)
        rb = bid // fx.Int32(NG)
        row = rb * fx.Int32(F_ROWS) + tid // fx.Int32(V4_ROW)
        col = g * fx.Int32(SW) + (tid % fx.Int32(V4_ROW)) * fx.Int32(4)
        e = row * fx.Int32(_N) + col
        vec4_f32 = T.vec(4, T.f32)
        vs = []
        for s in range_constexpr(KSPLIT):
            off = fx.arith.unwrap(e * fx.Int32(4) + fx.Int32(s * PLANE * 4))
            vs.append(rocdl_d.RawPtrBufferLoadOp(vec4_f32, w_rsrc, off, _c32(0)).result)
        tot = vs[0]
        for s in range_constexpr(1, KSPLIT):
            tot = std_arith.AddFOp(tot, vs[s]).result
        outv = std_arith.TruncFOp(T.vec(4, T.bf16), tot).result
        rocdl_d.RawPtrBufferStoreOp(outv, c_rsrc, fx.arith.unwrap(e * fx.Int32(2)), _c32(0))

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, stream: fx.Stream):
        gemm_n6144_k6144_splitk(A, B, W, C).launch(grid=(_CUS, 1, 1), block=(BT, 1, 1), stream=stream)
        if const_expr(FOLD == "launch"):
            gemm_n6144_k6144_fold(W, C).launch(
                grid=(NG * (m // F_ROWS), 1, 1), block=(FBT, 1, 1), stream=stream
            )

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    sel = None
    if trans_b and bias is None and a.is_contiguous() and b.is_contiguous():
        sel = _launcher(a.shape[0])
    if sel is None:
        torch.matmul(a, b.t() if trans_b else b, out=out)
        if bias is not None:
            out += bias
        return
    splitk, launch = sel
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    if splitk:
        # fp32 partials of each K slice
        ws = torch.empty(_KSPLIT * out.numel(), dtype=torch.float32, device=a.device)
        launch(a, b, out, ws, stream=stream)
    else:
        launch(a, b, out, stream=stream)


# ---- check variant: either structure at a configuration of the caller's -------------------------------------------
@functools.cache
def _variant(m, kind, cfg):
    return _build_splitk(m, *cfg) if kind == "splitk" else _build_strip(m, *cfg)


def make_run(kind, cfg):
    """kind "strip": cfg (BLOCK_K, STAGES), the one-launch strip (8 waves split K over a 32-column strip a CU);
    kind "splitk": cfg (BLOCK_K, STAGES, "launch"), K split 4 ways across workgroups, fp32 partials folded in fixed
    order by a second launch."""
    cfg = tuple(cfg)

    def run_variant(*, a, b, trans_b, bias, out_dtype, out):
        launch = _variant(a.shape[0], kind, cfg)
        stream = fx.Stream(torch.cuda.current_stream(a.device))
        if kind == "splitk":
            ws = torch.empty(_KSPLIT * out.numel(), dtype=torch.float32, device=a.device)
            launch(a, b, out, ws, stream=stream)
        else:
            launch(a, b, out, stream=stream)

    return run_variant
