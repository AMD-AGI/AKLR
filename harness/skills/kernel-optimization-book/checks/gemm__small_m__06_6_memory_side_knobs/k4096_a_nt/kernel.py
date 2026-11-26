"""FlyDSL bf16 GEMM out[m, _N] = a[m, _K] @ b[_N, _K]^T: each CU streams a strip of B, splitting K
over its waves; with a row split, the two row halves of a strip share one XCD's L2.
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
from flydsl.compiler import from_c_void_p
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

_N = 6144
_K = 4096
_NT = "sc0 nt"  # B is read once: stream it past the caches

# m upper bound -> (BLOCK_K, STAGES, TILE_N, group, rotate, row split) of _build_skinny. Strip t
# starts its K walk at block ((t // group) * rotate) mod the loop count; a row split of 2 halves
# the A rows each CU fetches for twice the B columns.
_SKINNY = types.MappingProxyType(
    {
        4: (128, 12, 32, 32, 4, 1),
        8: (128, 12, 32, 64, 7, 1),
        16: (128, 12, 32, 32, 6, 1),
        32: (128, 10, 32, 32, 6, 1),
        64: (256, 4, 48, 8, 1, 2),
        128: (128, 5, 48, 32, 3, 2),
    }
)

_XCDS = 8
_CUS = 256
_WARP = 64
_WAVES = 4  # K slices per strip, one per wave
_OOB = 0x7FFFFFF0  # buffer offset past every descriptor: the access is dropped
# vmcnt counts at most this many outstanding loads, so a stage's DMAs must fit under it
_VMCNT_LIMIT = 63
_LDS_LIMIT = 160 * 1024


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


def _ptr(tensor, dtype):
    return from_c_void_p(dtype, tensor.data_ptr(), assumed_align=16)


def _bstore(data, rsrc, byte_off):
    rocdl_d.RawPtrBufferStoreOp(
        fx.arith.unwrap(data),
        rsrc,
        _as_i32(byte_off),
        fx.arith.constant(0),
        aux=ir.IntegerAttr.get(T.i32, 0),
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
    llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier", "", has_side_effects=True)


def _lds_ptr(addr_i64):
    v = fx.arith.unwrap(addr_i64)
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), v).result


def _gep(base_ptr, byte_offset):
    i8 = ir.IntegerType.get_signless(8)
    return llvm.GEPOp(base_ptr.type, base_ptr, [], [byte_offset], i8, None).result


def _build_skinny(m, BLOCK_K, STAGES, TILE_N, GROUP, ROT, MSPLIT):
    assert GROUP & (GROUP - 1) == 0
    G_SHIFT = GROUP.bit_length() - 1
    BT = _WAVES * _WARP
    KB16 = BLOCK_K * 2 // 16  # 16-byte chunks per tile row
    ROW_BYTES = BLOCK_K * 2
    assert MSPLIT in (1, 2) and m % MSPLIT == 0
    M_PART = m // MSPLIT
    TILE_M = -(-M_PART // 16) * 16
    assert (TILE_M * KB16) % BT == 0
    NJ = TILE_N // 16
    SW = _N * MSPLIT // _CUS  # columns of B per strip
    assert SW * _CUS == _N * MSPLIT and SW <= TILE_N
    assert MSPLIT == 1 or (GROUP >= 2 and TILE_N == SW)
    A_CNT = min(TILE_M * KB16 // BT, -(-M_PART * KB16 // BT))
    # B rows past the strip width feed only output columns the store drops: skip the DMAs that
    # cover nothing but such rows
    B_LIVE = -(-SW * KB16 // BT)
    WAIT = A_CNT + B_LIVE
    assert (STAGES - 2) * WAIT < _VMCNT_LIMIT
    K_LOOPS = _K // BLOCK_K
    assert K_LOOPS * BLOCK_K == _K
    assert K_LOOPS >= STAGES and K_LOOPS & (K_LOOPS - 1) == 0
    K_SLICE = BLOCK_K // _WAVES
    WK_STEPS = K_SLICE // 32
    assert WK_STEPS >= 1
    M_STEPS = TILE_M // 16
    A_STAGE = TILE_M * ROW_BYTES
    # a DMA past the strip still writes its (zero) chunk: size B's region to every issued chunk
    STAGE_BYTES = A_STAGE + max(TILE_N * ROW_BYTES, B_LIVE * BT * 16)
    C_STRIDE = TILE_N + 4
    SCR_BYTES = _WAVES * TILE_M * C_STRIDE * 4
    LDS_BYTES = max(STAGES * STAGE_BYTES, SCR_BYTES)
    assert LDS_BYTES <= _LDS_LIMIT
    OUT_ELEMS = TILE_M * TILE_N
    assert SW % 2 == 0
    PAIR_PASSES = -(-OUT_ELEMS // (2 * BT))

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, LDS_BYTES // 2, 16]

    @flyc.kernel(known_block_size=[BT, 1, 1])
    def gemm_n6144_k4096_skinny(A: fx.Pointer, B: fx.Pointer, C: fx.Pointer):
        lds = fx.SharedAllocator().allocate(SharedStorage)
        lds_base = fx.Int64(fx.ptrtoint(lds.buf.peek().ptr))
        tid = fx.thread_idx.x
        wid = tid // _WARP
        lane = tid % _WARP
        t = fx.Int32(fx.block_idx.x)
        a_rsrc = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(A, m * _K * 2))
        b_rsrc = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(B, _N * _K * 2))
        c_rsrc = rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(C, m * _N * 2))
        # workgroup t runs on XCD t mod 8: number strips XCD-major so each XCD streams one slab of
        # B (both row halves of a strip on one XCD) and its K-start groups walk K in step
        kid = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(t % _XCDS * (_CUS // _XCDS) + t // _XCDS)))
        if const_expr(MSPLIT == 1):
            n_off = kid * SW
            m_row = 0
        else:
            m_row = kid % MSPLIT * TILE_M
            n_off = kid // MSPLIT * SW
            a_row_bytes = m_row * (_K * 2)

        warp_off = rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * (_WARP * 16)))

        a_goff = []
        for i in range_constexpr(A_CNT):
            g = BT * i + tid
            row = g // KB16
            ch = (g % KB16) ^ (row % KB16)
            if const_expr(MSPLIT == 1):
                a_goff.append(_as_i32(fx.Int32(row) * (_K * 2) + fx.Int32(ch) * 16))
            else:
                a_goff.append(_as_i32(fx.Int32(row) * (_K * 2) + fx.Int32(ch) * 16 + a_row_bytes))
        b_goff = []
        for i in range_constexpr(B_LIVE):
            g = BT * i + tid
            row = fx.Int32(g // KB16)
            ch = (g % KB16) ^ (g // KB16 % KB16)
            bo = (n_off + row) * (_K * 2) + fx.Int32(ch) * 16
            bo = arith.select(row < fx.Int32(SW), fx.Int32(bo), fx.Int32(_OOB - _K * 2))
            b_goff.append(_as_i32(bo))

        def stage_base_of(stage):
            return lds_base + fx.Int64(arith.index_cast(T.i64, fx.Index(stage) * STAGE_BYTES))

        # strip t starts its K walk at block ((t // group) * rotate) mod the loop count
        k0 = rocdl.readfirstlane(T.i32, _as_i32(((kid >> G_SHIFT) * fx.Int32(ROT)) & fx.Int32(K_LOOPS - 1)))

        def issue_stage(kt, stage):
            kt = (fx.Int32(kt) + fx.Int32(k0)) & fx.Int32(K_LOOPS - 1)
            k_bytes = _as_i32(kt * fx.Int32(BLOCK_K * 2))
            sb = stage_base_of(stage)
            a_base = _lds_ptr(sb + fx.Int64(warp_off))
            b_base = _lds_ptr(sb + fx.Int64(A_STAGE) + fx.Int64(warp_off))
            for i in range_constexpr(A_CNT):
                p = _gep(a_base, i * BT * 16)
                _dma(a_rsrc, p, std_arith.AddIOp(a_goff[i], k_bytes).result, "sc0 nt")
            for i in range_constexpr(B_LIVE):
                p = _gep(b_base, i * BT * 16)
                _dma(b_rsrc, p, std_arith.AddIOp(b_goff[i], k_bytes).result, _NT)

        lrow = lane % 16
        lk = lane // 16
        b_roff = []
        a_roff = []
        for kk in range_constexpr(WK_STEPS):
            chunk = wid * (K_SLICE // 8) + kk * 4 + lk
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
                bfs = [lds_load(lds_at(sb, b_roff[kk][j]), vec8_bf16) for j in range_constexpr(NJ)]
                afs = [lds_load(lds_at(sb, a_roff[kk][mi]), vec8_bf16) for mi in range_constexpr(M_STEPS)]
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

        # per-wave fp32 partials -> LDS scratch [wave][row][C_STRIDE], then a fixed-order sum over
        # the K waves, two adjacent columns per thread and pass packed into one dword store
        _barrier(0)
        for mi in range_constexpr(M_STEPS):
            for j in range_constexpr(NJ):
                val = as_ir_value(accs[mi * NJ + j])
                for i in range_constexpr(4):
                    if const_expr(mi * 16 + i >= M_PART):
                        continue  # a row past m in every lane: never read
                    row = mi * 16 + lk * 4 + i
                    off = ((wid * TILE_M + row) * C_STRIDE + j * 16 + lrow) * 4
                    v = llvm.ExtractElementOp(val, fx.arith.constant(i)).result
                    llvm.StoreOp(v, _lds_ptr(lds_at(lds_base, off)), alignment=4)
        _barrier(0)
        for p in range_constexpr(PAIR_PASSES):
            if const_expr(2 * p * BT // TILE_N >= M_PART):
                continue  # every row of the pass is past m
            e = (tid + p * BT) * 2
            orow = e // TILE_N
            ocol = e % TILE_N
            tot = None
            for w in range_constexpr(_WAVES):
                off = ((fx.Index(w * TILE_M) + fx.Index(orow)) * C_STRIDE + fx.Index(ocol)) * 4
                v = lds_load(lds_at(lds_base, off), T.vec(2, T.f32), alignment=8)
                tot = v if tot is None else std_arith.AddFOp(tot, v).result
            outv = std_arith.TruncFOp(T.vec(2, T.bf16), tot).result
            outv = llvm.BitcastOp(T.i32, outv).result
            grow = m_row + fx.Int32(orow)
            ok = grow < fx.Int32(m)
            if const_expr(PAIR_PASSES * 2 * BT > OUT_ELEMS):
                ok = ok & (fx.Int32(orow) < fx.Int32(TILE_M))
            if const_expr(TILE_N > SW):
                ok = ok & (fx.Int32(ocol) < fx.Int32(SW))
            c_off = arith.select(
                ok,
                fx.Int32((grow * _N + n_off + fx.Int32(ocol)) * 2),
                fx.Int32(_OOB),
            )
            _bstore(outv, c_rsrc, c_off)

    @flyc.jit
    def launch(A: fx.Pointer, B: fx.Pointer, C: fx.Pointer, stream: fx.Stream):
        gemm_n6144_k4096_skinny(A, B, C).launch(grid=(_CUS, 1, 1), block=(BT, 1, 1), stream=stream)

    return launch


@functools.cache
def _compiled(m, device):
    """Compile the kernel for this m once, with its three pointer arguments preloaded into user
    SGPRs so the first DMA need not wait on kernarg loads."""
    opts = {"amdgpu-kernarg-preload-count": 3}
    launch = _build_skinny(m, *_SKINNY[min(bound for bound in _SKINNY if m <= bound)])
    a_ex = torch.empty((m, _K), device=device, dtype=torch.bfloat16)
    b_ex = torch.empty((_N, _K), device=device, dtype=torch.bfloat16)
    c_ex = torch.empty((m, _N), device=device, dtype=torch.bfloat16)
    return flyc.compile[{"llvm_options": opts}](
        launch,
        _ptr(a_ex, fx.BFloat16),
        _ptr(b_ex, fx.BFloat16),
        _ptr(c_ex, fx.BFloat16),
        fx.Stream(torch.cuda.current_stream(device)),
    )


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None or a.shape[0] > max(_SKINNY):
        torch.matmul(a, b.t() if trans_b else b, out=out)
        if bias is not None:
            out.add_(bias)
        return
    _compiled(a.shape[0], a.device)(
        _ptr(a, fx.BFloat16),
        _ptr(b, fx.BFloat16),
        _ptr(out, fx.BFloat16),
        fx.Stream(torch.cuda.current_stream(a.device)),
    )
