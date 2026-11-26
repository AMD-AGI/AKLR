"""BF16 GEMM with FP32 accumulation for A[M, K] @ B[N, K].T: a GEMV with one output column per wave
for the smallest M, else MFMA tiles whose waves split K and fold FP32 partials in fixed order."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, vector
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

WARP = 64
# Largest MUBUF immediate offset that keeps 16 B alignment.
IMM_MAX = 4096 - 16
LDS_BYTES = 160 * 1024
# Past the end of every buffer here; its bit pattern is a float inline constant, so it needs no literal.
OOB_OFFSET = 0x40000000


@functools.lru_cache(maxsize=None)
def _build_gemv_launcher(m, n, k):
    """One output column per wave; B is read once for all M rows, one FP32 dot2 chain per row."""
    WAVES = 4
    STEP = WARP * 8

    @flyc.kernel(known_block_size=[WAVES * WARP, 1, 1])
    def gemv_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        Ab = fx.rocdl.make_buffer_tensor(A)
        Bb = fx.rocdl.make_buffer_tensor(B)
        Cb = fx.rocdl.make_buffer_tensor(C)
        ar = fx.rocdl.get_buffer_rsrc(fx.get_iter(Ab))
        br = fx.rocdl.get_buffer_rsrc(fx.get_iter(Bb))
        cr = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))
        zero = arith.constant(0, type=T.i32)
        tid = fx.thread_idx.x
        lane = tid % WARP
        col = fx.block_idx.x * WAVES + tid // WARP

        def load(rsrc, elem):
            return rocdl.raw_ptr_buffer_load(
                T.vec(4, T.i32), as_ir_value(rsrc), as_ir_value(fx.Int32(elem * 2)), zero
            )

        def bf16_pair(v, q):
            word = vector.extract(as_ir_value(v), static_position=[q], dynamic_position=[])
            return llvm.BitcastOp(T.vec(2, T.bf16), word).result

        aa = [[] for _ in range_constexpr(m)]
        bb = []
        for it in range_constexpr(k // STEP):
            for r in range_constexpr(m):
                aa[r].append(load(ar, r * k + lane * 8 + it * STEP))
            bb.append(load(br, col * k + lane * 8 + it * STEP))
        acc = [arith.constant(0.0, type=T.f32) for _ in range_constexpr(m)]
        for it in range_constexpr(k // STEP):
            for q in range_constexpr(4):
                bv = bf16_pair(bb[it], q)
                for r in range_constexpr(m):
                    av = bf16_pair(aa[r][it], q)
                    acc[r] = rocdl.fdot2_f32_bf16(T.f32, av, bv, as_ir_value(acc[r]), clamp=False).result
        for shift in range_constexpr(WARP.bit_length() - 1):
            for r in range_constexpr(m):
                other = rocdl.ds_bpermute(
                    T.i32,
                    as_ir_value(fx.Int32((lane ^ (1 << shift)) * 4)),
                    llvm.BitcastOp(T.i32, as_ir_value(acc[r])).result,
                )
                acc[r] = arith.addf(as_ir_value(acc[r]), llvm.BitcastOp(T.f32, as_ir_value(other)).result)
        if lane == 0:
            for r in range_constexpr(m):
                out = arith.trunc_f(T.bf16, as_ir_value(acc[r]))
                rocdl.raw_ptr_buffer_store(
                    out, as_ir_value(cr), as_ir_value(fx.Int32((r * n + col) * 2)), zero
                )

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemv_kernel(A, B, C).launch(grid=(n // WAVES, 1, 1), block=(WAVES * WARP, 1, 1), stream=stream)

    return launch


def _gep(base_ptr, byte_offset=None, static_byte_offset=0):
    base_ptr = as_ir_value(base_ptr)
    if byte_offset is None:
        dyn, const = [], [int(static_byte_offset)]
    else:
        off = as_ir_value(byte_offset)
        if isinstance(off.type, ir.IndexType):
            off = std_arith.IndexCastOp(T.i64, off).result
        if static_byte_offset != 0:
            c = std_arith.ConstantOp(off.type, ir.IntegerAttr.get(off.type, int(static_byte_offset))).result
            off = std_arith.AddIOp(off, c).result
        dyn, const = [off], [-(2**31)]
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, const, T.i8, None).result


@functools.cache
def _build_skw(m, n, k, W, TN, R, TM=16, TME=None, ROT=0, PAD=None):
    """W waves split K over one TM x TN output tile; each wave DMAs its K lines of B and A into an
    R-slot XOR-swizzled LDS ring. B is the MFMA A operand. Reads past the tile return zero."""
    THREADS = WARP * W
    LINE = 64
    DMA_BYTES = WARP * 16
    FRAG_BYTES = 16 * LINE * 2
    A_BYTES = TM * LINE * 2
    FR = TM // 16
    # TME = 8: an M-block takes 8 rows of A; MFMA columns 8-15 repeat them and are not stored.
    if TME is None:
        TME = TM
    assert TME == TM or (TME == 8 and TM == 16)
    assert TN in (4, 8, 16) and k % (W * LINE) == 0 and n % TN == 0
    NB = n // TN
    MT = (m + TME - 1) // TME
    KW = k // W
    J = KW // LINE
    EDGE = m % TM != 0
    DA = TM // 8
    if TME == 8:
        DA_EFF = 1
    elif EDGE:
        DA_EFF = min(DA, (m + 7) // 8)
    else:
        DA_EFF = DA
    DB = max(1, TN // 8)
    DL = DA_EFF + DB
    LB = A_BYTES + DB * DMA_BYTES
    WAVE_BYTES = R * LB
    assert FR * WARP * 16 <= WAVE_BYTES
    assert W * WAVE_BYTES <= LDS_BYTES
    assert DL * (R - 1) <= 63 and R <= J
    GRID = MT * NB
    # PAD (check variant): ("tail", p) launches p empty workgroups after the GRID real ones; ("row", XR, XP) lays the
    # real workgroups out in rows of XR with XP empty ones after each row (as a 2D grid padded in x). Empty ones
    # end at once (s_endpgm before any load).
    if PAD is None:
        LGRID = GRID
    elif PAD[0] == "tail":
        LGRID = GRID + PAD[1]
    else:
        XR, XP = PAD[1], PAD[2]
        assert GRID % XR == 0
        LGRID = GRID // XR * (XR + XP)

    @fx.struct
    class SkwStorage:
        ops: fx.Array[fx.BFloat16, W * WAVE_BYTES // 2, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def skw_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        Ab = fx.rocdl.make_buffer_tensor(
            fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((m, k), (k, 1)))),
            num_records_bytes=m * k * 2,
        )
        Cb = fx.rocdl.make_buffer_tensor(
            fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((m, n), (n, 1)))),
            num_records_bytes=m * n * 2,
        )
        Bb = fx.rocdl.make_buffer_tensor(
            fx.Tensor(fx.make_view(fx.get_iter(B), fx.make_layout((n, k), (k, 1)))),
            num_records_bytes=n * k * 2,
        )
        a_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Ab))
        b_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Bb))
        c_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))

        lds = fx.SharedAllocator().allocate(SkwStorage)
        lds_base = fx.to_llvm_ptr(lds.ops.peek().ptr)

        tid = fx.thread_idx.x
        wid = tid // WARP
        lane = tid % WARP
        if const_expr(PAD is None):
            pid = fx.block_idx.x
        elif const_expr(PAD[0] == "tail"):
            pid = fx.block_idx.x
            if pid >= GRID:
                llvm.InlineAsmOp(None, [], "s_endpgm", "", has_side_effects=True)
        else:
            raw = fx.block_idx.x
            xx = raw % (XR + XP)
            if xx >= XR:
                llvm.InlineAsmOp(None, [], "s_endpgm", "", has_side_effects=True)
            pid = (raw // (XR + XP)) * XR + xx
        if const_expr(MT == 1):
            n_tile = pid
            m0 = 0
        else:
            n_tile = pid % NB
            m0 = (pid // NB) * TME
        n0 = n_tile * TN

        wave_off = rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * WAVE_BYTES))
        wave_ptr = _gep(lds_base, wave_off)

        drow = lane // 8
        dchunk = (lane % 8) ^ drow
        k_lane = fx.Index(wid * KW + dchunk * 8)
        a_goff = [fx.Int32((fx.Index(m0 + d * 8 + drow) * k + k_lane) * 2) for d in range_constexpr(DA_EFF)]
        if const_expr(TN == 4):
            b_in = fx.Int32((fx.Index(n0 + drow) * k + k_lane) * 2)
            b_goff = [(fx.Index(drow) < TN).select(b_in, fx.Int32(OOB_OFFSET))]
        else:
            b_goff = [fx.Int32((fx.Index(n0 + d * 8 + drow) * k + k_lane) * 2) for d in range_constexpr(DB)]

        def dma(rsrc, lds_ptr, goff, pre, imm=0, soff=None):
            operands = [lds_ptr, as_ir_value(goff), as_ir_value(rsrc)]
            if soff is not None:
                operands.append(as_ir_value(soff))
            llvm.InlineAsmOp(
                None,
                operands,
                f"{pre}s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, {'0' if soff is None else '$3'} "
                f"offen offset:{imm} sc0 lds",
                "s,v,s" if soff is None else "s,v,s,s",
                has_side_effects=True,
            )

        if const_expr(ROT != 0):
            # Start each workgroup's K walk at line pid * ROT (mod J) so neighbours read different lines.
            rot = fx.Int32((fx.Index(pid) * ROT) % J)

        def issue_line(jj, pre=""):
            sl = jj % R
            if const_expr(ROT != 0):
                line = rot + jj
                soff = (line >= J).select(line - J, line) * (LINE * 2)
            for d in range_constexpr(DL):
                is_a = d < DA_EFF
                dd = d if is_a else d - DA_EFF
                lds_off = sl * LB + (0 if is_a else A_BYTES) + dd * DMA_BYTES
                goff = (a_goff if is_a else b_goff)[dd]
                rsrc = a_rsrc if is_a else b_rsrc
                d_pre = pre if d == 0 else ""
                if const_expr(ROT != 0):
                    dma(rsrc, _gep(wave_ptr, static_byte_offset=lds_off), goff, d_pre, soff=soff)
                else:
                    imm = min(jj * LINE * 2, lds_off, IMM_MAX)
                    rest = jj * LINE * 2 - imm
                    if const_expr(rest != 0):
                        goff = goff + rest
                    dma(rsrc, _gep(wave_ptr, static_byte_offset=lds_off - imm), goff, d_pre, imm=imm)

        for jj in range_constexpr(R):
            issue_line(jj)

        lr = lane % 16
        g = lane // 16
        rr = lr % 8
        sw = [(rr * 8 + ((g + 4 * h) ^ rr)) * 16 for h in range(2)]
        a_hi = 0 if TME == 8 else (lr // 8) * DMA_BYTES
        a_ptr = [_gep(wave_ptr, arith.index_cast(T.i64, fx.Index(a_hi + sw[h]))) for h in range_constexpr(2)]
        b_hi = (lr // 8) * DMA_BYTES if TN == 16 else 0
        b_ptr = [
            _gep(wave_ptr, arith.index_cast(T.i64, fx.Index(b_hi + sw[h] + A_BYTES)))
            for h in range_constexpr(2)
        ]
        frag_t = T.vec(8, T.bf16)
        acc = [arith.constant_vector(0.0, T.vec(4, T.f32)) for _ in range_constexpr(FR)]
        for jj in range_constexpr(J):
            issued = min(J, jj + R)
            fx.rocdl.s_waitcnt(vmcnt=DL * (issued - jj - 1))
            rocdl.sched_barrier(0)
            sl_off = (jj % R) * LB
            bfs = []
            afs = []
            for h in range_constexpr(2):
                bfs.append(
                    llvm.LoadOp(frag_t, _gep(b_ptr[h], static_byte_offset=sl_off), alignment=16).result
                )
                afs.append(
                    [
                        llvm.LoadOp(
                            frag_t, _gep(a_ptr[h], static_byte_offset=sl_off + fr * FRAG_BYTES), alignment=16
                        ).result
                        for fr in range_constexpr(FR)
                    ]
                )
            if const_expr(jj + R < J):
                issue_line(jj + R, pre="s_waitcnt lgkmcnt(0)\n\t")
            for h in range_constexpr(2):
                for fr in range_constexpr(FR):
                    acc[fr] = rocdl.mfma_f32_16x16x32_bf16(
                        T.vec(4, T.f32), [bfs[h], afs[h][fr], as_ir_value(acc[fr]), 0, 0, 0]
                    )

        def red_ptr(w, fr):
            return _gep(lds_base, fx.Index(w) * WAVE_BYTES + fr * WARP * 16 + fx.Index(lane) * 16)

        for fr in range_constexpr(FR):
            llvm.StoreOp(as_ir_value(acc[fr]), red_ptr(wid, fr), alignment=16)
        gpu.barrier()
        for fr in range_constexpr(FR):
            a_row = fx.Index(m0 + fr * 16 + lr)
            ok = fx.Index(wid) == fr % W
            if const_expr(TN < 16):
                ok = ok & (fx.Index(g) < TN // 4)
            ok = ok & (a_row < m)
            if const_expr(TME == 8):
                ok = ok & (fx.Index(lr) < 8)
            if ok:
                s_ = llvm.LoadOp(T.vec(4, T.f32), red_ptr(0, fr), alignment=16).result
                for w in range_constexpr(1, W):
                    part = llvm.LoadOp(T.vec(4, T.f32), red_ptr(w, fr), alignment=16).result
                    s_ = arith.addf(s_, part)
                outv = arith.trunc_f(T.vec(4, T.bf16), s_)
                outi = vector.bitcast(T.vec(2, T.i32), outv)
                off = arith.index_cast(T.i32, (a_row * n + fx.Index(n0 + g * 4)) * 2)
                rocdl.raw_ptr_buffer_store(
                    as_ir_value(outi), as_ir_value(c_rsrc), as_ir_value(off), arith.constant(0, type=T.i32)
                )

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        skw_kernel(A, B, C).launch(grid=(LGRID, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


_GEMV_M = (1, 2)

# (W, TN, R, TM, TME, ROT) per M: each M gets one workgroup per CU, so every CU streams B.
_SKW_CONFIG = {
    4: (4, 4, 8),
    8: (4, 4, 6),
    16: (4, 8, 6, 16, 8, 1),
    32: (4, 8, 6, 16, None, 1),
    64: (4, 16, 6, 16, None, 1),
    128: (4, 16, 4, 32, None, 27),
}

# Preload kernel arguments into user SGPRs; preloading stops at the first aggregate
# argument, so only A's pointer lands in SGPRs.
_COMPILE_HINTS = {"llvm_options": {"amdgpu-kernarg-preload-count": 16}}


@functools.cache
def _launcher(m, n, k):
    if m in _GEMV_M:
        launch = _build_gemv_launcher(m, n, k)
    else:
        launch = _build_skw(m, n, k, *_SKW_CONFIG[m])
    return flyc.compile[_COMPILE_HINTS](launch)


def run(*, a, b, trans_b, bias, out_dtype, out):
    m, k = a.shape
    n = b.shape[0]
    if (
        trans_b
        and bias is None
        and (m in _GEMV_M or m in _SKW_CONFIG)
        and n == 1024
        and k == 7168
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and a.is_contiguous()
        and b.is_contiguous()
        and out.is_contiguous()
    ):
        _launcher(m, n, k)(a, b, out, stream=fx.Stream(torch.cuda.current_stream(a.device)))
        return
    torch.matmul(a, b.t() if trans_b else b, out=out)


@functools.cache
def _variant(m, n, k, cfg, pad):
    return flyc.compile[_COMPILE_HINTS](_build_skw(m, n, k, *cfg, PAD=pad))


def make_run(cfg, pad=None):
    """A run() at the given (W, TN, R, TM, TME, ROT) for any M, N, K the builder takes, optionally padded."""
    cfg = tuple(cfg)

    def run_variant(*, a, b, trans_b, bias, out_dtype, out):
        m, k = a.shape
        n = b.shape[0]
        _variant(m, n, k, cfg, pad)(a, b, out, stream=fx.Stream(torch.cuda.current_stream(a.device)))

    return run_variant


@functools.cache
def _gemv_variant(m, n, k):
    return flyc.compile[_COMPILE_HINTS](_build_gemv_launcher(m, n, k))


def make_gemv_run():
    """A run() of the delivered GEMV (A and B buffer-loaded to VGPRs over the whole K, one output column per wave)
    for any M, N, K the builder takes (K a multiple of 512)."""

    def run_variant(*, a, b, trans_b, bias, out_dtype, out):
        m, k = a.shape
        n = b.shape[0]
        _gemv_variant(m, n, k)(a, b, out, stream=fx.Stream(torch.cuda.current_stream(a.device)))

    return run_variant
