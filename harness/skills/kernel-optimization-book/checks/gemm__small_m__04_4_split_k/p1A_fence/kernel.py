# Copy of p1A/kernel.py (the A/B lane p1A's kernel) with two optional fences on the FOLD 2 hand-off, for check_7:
# FENCE_REL puts an agent-scope release fence between the plane stores' s_waitcnt vmcnt(0) and the arrival
# counter's atomic add; FENCE_ACQ an agent-scope acquire fence after the add, before the folder reads the planes.
# Both off, the kernel is p1A's. Both are read while the builder traces.
"""BF16 GEMM out[M, 896] = A[M, 7168] times B[896, 7168] transposed, FP32 accumulation, one FlyDSL launch per
call: GEMVs with K split across the waves of a workgroup at M = 1 and 2, and from M = 4 a split-K shared-ring
kernel whose BF16-rounded partials are folded in split order, by the wave that sees every partner's launch tag in
its XCD's L2 (M = 4 to 64: every split of a tile on one XCD, the grid padded with idle tiles to a multiple of the
XCD count where needed) or that arrives last on a launch-tagged counter (M = 128, 256)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, vector
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl._mlir.dialects import scf as scf_d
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


@functools.lru_cache(maxsize=None)
def _build_gemv_ks_launcher(m, n, k, W, C):
    """C output columns per workgroup, K split across W waves: each wave reads its K slice of A once for all
    C columns. Wave partials are reduced across lanes, then across waves through LDS in wave order."""
    STEP = WARP * 8
    assert k % (W * STEP) == 0 and n % C == 0
    NS = k // (W * STEP)
    KW = k // W
    NV = C * m
    LV = NV.bit_length() - 1
    assert NV == 1 << LV and NV <= WARP

    @fx.struct
    class GkStorage:
        red: fx.Array[fx.Float32, W * NV, 16]

    @flyc.kernel(known_block_size=[W * WARP, 1, 1])
    def gemv_ks_kernel(A: fx.Tensor, B: fx.Tensor, C_: fx.Tensor):
        Ab = fx.rocdl.make_buffer_tensor(A)
        Bb = fx.rocdl.make_buffer_tensor(B)
        Cb = fx.rocdl.make_buffer_tensor(C_)
        ar = fx.rocdl.get_buffer_rsrc(fx.get_iter(Ab))
        br = fx.rocdl.get_buffer_rsrc(fx.get_iter(Bb))
        cr = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))
        lds = fx.SharedAllocator().allocate(GkStorage)
        lds_base = fx.to_llvm_ptr(lds.red.peek().ptr)
        zero = arith.constant(0, type=T.i32)
        tid = fx.thread_idx.x
        lane = tid % WARP
        wid = tid // WARP
        col0 = fx.block_idx.x * C
        kb = wid * KW + lane * 8

        def load(rsrc, elem):
            return rocdl.raw_ptr_buffer_load(
                T.vec(4, T.i32), as_ir_value(rsrc), as_ir_value(fx.Int32(elem * 2)), zero
            )

        def bf16_pair(v, q):
            word = vector.extract(as_ir_value(v), static_position=[q], dynamic_position=[])
            return llvm.BitcastOp(T.vec(2, T.bf16), word).result

        bb = [[] for _ in range_constexpr(C)]
        aa = [[] for _ in range_constexpr(m)]
        for it in range_constexpr(NS):
            for c in range_constexpr(C):
                bb[c].append(load(br, (col0 + c) * k + kb + it * STEP))
            for r in range_constexpr(m):
                aa[r].append(load(ar, r * k + kb + it * STEP))
        acc = [arith.constant(0.0, type=T.f32) for _ in range_constexpr(NV)]
        for it in range_constexpr(NS):
            for q in range_constexpr(4):
                for c in range_constexpr(C):
                    bv = bf16_pair(bb[c][it], q)
                    for r in range_constexpr(m):
                        av = bf16_pair(aa[r][it], q)
                        acc[c * m + r] = rocdl.fdot2_f32_bf16(
                            T.f32, av, bv, as_ir_value(acc[c * m + r]), clamp=False
                        ).result
        def xchg(val, shift):
            other = rocdl.ds_bpermute(
                T.i32,
                as_ir_value(fx.Int32((lane ^ (1 << shift)) * 4)),
                llvm.BitcastOp(T.i32, as_ir_value(val)).result,
            )
            return llvm.BitcastOp(T.f32, as_ir_value(other)).result

        # Reduce-scatter across lane bits 0..LV-1 (each step halves the values a lane holds), then a plain
        # butterfly on the one value left. Lane l < NV ends with value index v(l): lane bit s is v's bit LV-1-s.
        vals = acc
        for shift in range_constexpr(LV):
            half = len(vals) // 2
            hi = as_ir_value((fx.Index(lane) // (1 << shift)) % 2 == 1)
            nv = []
            for i in range_constexpr(half):
                lo_v, hi_v = as_ir_value(vals[i]), as_ir_value(vals[i + half])
                send = std_arith.SelectOp(hi, lo_v, hi_v).result
                keep = std_arith.SelectOp(hi, hi_v, lo_v).result
                nv.append(arith.addf(keep, xchg(send, shift)))
            vals = nv
        red = vals[0]
        for shift in range_constexpr(LV, WARP.bit_length() - 1):
            red = arith.addf(as_ir_value(red), xchg(red, shift))
        vidx = fx.Index(0)
        for b in range_constexpr(LV):
            vidx = vidx + ((fx.Index(lane) // (1 << b)) % 2) * (NV >> (b + 1))
        if lane < NV:
            llvm.StoreOp(as_ir_value(red), _gep(lds_base, (vidx * W + wid) * 4), alignment=4)
        gpu.barrier()
        if tid < NV:
            s_ = llvm.LoadOp(T.f32, _gep(lds_base, fx.Index(tid * W * 4)), alignment=4).result
            for w in range_constexpr(1, W):
                part = llvm.LoadOp(T.f32, _gep(lds_base, fx.Index((tid * W + w) * 4)), alignment=4).result
                s_ = arith.addf(s_, part)
            out = arith.trunc_f(T.bf16, as_ir_value(s_))
            c = tid // m
            r = tid % m
            rocdl.raw_ptr_buffer_store(out, as_ir_value(cr), as_ir_value(fx.Int32((r * n + col0 + c) * 2)), zero)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C_: fx.Tensor, stream: fx.Stream):
        gemv_ks_kernel(A, B, C_).launch(grid=(n // C, 1, 1), block=(W * WARP, 1, 1), stream=stream)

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
def _build_skw(m, n, k, W, TN, R, TM=16, TME=None, ROT=0):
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
        pid = fx.block_idx.x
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
        skw_kernel(A, B, C).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


# Split-K shared-ring kernel (M >= 8).
WARP = 64
NUM_XCD = 8
LDS_BYTES = 160 * 1024
VMCNT_MAX = 63
BF16_BYTES = 2
LINE_K = 64
LINE_BYTES = LINE_K * BF16_BYTES
DMA_BYTES = WARP * 16
TAG_ELEMS_PER_UNIT = LINE_BYTES // 4
# SC0 | SC1, system coherent: the folding wave sees every split's partials.
CPOL_SYS = 1 | 16
# Element offset past every buffer here, small enough that its byte offset fits in 32 bits.
OOB_ELEM = 0x10000000
# Odd multipliers of the launch tag (signed i64).
TAG_H1 = 0x9E3779B97F4A7C15 - (1 << 64)
TAG_H2 = 0x632BE59BD9B4E019
# i32 elements between two arrival counters (one 128 B line each).
CNT_STRIDE = 32
FENCE_REL = False
FENCE_ACQ = False
# SC1: system scope, for the atomics (SC0, return the old value, is set by the backend when it is used).
CPOL_SC1 = 16
# Bound on the folder's re-reads of a partner slot whose publish is still in flight.
POLL_MAX = 1 << 20
# FOLD 1 slots under MAP 0, where every split of a tile runs on one XCD: published to that XCD's L2 (no SC bits,
# no write-through to memory) and read back at agent scope, which misses the CU's L1.
SLOT_ST_CPOL = 0
SLOT_LD_CPOL = CPOL_SC1


def _sr_gep(base_ptr, byte_offset):
    base_ptr = as_ir_value(base_ptr)
    if isinstance(byte_offset, int):
        dyn, const = [], [byte_offset]
    else:
        dyn, const = [as_ir_value(byte_offset)], [-(2**31)]  # GEP's marker for a dynamic index
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, const, T.i8, None).result


def _i32c(value):
    return std_arith.ConstantOp(T.i32, ir.IntegerAttr.get(T.i32, value)).result


def _i64c(value):
    return std_arith.ConstantOp(T.i64, ir.IntegerAttr.get(T.i64, value)).result


def _to_i32(value):
    value = as_ir_value(value)
    return value if value.type == T.i32 else std_arith.IndexCastOp(T.i32, value).result


def _make_rsrc(ptr, num_records):
    return fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(ptr, num_records_bytes=num_records))


def _bload(rsrc, offset, vec_width, dtype, cpol=CPOL_SYS):
    offset = std_arith.MulIOp(_to_i32(offset), _i32c(dtype.width // 8)).result
    return rocdl.raw_ptr_buffer_load(
        ir.VectorType.get([vec_width], dtype), rsrc, offset, _i32c(0), aux=cpol
    )


def _bstore(data, rsrc, offset, cpol=0):
    data = as_ir_value(data)
    offset = std_arith.MulIOp(_to_i32(offset), _i32c(data.type.element_type.width // 8)).result
    aux = ir.IntegerAttr.get(T.i32, cpol) if cpol else None
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, offset, _i32c(0), aux=aux)


def _build_sr(m, n, k, TM, TN, S, R, WM, WN, BM, PK, CF, FOLD=0, MAP=0):
    """WM x WN waves split a TM x TN tile and fill an R-line LDS ring; K splits S ways across workgroups, boxed
    BM tiles tall per XCD. PK publishes rounded, packed partials (1: 24-bit, 2: BF16); a wave that sees every partner's tag CF
    lines before the end of its K loop is the only folder and skips publishing."""
    W = WM * WN
    THREADS = WARP * W
    SM, SN = TM // WM, TN // WN
    FR, NF = SM // 16, SN // 16
    NFRAG = FR * NF
    # Rows of a partial M tile read zero from A and their stores fall outside C.
    assert SM % 16 == 0 and SN % 16 == 0 and n % TN == 0
    MT, NB = (m + TM - 1) // TM, n // TN
    NT = MT * NB
    KS = k // S
    assert S > 1 and KS % LINE_K == 0
    J = KS // LINE_K
    DA, DB = TM // 8, TN // 8
    DL = DA + DB
    # A DMA slot is all A or all B. When DL is not a multiple of W, the last slot's DMAs past DL are dummies: they
    # read past B and land in a 1 KiB pad after the ring, so every wave issues DLW DMAs a line.
    assert DA % W == 0
    DLW = -(-DL // W)
    DUMMY = DL % W != 0
    LB = (TM + TN) * LINE_BYTES
    B_OFF = TM * LINE_BYTES
    PAD_LDS = DMA_BYTES if DUMMY else 0
    assert R * LB + PAD_LDS <= LDS_BYTES and DLW * R <= VMCNT_MAX and 2 <= R <= J
    GRID = NT * S
    # MAP 0 with a tile count that is not a multiple of the XCD count pads the grid with idle tiles; tile t runs
    # on XCD t % 8, and a padding tile's DMAs read zeros, its slots sit past the real ones and it stores nothing.
    PAD = MAP == 0 and NT % NUM_XCD != 0
    NTW = NT
    if PAD:
        assert BM == 1 and FOLD == 1
        NTW = -(-NT // NUM_XCD) * NUM_XCD
        GRID = NTW * S
    elif MAP == 0:
        TPG = NT // NUM_XCD
        assert TPG % BM == 0 and MT % BM == 0 and NB % (TPG // BM) == 0
    elif MAP == 1:
        # Split-major: XCD x runs split x % S for one N-group of every M-tile.
        assert NUM_XCD % S == 0
        XS = NUM_XCD // S
        assert NB % XS == 0
        NPG = NB // XS
        assert GRID == NUM_XCD * MT * NPG
    elif MAP == 3:
        # S a multiple of the XCD count: XCD x runs splits x, x + 8, ... of every tile.
        assert S % NUM_XCD == 0 and GRID // NUM_XCD == NT * (S // NUM_XCD)
        SPX = S // NUM_XCD
    else:
        # Split pairs: XCD x runs SX splits of every M-tile of one N-group.
        SX = 2
        SG = S // SX
        assert S % SX == 0 and NUM_XCD % SG == 0 and GRID % NUM_XCD == 0
        NPG = (GRID // NUM_XCD) // (MT * SX)
        assert NB == (NUM_XCD // SG) * NPG
    # Tag loads are issued after line X0's wait, once the last line's DMAs are in flight.
    X0 = J - CF
    assert 1 <= CF <= R and X0 >= 1
    # PK: sign, exponent and 15 mantissa bits, 4 values per 3 dwords.
    PW = 4 if (FOLD == 4 or not PK) else (3 if PK == 1 else 2)
    if FOLD == 4:
        # FOLD = 4: FOLD 2's counter, with each 16 B plane slot {3 packed dwords, tag_lo} so the arrival need not
        # wait for the publish; the counter's reset is issued early in the K loop.
        assert PK and R < J
    if FOLD in (2, 4):
        # FOLD = 2: plain planes plus one 64-bit arrival counter per (tile, wave), a 128 B line each.
        PLANE_ELEMS = NT * S * W * NFRAG * WARP * PW
        assert (PLANE_ELEMS * 4) % 128 == 0
        TAG_ELEMS = NT * W * CNT_STRIDE
    elif FOLD:
        # FOLD = 1: each 16 B slot carries two partials beside the launch tag, {p0, tag_lo, p1, tag_hi}.
        # PK = 2 carries four BF16 partials beside the tag, {p01, p23, tag_lo, tag_hi}, in one slot.
        # Its slots stay in one XCD's L2, so every split of a tile must run on that XCD.
        assert PK in (0, 2) and MAP == 0
        PLANE_ELEMS = NTW * S * W * NFRAG * 2 * WARP * 4
        TAG_ELEMS = 0
    else:
        PLANE_ELEMS = NT * S * W * NFRAG * WARP * PW  # i32 elements
        TAG_ELEMS = NT * S * W * TAG_ELEMS_PER_UNIT
    WS_BYTES = (PLANE_ELEMS + TAG_ELEMS) * 4
    # FOLD 2 with two BF16-packed fragments per lane publishes and reads each partner's pair as one dwordx4.
    V4 = FOLD == 2 and PK == 2 and (NFRAG * PW) % 4 == 0
    NV4 = NFRAG * PW // 4
    # FOLD 2 under MAP 0 keeps a tile's splits on one XCD: planes and counter stay in its L2.
    F2_ST, F2_LD, F2_ATOM = (SLOT_ST_CPOL, SLOT_LD_CPOL, 0) if MAP == 0 else (CPOL_SYS, CPOL_SYS, CPOL_SC1)

    @fx.struct
    class SrStorage:
        ops: fx.Array[fx.BFloat16, (R * LB + PAD_LDS) // BF16_BYTES, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def sr_kernel(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, WS: fx.Pointer):
        a_rsrc = _make_rsrc(A, m * k * BF16_BYTES)
        b_rsrc = _make_rsrc(B, n * k * BF16_BYTES)
        c_rsrc = _make_rsrc(C, m * n * BF16_BYTES)
        ws_rsrc = _make_rsrc(WS, WS_BYTES)

        lds = fx.SharedAllocator().allocate(SrStorage)
        lds_base = fx.to_llvm_ptr(lds.ops.peek().ptr)

        tid = fx.thread_idx.x
        wid = tid // WARP
        lane = tid % WARP
        pid = fx.block_idx.x
        xcd = pid % NUM_XCD
        grp = pid // NUM_XCD
        if const_expr(PAD):
            s_idx = grp % S
            tile = (grp // S) * NUM_XCD + xcd
            m_tile = tile % MT
            n_tile = tile // MT
        elif const_expr(MAP == 0):
            s_idx = grp % S
            tile = xcd * TPG + grp // S
            bx = tile // TPG
            lt = tile % TPG
            m_tile = (bx % (MT // BM)) * BM + lt % BM
            n_tile = (bx // (MT // BM)) * (TPG // BM) + lt // BM
        elif const_expr(MAP == 1):
            s_idx = xcd % S
            m_tile = grp % MT
            n_tile = (xcd // S) * NPG + grp // MT
            tile = n_tile * MT + m_tile
        elif const_expr(MAP == 3):
            s_idx = xcd + NUM_XCD * (grp % SPX)
            tile = grp // SPX
            m_tile = tile % MT
            n_tile = tile // MT
        else:
            s_idx = (xcd % SG) * SX + grp % SX
            m_tile = (grp // SX) % MT
            n_tile = (xcd // SG) * NPG + grp // (SX * MT)
            tile = n_tile * MT + m_tile
        n0 = n_tile * TN
        m0 = m_tile * TM
        wm = wid % WM
        wn = wid // WM

        drow = lane // 8
        dchunk = (lane % 8) ^ drow
        k_lane = fx.Index(s_idx * KS + dchunk * 8)
        d_of = [fx.Index(wid) + W * t for t in range_constexpr(DLW)]
        goffs = []
        for t in range_constexpr(DLW):
            d = d_of[t]
            if const_expr(t * W < DA):
                row = fx.Index(m0) + d * 8 + drow
            else:
                row = fx.Index(n0) + (d - DA) * 8 + drow
            goff = fx.Int32((row * k + k_lane) * BF16_BYTES)
            if const_expr(DUMMY and t == DLW - 1):
                goff = (d < DL).select(goff, fx.Int32(OOB_ELEM * BF16_BYTES))
            goffs.append(goff)
        # A groups at d KiB, B groups after B_OFF (= DA KiB): both are d KiB into the line.
        lds_doff = [
            rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, d_of[t] * DMA_BYTES))
            for t in range_constexpr(DLW)
        ]
        dma_ptr0 = [_sr_gep(lds_base, lds_doff[t]) for t in range_constexpr(DLW)]
        if const_expr(DUMMY):
            real_last = fx.Index(wid) + W * (DLW - 1) < DL
            pad_ptr = _sr_gep(lds_base, R * LB)

        def dma(rsrc, lds_ptr, goff, soff):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, as_ir_value(goff), as_ir_value(rsrc), as_ir_value(soff)],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen offset:0 sc0 lds",
                "s,v,s,s",
                has_side_effects=True,
            )

        def issue_line(jj):
            soff = fx.Int32(jj * LINE_BYTES)
            for t in range_constexpr(DLW):
                rs = a_rsrc if t * W < DA else b_rsrc
                lp = _sr_gep(dma_ptr0[t], (jj % R) * LB)
                if const_expr(DUMMY and t == DLW - 1):
                    lp = std_arith.SelectOp(as_ir_value(real_last), lp, pad_ptr).result
                dma(rs, lp, goffs[t], soff)

        if const_expr(FOLD == 2):
            # Read this (tile, wave)'s counter before the ring fills; it is used after the K loop drained.
            cnt_e = PLANE_ELEMS + (fx.Index(tile) * W + fx.Index(wid)) * CNT_STRIDE
            pre_cnt = _bload(ws_rsrc, cnt_e, 2, T.i32)
        if const_expr(FOLD == 4):
            # Issued outside the compiler's wait tracking: line 0's explicit wait covers it.
            cnt_e = PLANE_ELEMS + (fx.Index(tile) * W + fx.Index(wid)) * CNT_STRIDE
            pre_cnt = llvm.InlineAsmOp(
                T.vec(2, T.i32),
                [std_arith.MulIOp(_to_i32(cnt_e), _i32c(4)).result, ws_rsrc],
                "buffer_load_dwordx2 $0, $1, $2, 0 offen sc0 sc1",
                "=v,v,s",
                has_side_effects=True,
            ).result

        for jj in range_constexpr(R):
            issue_line(jj)

        lr = lane % 16
        g = lane // 16
        rr = lr % 8
        sw = [(rr * 8 + ((g + 4 * h) ^ rr)) * 16 for h in range(2)]
        FRAG_B = 16 * LINE_BYTES
        a_ptr = [
            _sr_gep(
                lds_base,
                arith.index_cast(T.i64, fx.Index(wm * (FR * FRAG_B) + (lr // 8) * DMA_BYTES + sw[h])),
            )
            for h in range_constexpr(2)
        ]
        b_ptr = [
            _sr_gep(
                lds_base,
                arith.index_cast(T.i64, fx.Index(wn * (NF * FRAG_B) + (lr // 8) * DMA_BYTES + sw[h] + B_OFF)),
            )
            for h in range_constexpr(2)
        ]
        frag_t = T.vec(8, T.bf16)
        acc = [arith.constant_vector(0.0, T.vec(4, T.f32)) for _ in range_constexpr(NFRAG)]

        def read_frags(jj):
            sl_off = (jj % R) * LB
            bfs = []
            afs = []
            for h in range_constexpr(2):
                bfs.append(
                    [
                        llvm.LoadOp(frag_t, _sr_gep(b_ptr[h], sl_off + nf * FRAG_B), alignment=16).result
                        for nf in range_constexpr(NF)
                    ]
                )
                afs.append(
                    [
                        llvm.LoadOp(frag_t, _sr_gep(a_ptr[h], sl_off + fr * FRAG_B), alignment=16).result
                        for fr in range_constexpr(FR)
                    ]
                )
            return bfs, afs

        def sync_line(jj):
            # Wait until line jj landed for every wave; line jj > 0 waits before line jj + R - 1 is issued.
            pend = R - 1 if jj == 0 else min(J - 1, jj + R - 2) - jj
            extra = S if (jj > X0 and not FOLD) else 0
            if const_expr(FOLD == 4 and 2 <= jj <= R - 1):
                extra = 1  # the counter reset, issued after line R - 1
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({DLW * pend + extra}) lgkmcnt(0)\n\ts_barrier",
                "",
                has_side_effects=True,
            )
            rocdl.sched_barrier(0)

        did = llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
        qp = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
        qpi = llvm.PtrToIntOp(T.i64, qp).result
        tag = std_arith.AddIOp(
            std_arith.MulIOp(did, _i64c(TAG_H1)).result, std_arith.MulIOp(qpi, _i64c(TAG_H2)).result
        ).result
        tag_lo = std_arith.TruncIOp(T.i32, tag).result
        tag_hi = std_arith.TruncIOp(T.i32, std_arith.ShRUIOp(tag, _i64c(32)).result).result
        oob = fx.Index(OOB_ELEM)

        def unit(sp):
            return (fx.Index(tile * S) + sp) * W + fx.Index(wid)

        def tag_off(sp):
            return PLANE_ELEMS + unit(sp) * TAG_ELEMS_PER_UNIT

        mine = [fx.Index(s_idx) == sp for sp in range(S)]

        def ext(v, e):
            return vector.extract(as_ir_value(v), static_position=[e], dynamic_position=[])

        def tag_loads(skip=None):
            offs = []
            for sp in range_constexpr(S):
                o = mine[sp].select(oob, tag_off(sp))
                if skip is not None:
                    o = std_arith.SelectOp(skip, as_ir_value(oob), as_ir_value(o)).result
                offs.append(o)
            return [_bload(ws_rsrc, offs[sp], 2, T.i32) for sp in range_constexpr(S)]

        def tags_ok(tls):
            ok = None
            for sp in range_constexpr(S):
                lo = rocdl.readfirstlane(T.i32, ext(tls[sp], 0))
                hi = rocdl.readfirstlane(T.i32, ext(tls[sp], 1))
                e = std_arith.AndIOp(
                    std_arith.CmpIOp(std_arith.CmpIPredicate.eq, as_ir_value(lo), tag_lo).result,
                    std_arith.CmpIOp(std_arith.CmpIPredicate.eq, as_ir_value(hi), tag_hi).result,
                ).result
                e = std_arith.OrIOp(as_ir_value(mine[sp]), e).result
                ok = e if ok is None else std_arith.AndIOp(ok, e).result
            return ok

        def reset_counter():
            # Reset a stale counter to this launch's base; the arrival is ordered after it by the K loop's waits.
            lo = rocdl.readfirstlane(T.i32, ext(pre_cnt, 0))
            hi = rocdl.readfirstlane(T.i32, ext(pre_cnt, 1))
            w = std_arith.OrIOp(
                std_arith.ShLIOp(std_arith.ExtUIOp(T.i64, as_ir_value(hi)).result, _i64c(32)).result,
                std_arith.ExtUIOp(T.i64, as_ir_value(lo)).result,
            ).result
            base = std_arith.ShLIOp(tag, _i64c(8)).result
            stale = std_arith.CmpIOp(
                std_arith.CmpIPredicate.ne,
                std_arith.ShRUIOp(std_arith.XOrIOp(w, base).result, _i64c(8)).result,
                _i64c(0),
            ).result
            lane0 = as_ir_value(fx.Index(lane) == 0)
            cnt_b = std_arith.MulIOp(_to_i32(cnt_e), _i32c(4)).result
            oob_b = _i32c(OOB_ELEM * 4)
            cas_off = std_arith.SelectOp(std_arith.AndIOp(stale, lane0).result, cnt_b, oob_b).result
            rocdl_d.raw_ptr_buffer_atomic_cmpswap(
                T.i64, base, w, ws_rsrc, cas_off, _i32c(0), aux=ir.IntegerAttr.get(T.i32, CPOL_SC1)
            )
            return base, lane0, cnt_b, oob_b

        sync_line(0)
        cur = read_frags(0)
        for jj in range_constexpr(J):
            if const_expr(jj + 1 < J):
                sync_line(jj + 1)
                if const_expr(FOLD == 4 and jj == 0):
                    cnt_state = reset_counter()
                if const_expr(jj + R < J):
                    issue_line(jj + R)
                if const_expr(jj + 1 == X0 and not FOLD):
                    pre_tl = tag_loads()
                nxt = read_frags(jj + 1)
            bfs, afs = cur
            for h in range_constexpr(2):
                for fr in range_constexpr(FR):
                    for nf in range_constexpr(NF):
                        acc[fr * NF + nf] = rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [bfs[h][nf], afs[h][fr], as_ir_value(acc[fr * NF + nf]), 0, 0, 0]
                        )
            if const_expr(jj + 1 < J):
                cur = nxt

        def c_off(f):
            a_row = fx.Index(m0 + wm * SM) + (f // NF) * 16 + fx.Index(lr)
            col = fx.Index(n0 + wn * SN) + (f % NF) * 16 + fx.Index(g) * 4
            return a_row * n + col

        def plane_off(sp, f):
            if const_expr(V4):
                # A lane's fragments sit side by side: one dwordx4 per (unit, lane).
                return unit(sp) * (NFRAG * WARP * PW) + fx.Index(lane) * (NFRAG * PW) + f * PW
            return (unit(sp) * NFRAG + f) * (WARP * PW) + fx.Index(lane) * PW

        def shl(x, b):
            return std_arith.ShLIOp(x, _i32c(b)).result

        def shr(x, b):
            return std_arith.ShRUIOp(x, _i32c(b)).result

        def bor(x, y):
            return std_arith.OrIOp(x, y).result

        def pack(v):
            if const_expr(PK == 2):
                # PK 2: round-to-nearest-even BF16 pairs, 4 values per 2 dwords.
                return vector.bitcast(T.vec(2, T.i32), std_arith.TruncFOp(T.vec(4, T.bf16), as_ir_value(v)).result)
            r = []
            for e in range_constexpr(4):
                x = vector.extract(
                    vector.bitcast(T.vec(4, T.i32), as_ir_value(v)), static_position=[e], dynamic_position=[]
                )
                odd = std_arith.AndIOp(shr(x, 8), _i32c(1)).result
                x = std_arith.AddIOp(std_arith.AddIOp(x, _i32c(0x7F)).result, odd).result
                r.append(shr(x, 8))
            d0 = bor(r[0], shl(r[1], 24))
            d1 = bor(shr(r[1], 8), shl(r[2], 16))
            d2 = bor(shr(r[2], 16), shl(r[3], 8))
            return vector.FromElementsOp(T.vec(3, T.i32), [d0, d1, d2]).result

        def unpack(d):
            if const_expr(PK == 2):
                return std_arith.ExtFOp(T.vec(4, T.f32), vector.bitcast(T.vec(4, T.bf16), as_ir_value(d))).result
            d0, d1, d2 = [
                vector.extract(as_ir_value(d), static_position=[e], dynamic_position=[]) for e in range(3)
            ]
            f0 = shl(d0, 8)
            f1 = bor(shl(shr(d0, 24), 8), shl(d1, 16))
            f2 = bor(shl(shr(d1, 16), 8), shl(d2, 24))
            f3 = std_arith.AndIOp(d2, _i32c(-256)).result
            return vector.bitcast(
                T.vec(4, T.f32), vector.FromElementsOp(T.vec(4, T.i32), [f0, f1, f2, f3]).result
            )

        def slot_off(sp, f, h):
            return ((unit(sp) * NFRAG + f) * 2 + h) * (WARP * 4) + fx.Index(lane) * 4

        def i1and(x, y):
            return x if y is None else (y if x is None else std_arith.AndIOp(x, y).result)

        def slot_epilogue():
            # Publish, then read every partner's slots once: a lane whose partners all carry this launch's
            # tag folds in split order. The split whose stores were acknowledged last sees all of them.
            NH = 1 if PK else 2
            packed = [pack(acc[f]) for f in range_constexpr(NFRAG)] if PK else None
            own = [unpack(packed[f]) for f in range_constexpr(NFRAG)] if PK else acc
            for f in range_constexpr(NFRAG):
                vi = vector.bitcast(T.vec(4, T.i32), as_ir_value(acc[f]))
                for h in range_constexpr(NH):
                    if const_expr(PK):
                        words = [ext(packed[f], 0), ext(packed[f], 1), tag_lo, tag_hi]
                    else:
                        words = [ext(vi, 2 * h), tag_lo, ext(vi, 2 * h + 1), tag_hi]
                    sv = vector.FromElementsOp(T.vec(4, T.i32), words).result
                    _bstore(sv, ws_rsrc, slot_off(s_idx, f, h), cpol=SLOT_ST_CPOL)
            fx.rocdl.s_waitcnt(vmcnt=0)
            lds_ = []
            for sp in range_constexpr(S):
                row = []
                for f in range_constexpr(NFRAG):
                    for h in range_constexpr(NH):
                        off = mine[sp].select(oob, slot_off(sp, f, h))
                        row.append(_bload(ws_rsrc, off, 4, T.i32, cpol=SLOT_LD_CPOL))
                lds_.append(row)
            ok = None
            for sp in range_constexpr(S):
                e = None
                for v in lds_[sp]:
                    tl, th = (2, 3) if PK else (1, 3)
                    c = std_arith.AndIOp(
                        std_arith.CmpIOp(std_arith.CmpIPredicate.eq, as_ir_value(ext(v, tl)), tag_lo).result,
                        std_arith.CmpIOp(std_arith.CmpIPredicate.eq, as_ir_value(ext(v, th)), tag_hi).result,
                    ).result
                    e = i1and(e, c)
                e = std_arith.OrIOp(as_ir_value(mine[sp]), e).result
                ok = i1and(ok, e)
            if const_expr(PAD):
                ok = std_arith.AndIOp(ok, as_ir_value(fx.Index(tile) < NT)).result
            sums = [None] * NFRAG
            for sp in range_constexpr(S):
                for f in range_constexpr(NFRAG):
                    if const_expr(PK):
                        l0 = lds_[sp][f]
                        pv = unpack(vector.FromElementsOp(T.vec(2, T.i32), [ext(l0, 0), ext(l0, 1)]).result)
                    else:
                        l0, l1 = lds_[sp][2 * f], lds_[sp][2 * f + 1]
                        pv = vector.bitcast(
                            T.vec(4, T.f32),
                            vector.FromElementsOp(
                                T.vec(4, T.i32), [ext(l0, 0), ext(l0, 2), ext(l1, 0), ext(l1, 2)]
                            ).result,
                        )
                    pf = std_arith.SelectOp(as_ir_value(mine[sp]), as_ir_value(own[f]), pv).result
                    sums[f] = pf if sums[f] is None else std_arith.AddFOp(sums[f], pf).result
            for f in range_constexpr(NFRAG):
                outv = std_arith.TruncFOp(T.vec(4, T.bf16), as_ir_value(sums[f])).result
                coff = std_arith.SelectOp(ok, as_ir_value(c_off(f)), as_ir_value(oob)).result
                _bstore(outv, c_rsrc, coff)

        if const_expr(FOLD == 1):
            slot_epilogue()
        elif const_expr(FOLD == 4):
            base, lane0, cnt_b, oob_b = cnt_state
            packed = [pack(acc[f]) for f in range_constexpr(NFRAG)]
            own = [unpack(packed[f]) for f in range_constexpr(NFRAG)]
            for f in range_constexpr(NFRAG):
                if const_expr(PK == 2):
                    words = [ext(packed[f], 0), ext(packed[f], 1), tag_lo, tag_hi]
                else:
                    words = [ext(packed[f], 0), ext(packed[f], 1), ext(packed[f], 2), tag_lo]
                pub = vector.FromElementsOp(T.vec(4, T.i32), words).result
                _bstore(pub, ws_rsrc, plane_off(s_idx, f), cpol=CPOL_SYS)
            add_off = std_arith.SelectOp(lane0, cnt_b, oob_b).result
            old = llvm.call_intrinsic(
                T.i64,
                "llvm.amdgcn.raw.ptr.buffer.atomic.add.i64",
                [_i64c(1), ws_rsrc, add_off, _i32c(0), _i32c(CPOL_SC1)],
                [],
                [],
            )
            old = rocdl.readfirstlane(T.i64, old)
            ok = std_arith.CmpIOp(
                std_arith.CmpIPredicate.eq,
                as_ir_value(old),
                std_arith.AddIOp(base, _i64c(S - 1)).result,
            ).result
            offs = []
            for sp in range_constexpr(S):
                use = std_arith.AndIOp(
                    ok, std_arith.XOrIOp(as_ir_value(mine[sp]), as_ir_value(arith.constant(True))).result
                ).result
                for f in range_constexpr(NFRAG):
                    offs.append(
                        std_arith.SelectOp(use, as_ir_value(plane_off(sp, f)), as_ir_value(oob)).result
                    )
            # The folder re-reads until every partner slot carries this launch's tag: each partner issued its
            # publish before its arrival, so the wait is bounded by the stores' flight, not by any scheduling.
            vt = T.vec(4, T.i32)
            loop = scf_d.WhileOp([T.i32] + [vt] * len(offs), [_i32c(0)])
            before = loop.regions[0].blocks.append(T.i32)
            after = loop.regions[1].blocks.append(*([T.i32] + [vt] * len(offs)))
            with ir.InsertionPoint(before):
                it = before.arguments[0]
                vals = [_bload(ws_rsrc, o, 4, T.i32) for o in offs]
                good = None
                for sp in range_constexpr(S):
                    for f in range_constexpr(NFRAG):
                        v = vals[sp * NFRAG + f]
                        if const_expr(PK == 2):
                            c = std_arith.AndIOp(
                                std_arith.CmpIOp(std_arith.CmpIPredicate.eq, as_ir_value(ext(v, 2)), tag_lo).result,
                                std_arith.CmpIOp(std_arith.CmpIPredicate.eq, as_ir_value(ext(v, 3)), tag_hi).result,
                            ).result
                        else:
                            c = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, as_ir_value(ext(v, 3)), tag_lo).result
                        c = std_arith.OrIOp(as_ir_value(mine[sp]), c).result
                        good = i1and(good, c)
                bad = std_arith.XOrIOp(good, as_ir_value(arith.constant(True))).result
                more = std_arith.AndIOp(std_arith.AndIOp(bad, ok).result, std_arith.CmpIOp(
                    std_arith.CmpIPredicate.ult, it, _i32c(POLL_MAX)
                ).result).result
                scf_d.ConditionOp(more, [it] + vals)
            with ir.InsertionPoint(after):
                llvm.InlineAsmOp(None, [], "s_sleep 1", "", has_side_effects=True)
                scf_d.YieldOp([std_arith.AddIOp(after.arguments[0], _i32c(1)).result])
            vals = list(loop.results)[1:]
            sums = [None] * NFRAG
            for sp in range_constexpr(S):
                for f in range_constexpr(NFRAG):
                    v = vals[sp * NFRAG + f]
                    if const_expr(PK == 2):
                        v = vector.FromElementsOp(T.vec(2, T.i32), [ext(v, 0), ext(v, 1)]).result
                    pv = unpack(v)
                    pf = std_arith.SelectOp(as_ir_value(mine[sp]), as_ir_value(own[f]), pv).result
                    sums[f] = pf if sums[f] is None else std_arith.AddFOp(sums[f], pf).result
            for f in range_constexpr(NFRAG):
                outv = std_arith.TruncFOp(T.vec(4, T.bf16), as_ir_value(sums[f])).result
                coff = std_arith.SelectOp(ok, as_ir_value(c_off(f)), as_ir_value(oob)).result
                _bstore(outv, c_rsrc, coff)
        elif const_expr(FOLD == 2):
            # Reset a stale counter to this launch's base, publish, then arrive: the S-th arrival folds.
            lo = rocdl.readfirstlane(T.i32, ext(pre_cnt, 0))
            hi = rocdl.readfirstlane(T.i32, ext(pre_cnt, 1))
            w = std_arith.OrIOp(
                std_arith.ShLIOp(std_arith.ExtUIOp(T.i64, as_ir_value(hi)).result, _i64c(32)).result,
                std_arith.ExtUIOp(T.i64, as_ir_value(lo)).result,
            ).result
            base = std_arith.ShLIOp(tag, _i64c(8)).result
            stale = std_arith.CmpIOp(
                std_arith.CmpIPredicate.ne,
                std_arith.ShRUIOp(std_arith.XOrIOp(w, base).result, _i64c(8)).result,
                _i64c(0),
            ).result
            lane0 = as_ir_value(fx.Index(lane) == 0)
            cnt_b = std_arith.MulIOp(_to_i32(cnt_e), _i32c(4)).result
            oob_b = _i32c(OOB_ELEM * 4)
            cas_off = std_arith.SelectOp(std_arith.AndIOp(stale, lane0).result, cnt_b, oob_b).result
            rocdl_d.raw_ptr_buffer_atomic_cmpswap(
                T.i64, base, w, ws_rsrc, cas_off, _i32c(0), aux=ir.IntegerAttr.get(T.i32, F2_ATOM)
            )
            packed = [pack(acc[f]) for f in range_constexpr(NFRAG)] if PK else None
            own = [unpack(packed[f]) for f in range_constexpr(NFRAG)] if PK else acc
            if const_expr(V4):
                words = [ext(packed[f], e) for f in range(NFRAG) for e in range(PW)]
                for c in range_constexpr(NV4):
                    pub = vector.FromElementsOp(T.vec(4, T.i32), words[4 * c : 4 * c + 4]).result
                    _bstore(pub, ws_rsrc, plane_off(s_idx, 4 * c // PW), cpol=F2_ST)
            else:
                for f in range_constexpr(NFRAG):
                    pub = packed[f] if PK else vector.bitcast(T.vec(4, T.i32), as_ir_value(acc[f]))
                    _bstore(pub, ws_rsrc, plane_off(s_idx, f), cpol=F2_ST)
            fx.rocdl.s_waitcnt(vmcnt=0)
            if const_expr(FENCE_REL):
                llvm.fence(llvm.AtomicOrdering.release, syncscope="agent")
            add_off = std_arith.SelectOp(lane0, cnt_b, oob_b).result
            old = llvm.call_intrinsic(
                T.i64,
                "llvm.amdgcn.raw.ptr.buffer.atomic.add.i64",
                [_i64c(1), ws_rsrc, add_off, _i32c(0), _i32c(F2_ATOM)],
                [],
                [],
            )
            old = rocdl.readfirstlane(T.i64, old)
            if const_expr(FENCE_ACQ):
                llvm.fence(llvm.AtomicOrdering.acquire, syncscope="agent")
            ok = std_arith.CmpIOp(
                std_arith.CmpIPredicate.eq,
                as_ir_value(old),
                std_arith.AddIOp(base, _i64c(S - 1)).result,
            ).result
            sums = [None] * NFRAG
            for sp in range_constexpr(S):
                use = std_arith.AndIOp(
                    ok, std_arith.XOrIOp(as_ir_value(mine[sp]), as_ir_value(arith.constant(True))).result
                ).result
                if const_expr(V4):
                    v4 = []
                    for c in range_constexpr(NV4):
                        off = std_arith.SelectOp(
                            use, as_ir_value(plane_off(sp, 4 * c // PW)), as_ir_value(oob)
                        ).result
                        ld = _bload(ws_rsrc, off, 4, T.i32, cpol=F2_LD)
                        v4 += [ext(ld, e) for e in range(4)]
                for f in range_constexpr(NFRAG):
                    off = std_arith.SelectOp(use, as_ir_value(plane_off(sp, f)), as_ir_value(oob)).result
                    if const_expr(V4):
                        pv = unpack(
                            vector.FromElementsOp(T.vec(2, T.i32), [v4[f * PW], v4[f * PW + 1]]).result
                        )
                    elif const_expr(PK):
                        pv = unpack(_bload(ws_rsrc, off, PW, T.i32, cpol=F2_LD))
                    else:
                        pv = vector.bitcast(T.vec(4, T.f32), _bload(ws_rsrc, off, 4, T.i32, cpol=F2_LD))
                    pf = std_arith.SelectOp(as_ir_value(mine[sp]), as_ir_value(own[f]), pv).result
                    sums[f] = pf if sums[f] is None else std_arith.AddFOp(sums[f], pf).result
            for f in range_constexpr(NFRAG):
                outv = std_arith.TruncFOp(T.vec(4, T.bf16), as_ir_value(sums[f])).result
                coff = std_arith.SelectOp(ok, as_ir_value(c_off(f)), as_ir_value(oob)).result
                _bstore(outv, c_rsrc, coff)
        else:
            packed = [pack(acc[f]) for f in range_constexpr(NFRAG)] if PK else None

            # Every partner published before this wave looked, so none saw this wave's tag: it is the only folder.
            pre = tags_ok(pre_tl)

            def skip_off(o):
                return std_arith.SelectOp(pre, as_ir_value(oob), as_ir_value(o)).result

            for f in range_constexpr(NFRAG):
                pub = packed[f] if PK else vector.bitcast(T.vec(4, T.i32), as_ir_value(acc[f]))
                _bstore(pub, ws_rsrc, skip_off(plane_off(s_idx, f)), cpol=CPOL_SYS)
            fx.rocdl.s_waitcnt(vmcnt=0)
            tv = vector.FromElementsOp(T.vec(2, T.i32), [tag_lo, tag_hi]).result
            _bstore(tv, ws_rsrc, skip_off((fx.Index(lane) == 0).select(tag_off(s_idx), oob)), cpol=CPOL_SYS)
            fx.rocdl.s_waitcnt(vmcnt=0)

            ok = std_arith.OrIOp(pre, tags_ok(tag_loads(pre))).result
            sums = [None] * NFRAG
            own = [unpack(packed[f]) for f in range_constexpr(NFRAG)] if PK else acc
            for sp in range_constexpr(S):
                use = std_arith.AndIOp(
                    ok, std_arith.XOrIOp(as_ir_value(mine[sp]), as_ir_value(arith.constant(True))).result
                ).result
                for f in range_constexpr(NFRAG):
                    off = std_arith.SelectOp(use, as_ir_value(plane_off(sp, f)), as_ir_value(oob)).result
                    if const_expr(PK):
                        pv = unpack(_bload(ws_rsrc, off, PW, T.i32))
                    else:
                        pv = vector.bitcast(T.vec(4, T.f32), _bload(ws_rsrc, off, 4, T.i32))
                    pf = std_arith.SelectOp(as_ir_value(mine[sp]), as_ir_value(own[f]), pv).result
                    sums[f] = pf if sums[f] is None else std_arith.AddFOp(sums[f], pf).result
            for f in range_constexpr(NFRAG):
                outv = std_arith.TruncFOp(T.vec(4, T.bf16), as_ir_value(sums[f])).result
                coff = std_arith.SelectOp(ok, as_ir_value(c_off(f)), as_ir_value(oob)).result
                _bstore(outv, c_rsrc, coff)

    @flyc.jit
    def launch(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, WS: fx.Pointer, stream: fx.Stream):
        sr_kernel(C, A, B, WS).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch, WS_BYTES



_GEMV_M = (1,)

# (W, C) per M: W waves split K over C output columns per workgroup.
_GEMV_KS = {1: (2, 2), 2: (7, 4)}

# (W, TN, R, TM, TME, ROT) per M: 224 workgroups at N = 896, so every CU streams B.
_SKW_CONFIG = {}

# (TM, TN, S, R, WM, WN, BM, PK, CF, FOLD, MAP) per M. MAP 0 keeps every K split of a tile on one XCD; MAP 1
# runs split x % S on XCD x; MAP 2 runs a pair of splits of every M-tile of an N-group on one XCD.
_SR_CONFIG = {
    4: (16, 16, 4, 14, 1, 1, 1, 2, 4, 1, 0),
    8: (16, 16, 4, 14, 1, 1, 1, 2, 4, 1, 0),
    16: (16, 32, 8, 8, 1, 2, 1, 2, 4, 1, 0),
    32: (32, 32, 8, 8, 2, 2, 1, 2, 4, 1, 0),
    64: (64, 32, 8, 8, 4, 2, 1, 2, 4, 1, 0),
    128: (64, 64, 8, 6, 4, 2, 1, 2, 4, 2, 1),
    256: (64, 64, 4, 7, 4, 2, 1, 2, 4, 2, 1),
}

# Preload kernel arguments into user SGPRs.
_COMPILE_HINTS = {"llvm_options": {"amdgpu-kernarg-preload-count": 16}}


@functools.cache
def _launcher(m, n, k):
    if m in _GEMV_KS:
        return flyc.compile[_COMPILE_HINTS](_build_gemv_ks_launcher(m, n, k, *_GEMV_KS[m])), None
    if m in _GEMV_M:
        return flyc.compile[_COMPILE_HINTS](_build_gemv_launcher(m, n, k)), None
    if m in _SKW_CONFIG:
        return flyc.compile[_COMPILE_HINTS](_build_skw(m, n, k, *_SKW_CONFIG[m])), None
    launch, ws_bytes = _build_sr(m, n, k, *_SR_CONFIG[m])
    return flyc.compile[_COMPILE_HINTS](launch), ws_bytes


def _ptr_arg(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr())


def run(*, a, b, trans_b, bias, out_dtype, out):
    m, k = a.shape
    n = b.shape[0]
    launch, ws_bytes = _launcher(m, n, k)
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    if ws_bytes is None:
        launch(a, b, out, stream=stream)
        return
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=a.device)
    launch(_ptr_arg(out), _ptr_arg(a), _ptr_arg(b), _ptr_arg(ws), stream)
