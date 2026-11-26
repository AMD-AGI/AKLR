"""FlyDSL BF16 GEMM ``out = a @ b.T`` for small M by in-workgroup split-K: each wave DMAs its K slice
into private LDS and runs the MFMAs, and the partials are summed in fixed wave order through LDS
before one BF16 rounding. No workspace and one launch per call; other shapes use ``torch.matmul``."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, scf
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

_WARP = 64
_FRAG = 8  # bf16 per 16 B chunk
_LINE = 64  # bf16 per 128 B line
_LINE_BYTES = _LINE * 2
_GROUP_BYTES = 8 * _LINE_BYTES  # one line of 8 rows: one DMA instruction
_FRAG_BYTES = 16 * _LINE_BYTES  # one line of a 16-row MFMA operand
_XCDS = 8
_XCD_BITS = _XCDS.bit_length() - 1
_LDS_BYTES = 160 * 1024
_RSRC_FLAGS = (7 << 12) | (4 << 15)
_MAX_RECORDS = 0xFFFFFFFF


def _unwrap(value):
    return value.ir_value() if hasattr(value, "ir_value") and not isinstance(value, ir.Value) else value


def _i32c(value):
    return std_arith.ConstantOp(T.i32, ir.IntegerAttr.get(T.i32, value)).result


def _i64c(value):
    return std_arith.ConstantOp(T.i64, ir.IntegerAttr.get(T.i64, value)).result


def _idxc(value):
    return std_arith.ConstantOp(ir.IndexType.get(), ir.IntegerAttr.get(ir.IndexType.get(), value)).result


def _ushr(x, s):
    return std_arith.ShRUIOp(x, _idxc(s)).result


def _ushl(x, s):
    return std_arith.ShLIOp(x, _idxc(s)).result


def _uand(x, v):
    return std_arith.AndIOp(x, _idxc(v)).result


def _uor(x, y):
    return std_arith.OrIOp(x, y).result


def _lds_ptr(addr_i64):
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _unwrap(addr_i64)).result


def _gep(base_ptr, byte_offset):
    if isinstance(byte_offset, int):
        dyn, const = [], [byte_offset]
    else:
        dyn, const = [_unwrap(byte_offset)], [-(2**31)]
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, const, T.i8, None).result


def _buffer_rsrc(ptr, rows=None, row_bytes=0):
    """Raw buffer descriptor over ``ptr``; given ``rows`` it ends after that many rows, so loads past
    them return zero and fetch nothing."""
    base = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), _unwrap(fx.Int64(fx.ptrtoint(ptr)))).result
    if rows is None:
        records = _i64c(_MAX_RECORDS)
    else:
        records = std_arith.MulIOp(std_arith.ExtUIOp(T.i64, _unwrap(rows)).result, _i64c(row_bytes)).result
    stride = std_arith.ConstantOp(T.i16, ir.IntegerAttr.get(T.i16, 0)).result
    return rocdl_d.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"), base, stride, records, _i32c(_RSRC_FLAGS)
    ).result


def _buffer_store(data, rsrc, elem_offset):
    data = _unwrap(data)
    offset = std_arith.IndexCastOp(T.i32, _unwrap(elem_offset)).result
    offset = std_arith.MulIOp(offset, _i32c(data.type.element_type.width // 8)).result
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, offset, _i32c(0), aux=None)


def _dma(rsrc, lds_ptr, goff, imm, pre=""):
    # The instruction offset is added to both the global and the LDS address (M0).
    llvm.InlineAsmOp(
        None,
        [lds_ptr, goff, rsrc],
        f"{pre}s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen offset:{imm} sc0 lds",
        "s,v,s",
        has_side_effects=True,
    )


def _wait_vmcnt(count):
    llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({count})", "", has_side_effects=True)


def mfma_bf16_16x16x32(a_frag, b_frag, c_frag):
    return rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a_frag, b_frag, c_frag, 0, 0, 0])


def ptr_arg(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr())


# Kernarg preload into SGPRs lets the first DMA skip the kernarg s_load; it pays only on the
# multi-row-tile kernels, so it is chosen per kernel.
_HINTS_PRELOAD = {"llvm_options": {"amdgpu-kernarg-preload-count": 16}}


def _run_compiled(exe, preload, *args):
    cf = getattr(exe, "_cf", None)
    if cf is None:
        cf = (flyc.compile[_HINTS_PRELOAD] if preload else flyc.compile)(exe, *args)
        exe._cf = cf
    cf(*args)


@functools.lru_cache(maxsize=64)
def _compile_skw_av(n: int, k: int, W: int, TM: int, TN: int, MT: int, R: int, lrot: tuple):
    """TMxTN output tile per workgroup, K split over W waves; each wave streams its K slice line by
    line through an R-slot LDS ring. ``lrot = (ra, rb)`` starts workgroup (m_tile, n_group) at line
    ra*m_tile + rb*n_group so co-resident workgroups do not read the same columns in lockstep."""
    THREADS = _WARP * W
    FR = TM // 16
    FN = max(1, TN // 16)
    NF = FR * FN
    assert TM in (16, 32) and TN in (8, 16, 32)
    assert n % TN == 0 and k % (W * _LINE) == 0
    NB = n // TN
    assert MT == 1 or (NB % _XCDS == 0 and MT & (MT - 1) == 0)
    KW = k // W
    J = KW // _LINE  # lines per wave
    R = min(R, J)
    DA, DB = TM // 8, TN // 8  # DMA instructions per line
    DL = DA + DB
    B_OFF = TM * _LINE_BYTES
    LB = (TM + TN) * _LINE_BYTES  # LDS bytes per ring slot
    WAVE_BYTES = R * LB
    assert NF * _WARP * 16 <= WAVE_BYTES
    assert W * WAVE_BYTES <= _LDS_BYTES
    ROT = lrot != (0, 0)
    assert not ROT or (MT > 1 and J & (J - 1) == 0)
    KERNEL_NAME = f"fly_skw_bf16_{TM}x{TN}_W{W}_R{R}_MT{MT}" + (f"_lr{lrot[0]}_{lrot[1]}" if ROT else "")

    @fx.struct
    class SkwAvStorage:
        ops: fx.Array[fx.BFloat16, W * WAVE_BYTES // 2, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def skw_av_kernel(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, m: fx.Int32):
        b_rsrc = _buffer_rsrc(B)
        c_rsrc = _buffer_rsrc(C)
        a_rsrc = _buffer_rsrc(A, m, k * 2)

        lds = fx.SharedAllocator().allocate(SkwAvStorage)
        ops_i64 = fx.Int64(fx.ptrtoint(lds.ops.peek().ptr))

        tid = fx.thread_idx.x
        wid = tid // _WARP
        l = tid % _WARP
        pid = fx.block_idx.x
        if const_expr(MT == 1):
            n_tile = pid
            m_tile = 0
        else:
            # Workgroups sharing a B tile land on the same XCD (dispatch is pid % _XCDS); pid is
            # non-negative and MT a power of two, so unsigned shifts and masks decode it.
            pid_u = _unwrap(fx.Index(pid))
            mt_u = _uand(_ushr(pid_u, _XCD_BITS), MT - 1)
            ng_u = _ushr(pid_u, _XCD_BITS + MT.bit_length() - 1)
            n_tile = fx.Index(_uor(_ushl(ng_u, _XCD_BITS), _uand(pid_u, _XCDS - 1)))
            m_tile = fx.Index(mt_u)
        n0 = n_tile * TN
        m0 = m_tile * TM

        wave_off = rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * WAVE_BYTES))
        wave_ptr = _gep(_lds_ptr(ops_i64), wave_off)

        # DMA (line jj, 8-row group d): lane l -> row d*8 + l//8, 16 B chunk
        # (l%8) ^ (l//8); LDS chunk slot l%8 of that row holds chunk slot^row.
        drow = l // 8
        dchunk = (l % 8) ^ drow
        k_lane = fx.Index(wid * KW + dchunk * _FRAG)
        a_goff = [
            arith.index_cast(T.i32, (fx.Index(m0 + d * 8 + drow) * k + k_lane) * 2)
            for d in range_constexpr(DA)
        ]
        b_goff = [
            arith.index_cast(T.i32, (fx.Index(n0 + d * 8 + drow) * k + k_lane) * 2)
            for d in range_constexpr(DB)
        ]

        if const_expr(ROT):
            ra, rb = lrot
            ph_src = std_arith.AddIOp(
                std_arith.MulIOp(mt_u, _idxc(ra)).result, std_arith.MulIOp(ng_u, _idxc(rb)).result
            ).result
            ph = arith.index_cast(T.i32, fx.Index(_uand(ph_src, J - 1)))

        def line_goff(jj):
            q = std_arith.AndIOp(std_arith.AddIOp(ph, _i32c(jj)).result, _i32c(J - 1)).result
            return std_arith.MulIOp(q, _i32c(_LINE_BYTES)).result

        def issue_line(jj, pre=""):
            sl = jj % R
            lgo = line_goff(jj) if ROT else None
            for d in range_constexpr(DL):
                is_a = d < DA
                dd = d if is_a else d - DA
                lds_off = sl * LB + (0 if is_a else B_OFF) + dd * _GROUP_BYTES
                goff = (a_goff if is_a else b_goff)[dd]
                if const_expr(ROT):
                    imm = 0
                    goff = std_arith.AddIOp(goff, lgo).result
                else:
                    # Keep the M0 base non-negative: the excess goes into the VGPR offset.
                    imm = min(jj * _LINE_BYTES, lds_off)
                    rest = jj * _LINE_BYTES - imm
                    if const_expr(rest != 0):
                        goff = std_arith.AddIOp(goff, _i32c(rest)).result
                _dma(
                    a_rsrc if is_a else b_rsrc,
                    _gep(wave_ptr, lds_off - imm),
                    goff,
                    imm,
                    pre if d == 0 else "",
                )

        for jj in range_constexpr(R):
            issue_line(jj)

        # MFMA fragment reads: lane l needs row l%16 of a 16-row group, K chunk h*4 + l//16.
        lr = l % 16
        g = l // 16
        rr = lr % 8
        sw = [(rr * 8 + ((g + 4 * h) ^ rr)) * 16 for h in range(2)]
        a_ptr = [
            _gep(wave_ptr, arith.index_cast(T.i64, fx.Index((lr // 8) * _GROUP_BYTES + sw[h])))
            for h in range_constexpr(2)
        ]
        if const_expr(TN >= 16):
            b_ptr = [
                _gep(wave_ptr, arith.index_cast(T.i64, fx.Index((lr // 8) * _GROUP_BYTES + sw[h] + B_OFF)))
                for h in range_constexpr(2)
            ]
        else:
            # TN = 8: rows 8..15 of the B fragment duplicate rows 0..7.
            b_ptr = [
                _gep(wave_ptr, arith.index_cast(T.i64, fx.Index(sw[h] + B_OFF))) for h in range_constexpr(2)
            ]
        frag_t = T.vec(_FRAG, T.bf16)
        acc = [arith.constant_vector(0.0, T.vec(4, T.f32)) for _ in range_constexpr(NF)]
        for jj in range_constexpr(J):
            _wait_vmcnt(DL * (min(J, jj + R) - jj - 1))
            rocdl.sched_barrier(0)
            sl_off = (jj % R) * LB
            bfs = []
            afs = []
            for h in range_constexpr(2):
                bfs.append(
                    [
                        llvm.LoadOp(frag_t, _gep(b_ptr[h], sl_off + fn * _FRAG_BYTES), alignment=16).result
                        for fn in range_constexpr(FN)
                    ]
                )
                afs.append(
                    [
                        llvm.LoadOp(frag_t, _gep(a_ptr[h], sl_off + fr * _FRAG_BYTES), alignment=16).result
                        for fr in range_constexpr(FR)
                    ]
                )
            if const_expr(jj + R < J):
                # This line's ds_reads must land before the DMA reuses its slot.
                issue_line(jj + R, pre="s_waitcnt lgkmcnt(0)\n\t")
            for h in range_constexpr(2):
                # B is the MFMA "A" operand: lane l owns row l%16, columns (l//16)*4 + 0..3.
                for fr in range_constexpr(FR):
                    for fn in range_constexpr(FN):
                        f = fr * FN + fn
                        acc[f] = mfma_bf16_16x16x32(bfs[h][fn], afs[h][fr], acc[f])

        # Partials go into each wave's own ring, dead by now.
        def red_ptr(w, fr):
            off = fx.Index(w) * WAVE_BYTES + fr * _WARP * 16 + fx.Index(l) * 16
            return _lds_ptr(ops_i64 + fx.Int64(arith.index_cast(T.i64, off)))

        for f in range_constexpr(NF):
            llvm.StoreOp(_unwrap(acc[f]), red_ptr(wid, f), alignment=16)
        gpu.barrier()
        for f in range_constexpr(NF):
            fr = f // FN
            fn = f % FN
            a_row = fx.Index(m0 + fr * 16 + lr)
            ok = arith.cmpi(arith.CmpIPredicate.eq, fx.Index(wid), fx.Index(f % W))
            if const_expr(TN == 8):
                ok = arith.andi(ok, arith.cmpi(arith.CmpIPredicate.ult, fx.Index(g), fx.Index(TN // 4)))
            ok = arith.andi(ok, arith.cmpi(arith.CmpIPredicate.ult, a_row, fx.Index(m)))
            st_if = scf.IfOp(ok, results_=[], has_else=False)
            with ir.InsertionPoint(st_if.then_block):
                s = llvm.LoadOp(T.vec(4, T.f32), red_ptr(0, f), alignment=16).result
                for w in range_constexpr(1, W):
                    part = llvm.LoadOp(T.vec(4, T.f32), red_ptr(w, f), alignment=16).result
                    s = std_arith.AddFOp(s, part).result
                outv = std_arith.TruncFOp(T.vec(4, T.bf16), s).result
                _buffer_store(outv, c_rsrc, a_row * n + fx.Index(n0 + fn * 16 + g * 4))
                scf.YieldOp([])

    @flyc.jit
    def launch_skw_av(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, m: fx.Int32, stream: fx.Stream):
        skw_av_kernel._func.__name__ = KERNEL_NAME
        skw_av_kernel(C, A, B, m).launch(
            grid=(MT * NB, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        )

    return launch_skw_av


@functools.lru_cache(maxsize=64)
def _compile_skw8(n: int, k: int, W: int):
    """ROWSxROWS output tile per workgroup (m <= ROWS), K split over W waves; each wave holds its
    whole K slice of A and B in LDS and the partials are summed through a separate LDS array."""
    THREADS = _WARP * W
    ROWS = 8  # rows of A (M) and of B (N) per tile
    assert n % ROWS == 0 and k % (W * _LINE) == 0
    NB = n // ROWS
    KW = k // W
    J = KW // _LINE  # DMA instructions per operand per wave
    OPB = ROWS * KW * 2  # bytes per operand per wave
    WAVE_BYTES = 2 * OPB
    KERNEL_NAME = f"fly_skw_bf16_{ROWS}x{ROWS}_W{W}"

    @fx.struct
    class SkwStorage:
        ops: fx.Array[fx.BFloat16, W * WAVE_BYTES // 2, 16]
        red: fx.Array[fx.Float32, W * _WARP * 4, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def skw_kernel(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, m: fx.Int32):
        b_rsrc = _buffer_rsrc(B)
        c_rsrc = _buffer_rsrc(C)
        a_rsrc = _buffer_rsrc(A, m, k * 2)

        lds = fx.SharedAllocator().allocate(SkwStorage)
        ops_i64 = fx.Int64(fx.ptrtoint(lds.ops.peek().ptr))
        red_i64 = fx.Int64(fx.ptrtoint(lds.red.peek().ptr))

        tid = fx.thread_idx.x
        wid = tid // _WARP
        l = tid % _WARP
        n0 = fx.block_idx.x * ROWS

        wave_off = rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * WAVE_BYTES))
        wave_ptr = _gep(_lds_ptr(ops_i64), wave_off)

        # Same swizzled line layout as _compile_skw_av, one 8-row group per line.
        drow = l // 8
        dchunk = (l % 8) ^ drow
        k_lane = fx.Index(wid * KW + dchunk * _FRAG)
        a_goff = arith.index_cast(T.i32, (fx.Index(drow) * k + k_lane) * 2)
        b_goff = arith.index_cast(T.i32, (fx.Index(n0 + drow) * k + k_lane) * 2)
        for j in range_constexpr(J):
            imm = j * _LINE_BYTES
            _dma(a_rsrc, _gep(wave_ptr, j * _GROUP_BYTES - imm), a_goff, imm)
            _dma(b_rsrc, _gep(wave_ptr, OPB + j * _GROUP_BYTES - imm), b_goff, imm)

        rr = (l % 16) % 8
        g = l // 16
        rd_ptr = [
            _gep(wave_ptr, arith.index_cast(T.i64, fx.Index((rr * 8 + ((g + 4 * h) ^ rr)) * 16)))
            for h in range_constexpr(2)
        ]
        frag_t = T.vec(_FRAG, T.bf16)
        acc = arith.constant_vector(0.0, T.vec(4, T.f32))
        for jj in range_constexpr(J):
            _wait_vmcnt(2 * (J - 1 - jj))
            rocdl.sched_barrier(0)
            for h in range_constexpr(2):
                af = llvm.LoadOp(frag_t, _gep(rd_ptr[h], jj * _GROUP_BYTES), alignment=16).result
                bf = llvm.LoadOp(frag_t, _gep(rd_ptr[h], OPB + jj * _GROUP_BYTES), alignment=16).result
                acc = mfma_bf16_16x16x32(bf, af, acc)

        def red_ptr(w):
            off = (fx.Index(w) * _WARP + fx.Index(l)) * 16
            return _lds_ptr(red_i64 + fx.Int64(arith.index_cast(T.i64, off)))

        llvm.StoreOp(_unwrap(acc), red_ptr(wid), alignment=16)
        gpu.barrier()
        lr = l % 16
        a_row = fx.Index(lr)
        ok = arith.cmpi(arith.CmpIPredicate.eq, fx.Index(wid), fx.Index(0))
        ok = arith.andi(ok, arith.cmpi(arith.CmpIPredicate.ult, fx.Index(lr), fx.Index(ROWS)))
        ok = arith.andi(ok, arith.cmpi(arith.CmpIPredicate.ult, fx.Index(g), fx.Index(ROWS // 4)))
        ok = arith.andi(ok, arith.cmpi(arith.CmpIPredicate.ult, a_row, fx.Index(m)))
        st_if = scf.IfOp(ok, results_=[], has_else=False)
        with ir.InsertionPoint(st_if.then_block):
            s = _unwrap(acc)
            for w in range_constexpr(1, W):
                part = llvm.LoadOp(T.vec(4, T.f32), red_ptr(w), alignment=16).result
                s = std_arith.AddFOp(s, part).result
            outv = std_arith.TruncFOp(T.vec(4, T.bf16), s).result
            _buffer_store(outv, c_rsrc, a_row * n + fx.Index(n0 + g * 4))
            scf.YieldOp([])

    @flyc.jit
    def launch_skw(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, m: fx.Int32, stream: fx.Stream):
        skw_kernel._func.__name__ = KERNEL_NAME
        skw_kernel(C, A, B, m).launch(
            grid=(NB, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        )

    return launch_skw


# (W, TM, TN, R, lrot) per m: W waves split K over a TMxTN tile, R-slot LDS ring per wave,
# per-workgroup line-order rotation only where it pays.
def _select_config(m: int):
    if m <= 16:
        return (4, 16, 8, 8, (0, 0))
    if m <= 32:
        return (4, 16, 16, 8, (0, 0))
    if m <= 64:
        return (4, 16, 32, 3, (2, 3))
    if m <= 128:
        return (4, 32, 32, 2, (2, 3))
    return None


@functools.cache
def _launcher(m: int, n: int, k: int):
    if m <= 8:
        return _compile_skw8(n, k, 4), True
    cfg = _select_config(m)
    if cfg is None:
        return None
    W, TM, TN, R, lrot = cfg
    MT = (m + TM - 1) // TM
    return _compile_skw_av(n, k, W, TM, TN, MT, R, lrot), not (MT > 1)


def run(*, a, b, trans_b, bias, out_dtype, out):
    m, k = a.shape
    n = b.shape[0]
    sel = _launcher(m, n, k) if (trans_b and bias is None and n == 2048 and k == 2048) else None
    if sel is None:
        torch.matmul(a, b.t() if trans_b else b, out=out)
        if bias is not None:
            out.add_(bias)
        return
    stream = fx.Stream(torch._C._cuda_getCurrentRawStream(a.device.index))
    exe, preload = sel
    _run_compiled(exe, preload, ptr_arg(out), ptr_arg(a), ptr_arg(b), m, stream)
