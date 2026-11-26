"""BF16 GEMM with FP32 accumulation for A[M, K] @ B[N, K].T at N 384, K 7168, M up to 256: MFMA tiles whose
waves split K and fold FP32 partials in fixed order; at M 256, K is also split across workgroups that publish
launch-tagged partials and fold them in split order. Any other M runs torch.matmul."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, vector
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

WARP = 64
# Largest MUBUF immediate offset that keeps 16 B alignment.
IMM_MAX = 4096 - 16
LDS_BYTES = 160 * 1024
# Past the end of every buffer here; its bit pattern is a float inline constant, so it needs no literal.
OOB_OFFSET = 0x40000000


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
        dyn, const = [off], [-(2**31)]  # GEP's marker for an index taken from the dynamic operands
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, const, T.i8, None).result


@functools.cache
def _build_skw(m, n, k, W, TN, R, TM=16, TME=None, ROT=0, XG=0):
    """W waves split K over one output tile of TME rows (TM, or 8 whose rows MFMA columns 8-15 repeat) and TN
    columns; each wave DMAs its K lines of B and A into an R-slot XOR-swizzled LDS ring. B is the MFMA A operand.
    A rows at or past m and B rows past TN read zero; ring bytes no DMA fills feed only MFMA columns that are
    not stored."""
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
    assert TN in (2, 4, 8, 16) and k % (W * LINE) == 0 and n % TN == 0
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
    DB = (TN + 7) // 8
    DL = DA_EFF + DB
    LB = A_BYTES + DB * DMA_BYTES
    WAVE_BYTES = R * LB
    assert FR * WARP * 16 <= WAVE_BYTES
    assert W * WAVE_BYTES <= LDS_BYTES
    assert DL * (R - 1) <= 63 and R <= J  # vmcnt counts to 63
    GRID = MT * NB
    if XG:
        GN = 8 // XG
        NBX = NB // GN
        MTX = MT // XG
        assert GRID % 8 == 0 and MT % XG == 0 and NB % GN == 0 and MTX * NBX * 8 == GRID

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
        if const_expr(XG != 0):
            # XCD = pid % 8 owns an (MT / XG) x (NB / (8 / XG)) block of tiles, so it reads a share of A and B.
            xcd = pid % 8
            loc = pid // 8
            n_tile = (xcd % GN) * NBX + loc % NBX
            m0 = ((xcd // GN) * MTX + loc // NBX) * TME
        elif const_expr(MT == 1):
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
        b_goff = []
        for d in range_constexpr(DB):
            b_in = fx.Int32((fx.Index(n0 + d * 8 + drow) * k + k_lane) * 2)
            if const_expr(d * 8 + 8 > TN):
                b_in = (fx.Index(d * 8 + drow) < TN).select(b_in, fx.Int32(OOB_OFFSET))
            b_goff.append(b_in)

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
        b_hi = (lr // 8) * DMA_BYTES if DB == 2 else 0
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
                ok = ok & (fx.Index(g) < (TN + 3) // 4)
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
                if const_expr(TN == 2):
                    outi = vector.extract(as_ir_value(outi), static_position=[0], dynamic_position=[])
                off = arith.index_cast(T.i32, (a_row * n + fx.Index(n0 + g * 4)) * 2)
                rocdl.raw_ptr_buffer_store(
                    as_ir_value(outi), as_ir_value(c_rsrc), as_ir_value(off), arith.constant(0, type=T.i32)
                )

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        skw_kernel(A, B, C).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


LINE_BYTES = 128
DMA_BYTES_SK = WARP * 16
# SC0 | SC1, system coherent: the folding wave sees every split's partials.
CPOL_SYS = 1 | 16
# Buffer descriptor word 3: raw 32-bit data format.
RSRC_FLAGS = (7 << 12) | (4 << 15)
# Element offset past every buffer here, small enough that its byte offset fits in 32 bits.
OOB_ELEM = 0x10000000
# Odd multipliers of the launch tag (signed i64).
TAG_H1 = 0x9E3779B97F4A7C15 - (1 << 64)
TAG_H2 = 0x632BE59BD9B4E019


def _i32c(value):
    return std_arith.ConstantOp(T.i32, ir.IntegerAttr.get(T.i32, value)).result


def _i64c(value):
    return std_arith.ConstantOp(T.i64, ir.IntegerAttr.get(T.i64, value)).result


def _to_i32(value):
    value = as_ir_value(value)
    return value if value.type == T.i32 else std_arith.IndexCastOp(T.i32, value).result


def _make_rsrc(ptr, num_records):
    base = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<0>"), as_ir_value(fx.Int64(fx.ptrtoint(ptr)))).result
    stride = std_arith.ConstantOp(T.i16, ir.IntegerAttr.get(T.i16, 0)).result
    return rocdl_d.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"), base, stride, _i64c(num_records), _i32c(RSRC_FLAGS)
    ).result


def _aux(cpol):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), cpol) if cpol else None


def _bload(rsrc, offset, vec_width, dtype, cpol=0):
    offset = std_arith.MulIOp(_to_i32(offset), _i32c(dtype.width // 8)).result
    return rocdl_d.RawPtrBufferLoadOp(
        ir.VectorType.get([vec_width], dtype), rsrc, offset, _i32c(0), aux=_aux(cpol)
    ).result


def _bstore(data, rsrc, offset, cpol=0):
    data = as_ir_value(data)
    offset = std_arith.MulIOp(_to_i32(offset), _i32c(data.type.element_type.width // 8)).result
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, offset, _i32c(0), aux=_aux(cpol))


@functools.cache
def _sk_tail(mode, ws_rsrc, c_rsrc, tile, S, NFRAG, lane, s_idx, sums, frags, NPW, NF, lr, g, m0, n0, n):
    """From the waves' summed partials on: publish the tagged slots, read the partners', fold (check arms by
    ``mode``: "full", "nowait", "nopeer", "nostore"); outside the kernel body so the modes are plain Python."""
    # The launch's tag, dispatch id * H1 + queue address * H2 (both odd): it changes with either input alone,
    # and one queue repeats it only after 2^64 dispatches.
    did = llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
    qp = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
    qpi = llvm.PtrToIntOp(T.i64, qp).result
    tag = std_arith.AddIOp(
        std_arith.MulIOp(did, _i64c(TAG_H1)).result, std_arith.MulIOp(qpi, _i64c(TAG_H2)).result
    ).result
    tag_lo = std_arith.TruncIOp(T.i32, tag).result
    tag_hi = std_arith.TruncIOp(T.i32, std_arith.ShRUIOp(tag, _i64c(32)).result).result

    # Slot (tile, split, fragment, half, lane): 16 B holding two partial sums and the 64-bit launch tag,
    # written by one store. A matching tag means the sums beside it are this launch's only if no load sees
    # a 16 B store half written, which the ISA does not promise; the stress tests found no such case.
    def slot_off(sp, f, half):
        return ((fx.Index(tile * S + sp) * NFRAG + f) * 2 + half) * (WARP * 4) + fx.Index(lane) * 4

    def ext(v, e):
        return vector.extract(as_ir_value(v), static_position=[e], dynamic_position=[])

    if mode != "nostore":
        for i in range_constexpr(NPW):
            si = vector.bitcast(T.vec(4, T.i32), as_ir_value(sums[i]))
            for half in range_constexpr(2):
                wv = vector.FromElementsOp(
                    T.vec(4, T.i32), [ext(si, 2 * half), ext(si, 2 * half + 1), tag_lo, tag_hi]
                ).result
                _bstore(wv, ws_rsrc, slot_off(s_idx, frags[i], half), cpol=CPOL_SYS)
        if mode != "nowait":  # check arm "nowait": the slot loads issued without waiting for the slot stores
            fx.rocdl.s_waitcnt(vmcnt=0)
    if mode in ("nopeer", "nostore"):
        # check arms (wrong output by design): split 0 writes its own sum, no partner slot is read
        for i in range_constexpr(NPW):
            f = frags[i]
            outv = std_arith.TruncFOp(T.vec(4, T.bf16), as_ir_value(sums[i])).result
            a_row = fx.Index(m0) + (f // NF) * 16 + fx.Index(lr)
            col = fx.Index(n0) + (f % NF) * 16 + fx.Index(g) * 4
            coff = std_arith.SelectOp(
                as_ir_value(fx.Index(s_idx) == 0), as_ir_value(a_row * n + col), as_ir_value(fx.Index(OOB_ELEM))
            ).result
            _bstore(outv, c_rsrc, coff)
        return
    # Every split reads all splits' slots (its own from registers); a lane whose S tags all match
    # writes its outputs, summed in split order, so whichever splits write, the bytes are the same.
    mine = [fx.Index(s_idx) == sp for sp in range(S)]

    def load_slot(sp, i, half):
        off = mine[sp].select(fx.Index(OOB_ELEM), slot_off(sp, frags[i], half))
        return _bload(ws_rsrc, off, 4, T.i32, cpol=CPOL_SYS)

    def tag_ok(v, sp):
        e_lo = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, ext(v, 2), tag_lo).result
        e_hi = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, ext(v, 3), tag_hi).result
        return std_arith.OrIOp(as_ir_value(mine[sp]), std_arith.AndIOp(e_lo, e_hi).result).result

    loaded = []
    for i in range_constexpr(NPW):
        row = []
        for sp in range_constexpr(S):
            row.append([load_slot(sp, i, half) for half in range_constexpr(2)])
        loaded.append(row)
    ok = None
    for i in range_constexpr(NPW):
        for sp in range_constexpr(S):
            for half in range_constexpr(2):
                e = tag_ok(loaded[i][sp][half], sp)
                ok = e if ok is None else std_arith.AndIOp(ok, e).result
    for i in range_constexpr(NPW):
        f = frags[i]
        sm = None
        for sp in range_constexpr(S):
            v = loaded[i][sp]
            pv = vector.FromElementsOp(
                T.vec(4, T.i32), [ext(v[0], 0), ext(v[0], 1), ext(v[1], 0), ext(v[1], 1)]
            ).result
            pf = vector.bitcast(T.vec(4, T.f32), pv)
            pf = std_arith.SelectOp(as_ir_value(mine[sp]), as_ir_value(sums[i]), pf).result
            sm = pf if sm is None else std_arith.AddFOp(sm, pf).result
        outv = std_arith.TruncFOp(T.vec(4, T.bf16), as_ir_value(sm)).result
        a_row = fx.Index(m0) + (f // NF) * 16 + fx.Index(lr)
        col = fx.Index(n0) + (f % NF) * 16 + fx.Index(g) * 4
        coff = std_arith.SelectOp(
            ok, as_ir_value(a_row * n + col), as_ir_value(fx.Index(OOB_ELEM))
        ).result
        _bstore(outv, c_rsrc, coff)


def _build_sk(m, n, k, W, TM, TN, S, R, ROT, XG, MT, mode="full"):
    """Split-K over workgroups: workgroup (tile, s) sums its W waves' partials over K slice s and stores
    them into per-call workspace slots that each carry this launch's tag; every lane then reads the other
    splits' slots and, where every tag matches, writes the split-ordered sum. No workgroup waits, the split
    stored last sees every tag, and duplicate writers write identical bytes. Each workgroup starts its K walk
    at line pid * ROT; XCD pid % 8 owns an (MT / XG) x (NB * XG / 8) block of tiles with all their splits. The
    MT M-tiles may cover more than m rows: rows at or past m read zero and are not stored."""
    THREADS = WARP * W
    FR = TM // 16
    NF = TN // 16
    assert TM % 16 == 0 and TN % 16 == 0 and S > 1
    assert n % TN == 0 and k % (S * W * LINE_BYTES // 2) == 0
    NB = n // TN
    assert m <= MT * TM
    NT = MT * NB
    assert NT % 8 == 0
    assert ROT > 0 and 8 % XG == 0 and MT % XG == 0 and (NB * XG) % 8 == 0
    KS = k // S
    KW = KS // W
    J = KW // 64
    DA, DB = TM // 8, TN // 8
    DL = DA + DB
    LB = (TM + TN) * LINE_BYTES
    B_OFF = TM * LINE_BYTES
    WAVE_BYTES = R * LB
    NFRAG = FR * NF
    assert NFRAG * WARP * 16 <= WAVE_BYTES
    assert W * WAVE_BYTES <= LDS_BYTES
    assert NFRAG % W == 0
    assert DL * (R - 1) <= 63 and R <= J  # vmcnt counts to 63
    # Two 16 B tagged slots per lane and fragment.
    WS_BYTES = NT * S * NFRAG * 2 * WARP * 16
    GRID = NT * S

    @fx.struct
    class SkStorage:
        ops: fx.Array[fx.BFloat16, W * WAVE_BYTES // 2, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def sk_kernel(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, WS: fx.Pointer):
        a_rsrc = _make_rsrc(A, m * k * 2)
        b_rsrc = _make_rsrc(B, n * k * 2)
        c_rsrc = _make_rsrc(C, m * n * 2)
        ws_rsrc = _make_rsrc(WS, WS_BYTES)

        lds = fx.SharedAllocator().allocate(SkStorage)
        lds_base = fx.to_llvm_ptr(lds.ops.peek().ptr)

        tid = fx.thread_idx.x
        wid = tid // WARP
        lane = tid % WARP
        pid = fx.block_idx.x
        # The S splits of one tile are 8 ids apart, so they share an XCD (dispatch is pid % 8).
        grp = pid // 8
        s_idx = grp % S
        xcd = pid % 8
        l = grp // S
        m_tile = (xcd % XG) * (MT // XG) + l % (MT // XG)
        n_tile = (xcd // XG) * (NB * XG // 8) + l // (MT // XG)
        tile = n_tile * MT + m_tile
        n0 = n_tile * TN
        m0 = m_tile * TM

        wave_off = rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * WAVE_BYTES))
        wave_ptr = _gep(lds_base, wave_off)

        drow = lane // 8
        dchunk = (lane % 8) ^ drow
        k_lane = fx.Index(s_idx * KS + wid * KW + dchunk * 8)
        a_goff = [fx.Int32((fx.Index(m0 + d * 8 + drow) * k + k_lane) * 2) for d in range_constexpr(DA)]
        b_goff = [fx.Int32((fx.Index(n0 + d * 8 + drow) * k + k_lane) * 2) for d in range_constexpr(DB)]

        def dma(rsrc, lds_ptr, goff, pre, soff):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, as_ir_value(goff), as_ir_value(rsrc), as_ir_value(soff)],
                f"{pre}s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen offset:0 sc0 lds",
                "s,v,s,s",
                has_side_effects=True,
            )

        rot = fx.Int32((fx.Index(pid) * ROT) % J)

        def issue_line(jj, pre=""):
            sl = jj % R
            line = rot + jj
            soff = (line >= J).select(line - J, line) * LINE_BYTES
            for d in range_constexpr(DL):
                is_a = d < DA
                dd = d if is_a else d - DA
                lds_off = sl * LB + (0 if is_a else B_OFF) + dd * DMA_BYTES_SK
                goff = (a_goff if is_a else b_goff)[dd]
                rsrc = a_rsrc if is_a else b_rsrc
                d_pre = pre if d == 0 else ""
                dma(rsrc, _gep(wave_ptr, static_byte_offset=lds_off), goff, d_pre, soff)

        for jj in range_constexpr(R):
            issue_line(jj)

        lr = lane % 16
        g = lane // 16
        rr = lr % 8
        sw = [(rr * 8 + ((g + 4 * h) ^ rr)) * 16 for h in range(2)]
        a_ptr = [
            _gep(wave_ptr, arith.index_cast(T.i64, fx.Index((lr // 8) * DMA_BYTES_SK + sw[h])))
            for h in range_constexpr(2)
        ]
        b_ptr = [
            _gep(wave_ptr, arith.index_cast(T.i64, fx.Index((lr // 8) * DMA_BYTES_SK + sw[h] + B_OFF)))
            for h in range_constexpr(2)
        ]
        frag_t = T.vec(8, T.bf16)
        FRAG_B = 16 * LINE_BYTES
        acc = [arith.constant_vector(0.0, T.vec(4, T.f32)) for _ in range_constexpr(NFRAG)]
        for jj in range_constexpr(J):
            fx.rocdl.s_waitcnt(vmcnt=DL * (min(J, jj + R) - jj - 1))
            rocdl.sched_barrier(0)
            sl_off = (jj % R) * LB
            bfs = []
            afs = []
            for h in range_constexpr(2):
                bfs.append(
                    [
                        llvm.LoadOp(
                            frag_t, _gep(b_ptr[h], static_byte_offset=sl_off + nf * FRAG_B), alignment=16
                        ).result
                        for nf in range_constexpr(NF)
                    ]
                )
                afs.append(
                    [
                        llvm.LoadOp(
                            frag_t, _gep(a_ptr[h], static_byte_offset=sl_off + fr * FRAG_B), alignment=16
                        ).result
                        for fr in range_constexpr(FR)
                    ]
                )
            if const_expr(jj + R < J):
                issue_line(jj + R, pre="s_waitcnt lgkmcnt(0)\n\t")
            for h in range_constexpr(2):
                for fr in range_constexpr(FR):
                    for nf in range_constexpr(NF):
                        acc[fr * NF + nf] = rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [bfs[h][nf], afs[h][fr], as_ir_value(acc[fr * NF + nf]), 0, 0, 0]
                        )

        def red_ptr(w, f):
            return _gep(lds_base, fx.Index(w) * WAVE_BYTES + f * WARP * 16 + fx.Index(lane) * 16)

        for f in range_constexpr(NFRAG):
            llvm.StoreOp(as_ir_value(acc[f]), red_ptr(wid, f), alignment=16)
        gpu.barrier()

        NPW = NFRAG // W
        frags = [fx.Index(wid) + i * W for i in range_constexpr(NPW)]

        parts = [
            [llvm.LoadOp(T.vec(4, T.f32), red_ptr(w, f), alignment=16).result for w in range_constexpr(W)]
            for f in frags
        ]
        sums = []
        for i in range_constexpr(NPW):
            sm = parts[i][0]
            for w in range_constexpr(1, W):
                sm = std_arith.AddFOp(sm, parts[i][w]).result
            sums.append(sm)

        _sk_tail(mode, ws_rsrc, c_rsrc, tile, S, NFRAG, lane, s_idx, tuple(sums), tuple(frags), NPW, NF, lr, g, m0, n0, n)

    @flyc.jit
    def launch(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, WS: fx.Pointer, stream: fx.Stream):
        sk_kernel(C, A, B, WS).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch, WS_BYTES


def _ptr_arg(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr())


# (W, TM, TN, S, R, ROT, XG, MT) per M: split K S ways across workgroups and fold in split order; XG splits the 8
# XCDs XG ways along M and 8 / XG ways along N; m 168-224 run m 256's grid of 8 M-tiles.
_SK_CONFIG = {m: (4, 32, 64, 4, 2, 5, 4, 8) for m in (168, 182, 196, 210, 224, 256)}

# (W, TN, R, TM, TME, ROT, XG) per M: tiles narrow enough at N=384 for 120-240 workgroups, one round; XG splits
# the 8 XCDs XG ways along M and 8 / XG ways along N, where the tile counts allow it.
_SKW_CONFIG = {
    7: (4, 2, 8),
    14: (4, 4, 6, 16, 8, 1),
    21: (4, 8, 6, 16, 8, 1),
    28: (4, 8, 6, 16, 8, 1),
    35: (4, 8, 6, 16, 8, 1),
    42: (4, 16, 6, 16, 8, 1, 2),
    49: (4, 16, 6, 16, 8, 1),
    56: (4, 16, 6, 16, 8, 1),
    70: (4, 16, 6, 16, 8, 1),
    84: (4, 16, 4, 16, None, 27, 2),
    98: (4, 16, 4, 16, None, 27),
    112: (4, 16, 4, 16, None, 27),
    126: (4, 16, 4, 16, None, 27, 2),
    140: (4, 16, 4, 16, None, 27),
    154: (4, 16, 4, 16, None, 27),
}


# Preload kernel arguments into user SGPRs; run passes static-layout tensors so the
# arguments are bare pointers and all of them are preloaded.
_COMPILE_HINTS = {"llvm_options": {"amdgpu-kernarg-preload-count": 16}}


@functools.cache
def _sk_launcher(m, n, k):
    launch, ws_bytes = _build_sk(m, n, k, *_SK_CONFIG[m])
    return flyc.compile[_COMPILE_HINTS](launch), ws_bytes


@functools.cache
def _launcher(m, n, k):
    return flyc.compile[_COMPILE_HINTS](_build_skw(m, n, k, *_SKW_CONFIG[m]))


def run(*, a, b, trans_b, bias, out_dtype, out):
    m, k = a.shape
    n = b.shape[0]
    if (
        trans_b
        and bias is None
        and (m in _SKW_CONFIG or m in _SK_CONFIG)
        and n == 384
        and k == 7168
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and a.is_contiguous()
        and b.is_contiguous()
        and out.is_contiguous()
    ):
        if m in _SK_CONFIG:
            launch, ws_bytes = _sk_launcher(m, n, k)
            ws = torch.empty(ws_bytes, dtype=torch.uint8, device=a.device)
            launch(
                _ptr_arg(out),
                _ptr_arg(a),
                _ptr_arg(b),
                _ptr_arg(ws),
                fx.Stream(torch.cuda.current_stream(a.device)),
            )
            return
        # Static-layout arguments lower to bare pointers, so every operand pointer is preloaded into SGPRs.
        _launcher(m, n, k)(
            flyc.from_torch_tensor(a, assumed_align=16),
            flyc.from_torch_tensor(b, assumed_align=16),
            flyc.from_torch_tensor(out, assumed_align=16),
            stream=fx.Stream(torch.cuda.current_stream(a.device)),
        )
        return
    torch.matmul(a, b.t() if trans_b else b, out=out)


def make_run(m, kind, cfg, mode="full", ws_fill=None):
    """Check arm: ``run`` for one m. kind "split": cfg = (W, TM, TN, S, R, ROT, XG, MT) for _build_sk (tagged
    per-element slots, fold ``mode``); kind "whole": cfg = (W, TN, R, TM, TME, ROT, XG) for _build_skw."""
    n, k = 384, 7168
    if kind == "split":
        launch, ws_bytes = _build_sk(m, n, k, *cfg, mode=mode)
        launch = flyc.compile[_COMPILE_HINTS](launch)

        def run(*, a, b, trans_b, bias, out_dtype, out):
            ws = torch.empty(ws_bytes, dtype=torch.uint8, device=a.device)
            if ws_fill is not None:  # correctness runs only: 0xFF = NaN partials and a tag no launch has
                ws.fill_(ws_fill)
            launch(_ptr_arg(out), _ptr_arg(a), _ptr_arg(b), _ptr_arg(ws), fx.Stream(torch.cuda.current_stream(a.device)))

        return run
    launch = flyc.compile[_COMPILE_HINTS](_build_skw(m, n, k, *cfg))

    def run(*, a, b, trans_b, bias, out_dtype, out):
        launch(
            flyc.from_torch_tensor(a, assumed_align=16),
            flyc.from_torch_tensor(b, assumed_align=16),
            flyc.from_torch_tensor(out, assumed_align=16),
            stream=fx.Stream(torch.cuda.current_stream(a.device)),
        )

    return run
