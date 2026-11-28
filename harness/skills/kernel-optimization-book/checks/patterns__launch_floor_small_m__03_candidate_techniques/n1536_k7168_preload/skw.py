"""Small-m bf16 GEMM out = a @ b.T at n = 1536, k = 7168 with m read at run time.

A workgroup owns a TM x TN output tile and a 1/S slice of K; its W waves split that slice again (contiguous slices or
interleaved K lines), each streaming lines of A and B through a private XOR-swizzled LDS ring (buffer_load ... lds DMA,
no s_barrier in the K loop) into MFMA 16x16x32 bf16 with fp32 accumulation. The waves' partials meet in LDS and are
added in wave order. With S = 1 the sum is rounded once to bf16 and stored. With S > 1 the splits fold in the same
launch without waiting for each other, on scratch tagged with this launch's 64-bit tag (dispatch id and queue
pointer): either each workgroup stores its fp32 plane and each wave then tags its slot, and a wave that finds all S
tags adds the planes in split order; or each lane stores its partials beside the tag and, after its stores land, adds
every split's partials in split order wherever all tags match. Every folder writes the same bits. A rows at or past m
read zero through the m-row descriptor; C rows there are dropped.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, scf
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl._mlir.dialects import vector as _vector
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

N_FIXED = 1536
K_FIXED = 7168
WARP = 64
BF16_BYTES = 2
FRAG = 8  # bf16 per MFMA operand, one 16 B LDS chunk
LINE = 64  # bf16 per cache line
LINE_BYTES = LINE * BF16_BYTES
GROUP_BYTES = 8 * LINE_BYTES  # one DMA instruction: 8 rows of one line
LDS_BYTES = 160 * 1024
LDS_ADDR_SPACE = 3
MAX_IMM = ((1 << 12) - 1) // LINE_BYTES * LINE_BYTES  # largest 12-bit MUBUF offset in whole lines
RSRC_FLAGS = (7 << 12) | (4 << 15)  # buffer descriptor word 3: raw 32-bit data format
CPOL_SYS = 1 | 16  # sc0 | sc1: the folding wave sees every split's partials
MAX_S = 8


def _i32c(value):
    return std_arith.ConstantOp(T.i32, ir.IntegerAttr.get(T.i32, value)).result


def _i64c(value):
    return std_arith.ConstantOp(T.i64, ir.IntegerAttr.get(T.i64, value)).result


def _to_i32(value):
    value = as_ir_value(value)
    return value if value.type == T.i32 else std_arith.IndexCastOp(T.i32, value).result


def _v_extract(vec, idx):
    return _vector.ExtractOp(as_ir_value(vec), static_position=[idx], dynamic_position=[]).result


def _llvm_ptr(value, address_space):
    return llvm.IntToPtrOp(ir.Type.parse(f"!llvm.ptr<{address_space}>"), as_ir_value(value)).result


def _gep(base_ptr, byte_offset=None, static_byte_offset=0):
    if byte_offset is None:
        dyn, const = [], [static_byte_offset]
    else:
        dyn, const = [as_ir_value(byte_offset)], [-(2**31)]  # GEP dynamic-index marker
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, const, T.i8, None).result


def _make_rsrc(ptr, num_records=None):
    """Buffer descriptor over ``ptr``: loads past ``num_records`` bytes read zero, stores there are dropped."""
    base = _llvm_ptr(fx.Int64(fx.ptrtoint(ptr)), 0)
    stride = std_arith.ConstantOp(T.i16, ir.IntegerAttr.get(T.i16, 0)).result
    records = _i64c(0xFFFFFFFF) if num_records is None else num_records
    return rocdl_d.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"), base, stride, records, _i32c(RSRC_FLAGS)
    ).result


def _aux(cpol):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), cpol) if cpol else None


def _buffer_load(rsrc, offset, vec_width, dtype, cpol=0):
    offset = std_arith.MulIOp(_to_i32(offset), _i32c(dtype.width // 8)).result
    result_type = ir.VectorType.get([vec_width], dtype)
    return rocdl_d.RawPtrBufferLoadOp(result_type, rsrc, offset, _i32c(0), aux=_aux(cpol)).result


def _buffer_store(data, rsrc, offset, cpol=0):
    data = as_ir_value(data)
    offset = std_arith.MulIOp(_to_i32(offset), _i32c(data.type.element_type.width // 8)).result
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, offset, _i32c(0), aux=_aux(cpol))


def _guarded(cond, fn, *args):
    if_ = scf.IfOp(cond, results_=[], has_else=False)
    with ir.InsertionPoint(if_.then_block):
        fn(*args)
        scf.YieldOp([])


def _ptr_arg(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr())


def _red_ptr(lds_i64, wave_bytes, w, f, l):
    off = fx.Index(w) * wave_bytes + f * WARP * 16 + fx.Index(l) * 16
    return _llvm_ptr(lds_i64 + fx.Int64(arith.index_cast(T.i64, off)), LDS_ADDR_SPACE)


def _wave_partials(lds_i64, wid, l, a_rsrc, b_rsrc, m0, n0, k0, KW, k, TM, TN, R, J, wave_bytes, b_pol, BF, TL, IW):
    """Store wave ``wid``'s fp32 partials of a TM x TN tile over J lines of K into its LDS ring; line jj is DMA'd
    into ring slot jj % R, and line jj + R once jj's fragments are read. b_pol: B's DMA cache policy; BF: B's groups
    of a line issue before A's."""
    # TL: A rows loaded (a multiple of 8, at most TM); MFMA rows past TL read other bytes of the ring and are never
    # stored (the class's m stays within TL)
    FR, NF = TM // 16, max(1, TN // 16)
    DA, DB = TL // 8, TN // 8
    DL = DA + DB
    LB = (TL + TN) * LINE_BYTES
    B_OFF = TL * LINE_BYTES
    wave_off = rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * wave_bytes))
    wave_ptr = _gep(_llvm_ptr(lds_i64, LDS_ADDR_SPACE), wave_off)

    # DMA of 8-row group d: lane l loads row d*8 + l//8, 16 B chunk (l%8) ^ (l//8) of the line
    drow = l // 8
    dchunk = (l % 8) ^ drow
    # IW > 0: the IW waves interleave their lines (wave w walks lines w, w + IW, ...), so a workgroup's waves have
    # adjacent lines of each row in flight together; IW = 0: wave w walks its own contiguous KW of K
    LSTEP = LINE_BYTES * (IW if IW else 1)
    k_lane = fx.Index(k0 + wid * (LINE if IW else KW) + dchunk * FRAG)
    a_goff = [
        arith.index_cast(T.i32, (fx.Index(m0 + d * 8 + drow) * k + k_lane) * BF16_BYTES)
        for d in range_constexpr(DA)
    ]
    b_goff = [
        arith.index_cast(T.i32, (fx.Index(n0 + d * 8 + drow) * k + k_lane) * BF16_BYTES)
        for d in range_constexpr(DB)
    ]

    def issue_line(jj, pre=""):
        # the immediate offset is added to both the global and the LDS address, so it is capped by the LDS offset
        sl = jj % R
        for d0 in range_constexpr(DL):
            # BF: B's groups issue before A's
            d = (d0 + DA) % DL if BF else d0
            is_a = d < DA
            dd = d if is_a else d - DA
            lds_off = sl * LB + (0 if is_a else B_OFF) + dd * GROUP_BYTES
            goff = (a_goff if is_a else b_goff)[dd]
            pol = "sc0" if is_a else b_pol
            imm = min(jj * LSTEP, lds_off, MAX_IMM)
            rest = jj * LSTEP - imm
            if rest != 0:
                goff = std_arith.AddIOp(goff, _i32c(rest)).result
            llvm.InlineAsmOp(
                None,
                [
                    _gep(wave_ptr, static_byte_offset=lds_off - imm),
                    goff,
                    a_rsrc if is_a else b_rsrc,
                ],
                f"{pre if d0 == 0 else ''}s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen offset:{imm} {pol} lds",
                "s,v,s",
                has_side_effects=True,
            )

    for jj in range_constexpr(R):
        issue_line(jj)

    # MFMA operand reads: lane l needs row l%16 of a 16-row group, K chunk h*4 + l//16 of the line
    lr = l % 16
    g = l // 16
    rr = lr % 8
    sw = [(rr * 8 + ((g + 4 * h) ^ rr)) * 16 for h in range(2)]

    def lds_at(off):
        return _gep(wave_ptr, arith.index_cast(T.i64, fx.Index(off)))

    a_ptr = [lds_at((lr // 8) * GROUP_BYTES + sw[h]) for h in range_constexpr(2)]
    if TN == 8:
        # the B operand's rows 8..15 repeat rows 0..7
        b_ptr = [lds_at(sw[h] + B_OFF) for h in range_constexpr(2)]
    else:
        b_ptr = [lds_at((lr // 8) * GROUP_BYTES + sw[h] + B_OFF) for h in range_constexpr(2)]
    frag_t = T.vec(FRAG, T.bf16)
    frag_bytes = 16 * LINE_BYTES
    acc = [arith.constant_vector(0.0, T.vec(4, T.f32)) for _ in range_constexpr(FR * NF)]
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
                        frag_t, _gep(b_ptr[h], static_byte_offset=sl_off + nf * frag_bytes), alignment=16
                    ).result
                    for nf in range_constexpr(NF)
                ]
            )
            afs.append(
                [
                    llvm.LoadOp(
                        frag_t, _gep(a_ptr[h], static_byte_offset=sl_off + fr * frag_bytes), alignment=16
                    ).result
                    for fr in range_constexpr(FR)
                ]
            )
        if jj + R < J:
            # this line's ds_reads must land before the DMA reusing its slot is issued
            issue_line(jj + R, pre="s_waitcnt lgkmcnt(0)\n\t")
        for h in range_constexpr(2):
            # B is the MFMA "A" operand: lane l owns output row l%16 and columns (l//16)*4 + 0..3
            for fr in range_constexpr(FR):
                for nf in range_constexpr(NF):
                    acc[fr * NF + nf] = rocdl.mfma_f32_16x16x32_bf16(
                        T.vec(4, T.f32), [bfs[h][nf], afs[h][fr], acc[fr * NF + nf], 0, 0, 0]
                    )

    for f in range_constexpr(FR * NF):
        llvm.StoreOp(as_ir_value(acc[f]), _red_ptr(lds_i64, wave_bytes, wid, f, l), alignment=16)
    gpu.barrier()


def _geometry(TM, TN, W, S, R, TL):
    FR = TM // 16
    assert TL % 8 == 0 and 8 <= TL <= TM
    NF = max(1, TN // 16)
    assert TM % 16 == 0 and (TN == 8 or TN % 16 == 0)
    NB = N_FIXED // TN
    assert NB * TN == N_FIXED and NB % 8 == 0
    KS = K_FIXED // S
    KW = KS // W
    J = KW // LINE
    assert J * LINE * W * S == K_FIXED and 1 <= S <= MAX_S
    R = min(R, J)
    DL = TL // 8 + TN // 8
    assert DL * (R - 1) <= 63
    WAVE_BYTES = R * (TL + TN) * LINE_BYTES
    NFRAG = FR * NF
    assert NFRAG * WARP * 16 <= WAVE_BYTES
    assert W * WAVE_BYTES <= LDS_BYTES
    return FR, NF, NB, KS, KW, J, R, WAVE_BYTES, NFRAG


@functools.cache
def _compile(TM, TN, W, S, R, MT, NT, FM, BF, TL, IL, XM):
    """The launcher of one tile class and its workspace bytes: MT row tiles of TM rows (TL of them loaded: m up to
    MT * TL), TN columns, W waves, K split S ways across workgroups, R ring slots per wave. NT: B streams with nt.
    FM 1: the fold's tag sits beside every partial (two 16 B slots per lane and fragment: two fp32 sums and the tag),
    so a split stores, waits for its stores and reads every split's slots in one round. BF: B's DMA groups issue
    before A's. IL: the waves interleave their K lines. XM: XCD x runs split x % S of a block of N tiles (else the
    S splits and MT row tiles of one N tile share an XCD)."""
    n, k = N_FIXED, K_FIXED
    assert TL == TM or MT == 1
    FR, NF, NB, KS, KW, J, R, WAVE_BYTES, NFRAG = _geometry(TM, TN, W, S, R, TL)
    THREADS = WARP * W
    NPW = (NFRAG + W - 1) // W  # fragments per wave in the fold
    SLOT_WORDS = 2 * MAX_S  # i32 per (tile, wave) slot group: one 64-bit tag per split
    TILE_F32 = NFRAG * WARP * 4  # f32 per plane
    SLOT_BASE = MT * NB * S * TILE_F32 * 4 if S > 1 else 0
    WS_BYTES = SLOT_BASE + MT * NB * W * SLOT_WORDS * 4 if S > 1 else 0
    if FM:
        WS_BYTES = MT * NB * S * NFRAG * WARP * 32 if S > 1 else 0
    G_COLS = TN // 4 if TN == 8 else 4  # lane groups holding real columns
    KERNEL_NAME = f"fly_skw1536_{TM}x{TN}_W{W}_S{S}_R{R}_MT{MT}_N{NT}_F{FM}_B{BF}_L{TL}_I{IL}_X{XM}"
    assert not XM or (8 % S == 0 and (NB * S) % 8 == 0)

    @fx.struct
    class SkwStorage:
        ops: fx.Array[fx.BFloat16, W * WAVE_BYTES // BF16_BYTES, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def skw_kernel(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, WS: fx.Pointer, m: fx.Int32):
        b_rsrc = _make_rsrc(B)
        m_i64 = std_arith.ExtUIOp(T.i64, as_ir_value(m)).result
        a_rsrc = _make_rsrc(A, std_arith.MulIOp(m_i64, _i64c(k * BF16_BYTES)).result)

        lds = fx.SharedAllocator().allocate(SkwStorage)
        ops_i64 = fx.Int64(fx.ptrtoint(lds.ops.peek().ptr))

        tid = fx.thread_idx.x
        wid = tid // WARP
        l = tid % WARP
        pid = fx.block_idx.x
        # dispatch puts workgroup pid on XCD pid % 8
        if const_expr(XM):
            # XM: XCD x (pid % 8) runs split x % S of a block of N tiles, so its workgroups share one K slice of A
            xcd = pid % 8
            q = pid // 8
            s_idx = xcd % S
            m_tile = q % MT
            n_tile = (xcd // S) * (NB * S // 8) + q // MT
        else:
            grp = pid // 8
            s_idx = grp % S
            rest = grp // S
            m_tile = rest % MT
            n_tile = (rest // MT) * 8 + pid % 8
        tile = n_tile * MT + m_tile
        n0 = n_tile * TN
        m0 = m_tile * TM
        _wave_partials(
            ops_i64, wid, l, a_rsrc, b_rsrc, m0, n0, s_idx * KS, KW, k, TM, TN, R, J, WAVE_BYTES,
            b_pol="sc0 nt" if NT else "sc0", BF=BF, TL=TL, IW=W if IL else 0,
        )

        # C rows at or past m fall outside the m-row descriptor, so those stores are dropped
        c_rsrc = _make_rsrc(C, std_arith.MulIOp(m_i64, _i64c(n * BF16_BYTES)).result)
        lr = l % 16
        g = l // 16
        frags = [fx.Index(wid) + i * W for i in range_constexpr(NPW)]

        def frag_ok(i):
            # None: every wave's fragment index is in range
            return None if NFRAG % W == 0 else arith.cmpi(arith.CmpIPredicate.ult, frags[i], fx.Index(NFRAG))

        def store_out(i, sm):
            f = frags[i]
            outv = std_arith.TruncFOp(T.vec(4, T.bf16), sm).result
            a_row = fx.Index(m0) + (f // NF) * 16 + fx.Index(lr)
            col = fx.Index(n0) + (f % NF) * 16 + fx.Index(g) * 4
            if const_expr(TN == 8):
                _guarded(arith.cmpi(arith.CmpIPredicate.ult, fx.Index(g), fx.Index(G_COLS)),
                         lambda: _buffer_store(outv, c_rsrc, a_row * n + col))
            else:
                _buffer_store(outv, c_rsrc, a_row * n + col)

        def wave_sum(i):
            parts = [
                llvm.LoadOp(T.vec(4, T.f32), _red_ptr(ops_i64, WAVE_BYTES, w, frags[i], l), alignment=16).result
                for w in range_constexpr(W)
            ]
            sm = parts[0]
            for w in range_constexpr(1, W):
                sm = std_arith.AddFOp(sm, parts[w]).result
            return sm

        def each_frag(body):
            for i in range_constexpr(NPW):
                ok = frag_ok(i)
                if const_expr(ok is None):
                    body(i)
                else:
                    _guarded(ok, body, i)

        if const_expr(S == 1):
            each_frag(lambda i: store_out(i, wave_sum(i)))
        elif const_expr(FM == 1):
            _fold_slots(ws_ptr=WS, frags=frags, each_frag=each_frag, wave_sum=wave_sum, store_out=store_out,
                        s_idx=s_idx, tile=tile, l=l)
        else:
            _fold_splits(ws_ptr=WS, frags=frags, each_frag=each_frag, wave_sum=wave_sum, store_out=store_out,
                         s_idx=s_idx, tile=tile, wid=wid, l=l)

    def _launch_tag():
        did = llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
        qp = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
        qpi = llvm.PtrToIntOp(T.i64, qp).result
        qrot = std_arith.OrIOp(std_arith.ShLIOp(qpi, _i64c(32)).result, std_arith.ShRUIOp(qpi, _i64c(32)).result).result
        tag = std_arith.XOrIOp(did, qrot).result
        tag_lo = std_arith.TruncIOp(T.i32, tag).result
        tag_hi = std_arith.TruncIOp(T.i32, std_arith.ShRUIOp(tag, _i64c(32)).result).result
        return tag_lo, tag_hi

    def _fold_slots(ws_ptr, frags, each_frag, wave_sum, store_out, s_idx, tile, l):
        """Each lane stores, per fragment, two 16 B slots (two fp32 sums and this launch's tag), waits for its stores,
        loads its slots of every split and, where every tag matches, writes the split-ordered sum."""
        ws_rsrc = _make_rsrc(ws_ptr)
        tag_lo, tag_hi = _launch_tag()

        def slot_off(sp, f):
            # i32 units: 8 per lane and fragment
            return (fx.Index(tile * S + sp) * NFRAG + f) * (WARP * 8) + fx.Index(l) * 8

        def publish(i):
            v = std_arith.BitcastOp(T.vec(4, T.i32), wave_sum(i)).result
            e = [_v_extract(v, j) for j in range(4)]
            off = slot_off(s_idx, frags[i])
            for h in range_constexpr(2):
                sv = _vector.FromElementsOp(T.vec(4, T.i32), [e[2 * h], e[2 * h + 1], tag_lo, tag_hi]).result
                _buffer_store(sv, ws_rsrc, off + h * 4, cpol=CPOL_SYS)

        each_frag(publish)
        fx.rocdl.s_waitcnt(vmcnt=0)

        def fold_one(i):
            f = frags[i]
            loads = [[_buffer_load(ws_rsrc, slot_off(sp, f) + h * 4, 4, T.i32, cpol=CPOL_SYS) for h in range(2)]
                     for sp in range_constexpr(S)]
            ok = None
            vals = []
            for sp in range_constexpr(S):
                row = []
                for h in range_constexpr(2):
                    el = [_v_extract(loads[sp][h], j) for j in range(4)]
                    e_lo = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, el[2], tag_lo).result
                    e_hi = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, el[3], tag_hi).result
                    e = std_arith.AndIOp(e_lo, e_hi).result
                    ok = e if ok is None else std_arith.AndIOp(ok, e).result
                    row += [std_arith.BitcastOp(T.f32, el[0]).result, std_arith.BitcastOp(T.f32, el[1]).result]
                vals.append(row)
            sums = []
            for j in range_constexpr(4):
                sm = vals[0][j]
                for sp in range_constexpr(1, S):
                    sm = std_arith.AddFOp(sm, vals[sp][j]).result
                sums.append(sm)
            smv = _vector.FromElementsOp(T.vec(4, T.f32), sums).result
            _guarded(ok, store_out, i, smv)

        each_frag(fold_one)

    def _fold_splits(ws_ptr, frags, each_frag, wave_sum, store_out, s_idx, tile, wid, l):
        ws_rsrc = _make_rsrc(ws_ptr)

        def plane_off(sp, f):
            return fx.Index(tile * S + sp) * TILE_F32 + f * (WARP * 4) + fx.Index(l) * 4

        each_frag(lambda i: _buffer_store(wave_sum(i), ws_rsrc, plane_off(s_idx, frags[i]), cpol=CPOL_SYS))
        fx.rocdl.s_waitcnt(vmcnt=0)

        did = llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
        qp = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
        qpi = llvm.PtrToIntOp(T.i64, qp).result
        qrot = std_arith.OrIOp(std_arith.ShLIOp(qpi, _i64c(32)).result, std_arith.ShRUIOp(qpi, _i64c(32)).result).result
        tag = std_arith.XOrIOp(did, qrot).result
        tag_lo = std_arith.TruncIOp(T.i32, tag).result
        tag_hi = std_arith.TruncIOp(T.i32, std_arith.ShRUIOp(tag, _i64c(32)).result).result
        grp_i32 = fx.Index(SLOT_BASE // 4) + (fx.Index(tile) * W + fx.Index(wid)) * SLOT_WORDS
        tagv = _vector.FromElementsOp(T.vec(2, T.i32), [tag_lo, tag_hi]).result
        _buffer_store(tagv, ws_rsrc, grp_i32 + fx.Index(s_idx) * 2, cpol=CPOL_SYS)
        fx.rocdl.s_waitcnt(vmcnt=0)
        VW = min(4, 2 * S)
        vals = []
        for c in range_constexpr((2 * S) // VW):
            v = _buffer_load(ws_rsrc, grp_i32 + c * VW, VW, T.i32, cpol=CPOL_SYS)
            for e in range_constexpr(VW):
                vals.append(_v_extract(v, e))
        ok_all = None
        for sp in range_constexpr(S):
            e_lo = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, vals[2 * sp], tag_lo).result
            e_hi = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, vals[2 * sp + 1], tag_hi).result
            e = std_arith.AndIOp(e_lo, e_hi).result
            ok_all = e if ok_all is None else std_arith.AndIOp(ok_all, e).result
        ok_i = rocdl.readfirstlane(T.i32, std_arith.ExtUIOp(T.i32, ok_all).result)

        def fold_all():
            # Phase 1: every plane load of every fragment in flight at once (out-of-range fragments read an
            # in-range one and their store is dropped by frag_ok), so the fold costs one round trip, not NPW.
            parts = []
            for i in range_constexpr(NPW):
                f = frags[i] if NFRAG % W == 0 else frags[i] % NFRAG
                parts.append([_buffer_load(ws_rsrc, plane_off(sp, f), 4, T.f32, cpol=CPOL_SYS)
                              for sp in range_constexpr(S)])
            # Phase 2: split-ordered sums and stores
            for i in range_constexpr(NPW):
                sm = parts[i][0]
                for sp in range_constexpr(1, S):
                    sm = std_arith.AddFOp(sm, parts[i][sp]).result
                if const_expr(NFRAG % W == 0):
                    store_out(i, sm)
                else:
                    _guarded(arith.cmpi(arith.CmpIPredicate.ult, frags[i], fx.Index(NFRAG)), store_out, i, sm)

        _guarded(std_arith.CmpIOp(std_arith.CmpIPredicate.ne, ok_i, _i32c(0)).result, fold_all)

    @flyc.jit
    def launch(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, WS: fx.Pointer, m: fx.Int32, stream: fx.Stream):
        skw_kernel._func.__name__ = KERNEL_NAME
        skw_kernel(C, A, B, WS, m).launch(
            grid=(MT * NB * S, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        )

    return launch, WS_BYTES


class Launcher:
    """One compiled tile class; the first call compiles (which also runs the kernel once)."""

    def __init__(self, TM, TN, W, S, R, MT, NT, FM, BF, TL, IL, XM):
        self.exe, self.ws_bytes = _compile(TM, TN, W, S, R, MT, NT, FM, BF, TL or TM, IL, XM)
        self.cf = None

    def __call__(self, a, b, out, m):
        ws = torch.empty(max(self.ws_bytes, 1), dtype=torch.uint8, device=a.device) if self.ws_bytes else out
        stream = fx.Stream(torch.cuda.current_stream(a.device))
        args = (_ptr_arg(out), _ptr_arg(a), _ptr_arg(b), _ptr_arg(ws), m, stream)
        if self.cf is None:
            self.cf = flyc.compile[{"llvm_options": {"amdgpu-kernarg-preload-count": 5}}](self.exe, *args)
        else:
            self.cf(*args)


@functools.cache
def launcher(TM, TN, W, S, R, MT=1, NT=0, FM=0, BF=0, TL=0, IL=0, XM=0):
    """The tile class (TM, TN, W, S, R, MT) of _compile with its options; TL 0 loads all TM rows of A."""
    return Launcher(TM, TN, W, S, R, MT, NT, FM, BF, TL, IL, XM)
