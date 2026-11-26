"""FlyDSL BF16 GEMM ``out = a @ b.T`` for small M: waves stream K slices of A and B through private
XOR-swizzled LDS rings into MFMA and sum their partials in a fixed order, so results are bitwise deterministic.
Larger M also splits K across workgroups; M sizes without a configuration use ``torch.matmul``."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, scf
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl._mlir.dialects import vector as _vector
from flydsl.expr import arith, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

N_FIXED = 2048
K_FIXED = 7168
WARP = 64
BF16_BYTES = 2
FRAG = 8  # bf16 per MFMA operand, one 16 B LDS chunk
LINE = 64  # bf16 per cache line
LINE_BYTES = LINE * BF16_BYTES
GROUP_BYTES = 8 * LINE_BYTES  # one DMA instruction: 8 rows of one line
LDS_BYTES = 160 * 1024
LDS_ADDR_SPACE = 3
GLOBAL_ADDR_SPACE = 1
NUM_CU = 256
NUM_XCD = 8
MAX_VMCNT = 63
MAX_IMM = ((1 << 12) - 1) // LINE_BYTES * LINE_BYTES  # largest 12-bit MUBUF offset in whole lines
# SC0 | SC1, system coherent: bypasses the per-XCD L2 so the folding wave sees every split's partials.
CPOL_SYS = 1 | 16


def _i32c(value):
    return std_arith.ConstantOp(T.i32, ir.IntegerAttr.get(T.i32, value)).result


def _i64c(value):
    return std_arith.ConstantOp(T.i64, ir.IntegerAttr.get(T.i64, value)).result


def _to_i32(value):
    value = as_ir_value(value)
    return value if value.type == T.i32 else std_arith.IndexCastOp(T.i32, value).result


def v_extract(vec, idx):
    return _vector.ExtractOp(as_ir_value(vec), static_position=[idx], dynamic_position=[]).result


def create_llvm_ptr(value, address_space):
    return llvm.IntToPtrOp(ir.Type.parse(f"!llvm.ptr<{address_space}>"), as_ir_value(value)).result


def get_element_ptr(base_ptr, byte_offset=None, static_byte_offset=0):
    if byte_offset is None:
        dyn, const = [], [static_byte_offset]
    else:
        dyn, const = [as_ir_value(byte_offset)], [-(2**31)]  # GEP dynamic-index marker
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, const, T.i8, None).result


def make_rsrc(ptr, num_records=None):
    """Buffer descriptor over ``ptr``: loads past ``num_records`` bytes read zero, stores there are dropped."""
    return fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(ptr, num_records))


def _aux(cpol):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), cpol) if cpol else None


def buffer_load(rsrc, offset, vec_width, dtype, cpol=0):
    offset = std_arith.MulIOp(_to_i32(offset), _i32c(dtype.width // 8)).result
    result_type = ir.VectorType.get([vec_width], dtype)
    return rocdl_d.RawPtrBufferLoadOp(result_type, rsrc, offset, _i32c(0), aux=_aux(cpol)).result


def buffer_store(data, rsrc, offset, cpol=0):
    data = as_ir_value(data)
    offset = std_arith.MulIOp(_to_i32(offset), _i32c(data.type.element_type.width // 8)).result
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, offset, _i32c(0), aux=_aux(cpol))


def guarded(cond, fn, *args):
    if_ = scf.IfOp(cond, results_=[], has_else=False)
    with ir.InsertionPoint(if_.then_block):
        fn(*args)
        scf.YieldOp([])


def mfma_bf16_16x16x32(a_frag, b_frag, c_frag):
    return rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a_frag, b_frag, c_frag, 0, 0, 0])


def ptr_arg(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr())


def _run_compiled(exe, *args):
    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile[{"llvm_options": {"amdgpu-kernarg-preload-count": 5}}](exe, *args)
    else:
        cf(*args)


def _red_ptr(lds_i64, wave_bytes, w, f, l):
    off = fx.Index(w) * wave_bytes + f * WARP * 16 + fx.Index(l) * 16
    return create_llvm_ptr(lds_i64 + fx.Int64(arith.index_cast(T.i64, off)), LDS_ADDR_SPACE)


def _wave_partials(lds_i64, wid, l, a_rsrc, b_rsrc, m0, n0, k0, KW, k, TM, TN, R, J, wave_bytes, b_nt):
    """Store wave ``wid``'s FP32 partials of a TM-by-TN tile, over J lines of K from ``k0 + wid * KW``, into
    its LDS ring; line jj is DMA'd into ring slot jj % R and line jj + R once jj's fragments are read."""
    FR, NF = TM // 16, max(1, TN // 16)
    DA, DB = TM // 8, TN // 8
    DL = DA + DB
    LB = (TM + TN) * LINE_BYTES
    B_OFF = TM * LINE_BYTES
    wave_off = rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * wave_bytes))
    wave_ptr = get_element_ptr(create_llvm_ptr(lds_i64, LDS_ADDR_SPACE), wave_off)

    # DMA of 8-row group d: lane l loads row d*8 + l//8, 16 B chunk (l%8) ^ (l//8) of the line.
    drow = l // 8
    dchunk = (l % 8) ^ drow
    k_lane = fx.Index(k0 + wid * KW + dchunk * FRAG)
    a_goff = [
        arith.index_cast(T.i32, (fx.Index(m0 + d * 8 + drow) * k + k_lane) * BF16_BYTES)
        for d in range_constexpr(DA)
    ]
    b_goff = [
        arith.index_cast(T.i32, (fx.Index(n0 + d * 8 + drow) * k + k_lane) * BF16_BYTES)
        for d in range_constexpr(DB)
    ]

    def issue_line(jj, pre=""):
        # The immediate offset is added to both the global and the LDS address, so it is capped by
        # the LDS offset and the rest of the line offset moves into the VGPR offset.
        sl = jj % R
        for d in range_constexpr(DL):
            is_a = d < DA
            dd = d if is_a else d - DA
            lds_off = sl * LB + (0 if is_a else B_OFF) + dd * GROUP_BYTES
            goff = (a_goff if is_a else b_goff)[dd]
            imm = min(jj * LINE_BYTES, lds_off, MAX_IMM)
            rest = jj * LINE_BYTES - imm
            if rest != 0:
                goff = std_arith.AddIOp(goff, _i32c(rest)).result
            llvm.InlineAsmOp(
                None,
                [
                    get_element_ptr(wave_ptr, static_byte_offset=lds_off - imm),
                    goff,
                    a_rsrc if is_a else b_rsrc,
                ],
                f"{pre if d == 0 else ''}s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen offset:{imm} sc0{' nt' if (b_nt and not is_a) else ''} lds",
                "s,v,s",
                has_side_effects=True,
            )

    for jj in range_constexpr(R):
        issue_line(jj)

    # MFMA operand reads: lane l needs row l%16 of a 16-row group, K chunk h*4 + l//16 of the line.
    lr = l % 16
    g = l // 16
    rr = lr % 8
    sw = [(rr * 8 + ((g + 4 * h) ^ rr)) * 16 for h in range(2)]

    def lds_at(off):
        return get_element_ptr(wave_ptr, arith.index_cast(T.i64, fx.Index(off)))

    a_ptr = [lds_at((lr // 8) * GROUP_BYTES + sw[h]) for h in range_constexpr(2)]
    if TN == 8:
        # The B operand's rows 8..15 repeat rows 0..7.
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
                        frag_t,
                        get_element_ptr(b_ptr[h], static_byte_offset=sl_off + nf * frag_bytes),
                        alignment=16,
                    ).result
                    for nf in range_constexpr(NF)
                ]
            )
            afs.append(
                [
                    llvm.LoadOp(
                        frag_t,
                        get_element_ptr(a_ptr[h], static_byte_offset=sl_off + fr * frag_bytes),
                        alignment=16,
                    ).result
                    for fr in range_constexpr(FR)
                ]
            )
        if jj + R < J:
            # This line's ds_reads must land before the DMA reusing its slot is issued.
            issue_line(jj + R, pre="s_waitcnt lgkmcnt(0)\n\t")
        for h in range_constexpr(2):
            # B is the MFMA "A" operand: lane l owns output row l%16 and columns (l//16)*4 + 0..3.
            for fr in range_constexpr(FR):
                for nf in range_constexpr(NF):
                    acc[fr * NF + nf] = mfma_bf16_16x16x32(bfs[h][nf], afs[h][fr], acc[fr * NF + nf])

    for f in range_constexpr(FR * NF):
        llvm.StoreOp(as_ir_value(acc[f]), _red_ptr(lds_i64, wave_bytes, wid, f, l), alignment=16)
    gpu.barrier()


@functools.lru_cache(maxsize=64)
def _compile_skw_av(n: int, k: int, W: int, TM: int, R: int):
    """One workgroup per TM-by-TN output tile: its W waves split K, and the wave partials are summed in
    wave order before one BF16 rounding.  A rows at or past m read as zero through the m-row descriptor."""
    TN = 8
    THREADS = WARP * W
    FR = TM // 16
    assert TM % 16 == 0
    assert n % TN == 0 and k % (W * LINE) == 0
    NB = n // TN
    KW = k // W
    J = KW // LINE
    R = min(R, J)
    WAVE_BYTES = R * (TM + TN) * LINE_BYTES
    assert FR * WARP * 16 <= WAVE_BYTES
    assert W * WAVE_BYTES <= LDS_BYTES
    KERNEL_NAME = f"fly_skw_bf16_{TM}x{TN}_W{W}_R{R}"

    @fx.struct
    class SkwAvStorage:
        ops: fx.Array[fx.BFloat16, W * WAVE_BYTES // BF16_BYTES, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def skw_av_kernel(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, m: fx.Int32):
        b_rsrc = make_rsrc(B)
        c_rsrc = make_rsrc(C)
        m_i64 = std_arith.ExtUIOp(T.i64, as_ir_value(m)).result
        a_rsrc = make_rsrc(A, std_arith.MulIOp(m_i64, _i64c(k * BF16_BYTES)).result)

        lds = fx.SharedAllocator().allocate(SkwAvStorage)
        ops_i64 = fx.Int64(fx.ptrtoint(lds.ops.peek().ptr))

        tid = fx.thread_idx.x
        wid = tid // WARP
        l = tid % WARP
        n0 = fx.block_idx.x * TN
        _wave_partials(ops_i64, wid, l, a_rsrc, b_rsrc, 0, n0, 0, KW, k, TM, TN, R, J, WAVE_BYTES, True)

        lr = l % 16
        g = l // 16
        for fr in range_constexpr(FR):
            a_row = fx.Index(fr * 16 + lr)

            def reduce_store(fr, a_row):
                s = llvm.LoadOp(T.vec(4, T.f32), _red_ptr(ops_i64, WAVE_BYTES, 0, fr, l), alignment=16).result
                for w in range_constexpr(1, W):
                    part = llvm.LoadOp(
                        T.vec(4, T.f32), _red_ptr(ops_i64, WAVE_BYTES, w, fr, l), alignment=16
                    ).result
                    s = std_arith.AddFOp(s, part).result
                outv = std_arith.TruncFOp(T.vec(4, T.bf16), s).result
                buffer_store(outv, c_rsrc, a_row * n + fx.Index(n0 + g * 4))

            # Wave fr % W reduces fragment fr; lanes past the tile's columns or rows hold no output.
            ok = arith.cmpi(arith.CmpIPredicate.eq, fx.Index(wid), fx.Index(fr % W))
            ok = arith.andi(ok, arith.cmpi(arith.CmpIPredicate.ult, fx.Index(g), fx.Index(TN // 4)))
            ok = arith.andi(ok, arith.cmpi(arith.CmpIPredicate.ult, a_row, fx.Index(m)))
            guarded(ok, reduce_store, fr, a_row)

    @flyc.jit
    def launch_skw_av(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, m: fx.Int32, stream: fx.Stream):
        skw_av_kernel._func.__name__ = KERNEL_NAME
        skw_av_kernel(C, A, B, m).launch(
            grid=(NB, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        )

    return launch_skw_av


def _launch_tag():
    """64-bit tag of this launch: the dispatch id xor the rotated queue pointer."""
    did = llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
    qp = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
    qpi = llvm.PtrToIntOp(T.i64, qp).result
    qrot = std_arith.OrIOp(
        std_arith.ShLIOp(qpi, _i64c(32)).result, std_arith.ShRUIOp(qpi, _i64c(32)).result
    ).result
    return std_arith.XOrIOp(did, qrot).result


def _vec2_to_i64(v):
    lo = std_arith.ExtUIOp(T.i64, v_extract(v, 0)).result
    hi = std_arith.ExtUIOp(T.i64, v_extract(v, 1)).result
    return std_arith.OrIOp(lo, std_arith.ShLIOp(hi, _i64c(32)).result).result


def _counter_preload(ws_rsrc, grp_i32, counter):
    """The wave's arrival word as it stands at kernel start (counter protocol only)."""
    if not counter:
        return None
    return _vec2_to_i64(buffer_load(ws_rsrc, grp_i32, 2, T.i32, cpol=CPOL_SYS))


def _cas_arrive(ptr, lane0, w0, tag56, base, S):
    """Check arm "casloop": the arrival is a compare-and-swap chain on the tagged word (tag56 << 8 | arrivals): lane 0
    expects the word read at kernel start, writes tag|1 over a stale word or the word + 1, and on a failed swap
    retries with the value it got back; S + 1 tries, unrolled (each failure means another split's swap landed)."""
    i1 = ir.IntegerType.get_signless(1)
    mono = llvm.AtomicOrdering.monotonic
    fx.rocdl.s_waitcnt(vmcnt=0)
    outer = scf.IfOp(as_ir_value(lane0), results_=[T.i64], has_else=True)
    with ir.InsertionPoint(outer.then_block):
        e = w0
        done = std_arith.ConstantOp(i1, ir.IntegerAttr.get(i1, 0)).result
        res = _i64c(0)
        for _ in range(S + 1):
            stale_e = std_arith.CmpIOp(
                std_arith.CmpIPredicate.ne, std_arith.ShRUIOp(e, _i64c(8)).result, tag56
            ).result
            new = std_arith.SelectOp(
                stale_e, std_arith.OrIOp(base, _i64c(1)).result, std_arith.AddIOp(e, _i64c(1)).result
            ).result
            notdone = std_arith.XOrIOp(done, std_arith.ConstantOp(i1, ir.IntegerAttr.get(i1, 1)).result).result
            inner = scf.IfOp(notdone, results_=[T.i64, i1], has_else=True)
            with ir.InsertionPoint(inner.then_block):
                cx = llvm.AtomicCmpXchgOp(ptr, e, new, mono, mono, alignment=8).result
                old = llvm.ExtractValueOp(T.i64, cx, [0]).result
                ok = llvm.ExtractValueOp(i1, cx, [1]).result
                scf.YieldOp([old, ok])
            with ir.InsertionPoint(inner.else_block):
                scf.YieldOp([e, std_arith.ConstantOp(i1, ir.IntegerAttr.get(i1, 0)).result])
            old, ok = inner.results[0], inner.results[1]
            res = std_arith.SelectOp(ok, new, res).result
            done = std_arith.OrIOp(done, ok).result
            e = std_arith.SelectOp(ok, e, old).result
        scf.YieldOp([res])
    with ir.InsertionPoint(outer.else_block):
        scf.YieldOp([_i64c(0)])
    got = rocdl.readfirstlane(T.i64, outer.results[0])
    last = std_arith.OrIOp(base, _i64c(S)).result
    return std_arith.ExtUIOp(T.i32, std_arith.CmpIOp(std_arith.CmpIPredicate.eq, got, last).result).result


def _arrive(WS, ws_rsrc, grp_i32, s_idx, l, S, w0, counter, mode="full"):
    """After this split's plane stores are issued: announce arrival and return a wave-uniform i32 that is
    nonzero in exactly the wave that must fold (the last to arrive; possibly several under the tag scheme)."""
    tag = _launch_tag()
    if mode == "fixedtag":  # check arm: every launch has the tag 0xFFFF_FFFF_FFFF_FFFF, as a scratch of 0xFF bytes
        tag = _i64c(-1)
    if counter:
        # One word per (tile, wave): tag56 << 8 | arrivals.  A word left by another launch is reset once by
        # compare-and-swap against the value read at kernel start; nothing in this launch writes that value
        # back, so a late reset fails harmlessly.
        tag56 = std_arith.AndIOp(tag, _i64c((1 << 56) - 1)).result
        base = std_arith.ShLIOp(tag56, _i64c(8)).result
        stale = std_arith.CmpIOp(
            std_arith.CmpIPredicate.ne, std_arith.ShRUIOp(w0, _i64c(8)).result, tag56
        ).result
        lane0 = arith.cmpi(arith.CmpIPredicate.eq, fx.Index(l), fx.Index(0))
        byte_off = fx.Int64(arith.index_cast(T.i64, fx.Index(grp_i32) * 4))
        ptr = create_llvm_ptr(fx.Int64(fx.ptrtoint(WS)) + byte_off, GLOBAL_ADDR_SPACE)
        mono = llvm.AtomicOrdering.monotonic

        def reset():
            llvm.AtomicCmpXchgOp(ptr, w0, base, mono, mono, alignment=8)

        if mode == "casloop":
            return _cas_arrive(ptr, lane0, w0, tag56, base, S)
        guarded(std_arith.AndIOp(as_ir_value(lane0), stale).result, reset)
        fx.rocdl.s_waitcnt(vmcnt=0)
        if_ = scf.IfOp(as_ir_value(lane0), results_=[T.i64], has_else=True)
        with ir.InsertionPoint(if_.then_block):
            r = llvm.AtomicRMWOp(llvm.AtomicBinOp.add, ptr, _i64c(1), mono, alignment=8).result
            scf.YieldOp([r])
        with ir.InsertionPoint(if_.else_block):
            scf.YieldOp([_i64c(0)])
        old = rocdl.readfirstlane(T.i64, if_.results[0])
        last = std_arith.OrIOp(base, _i64c(S - 1)).result
        return std_arith.ExtUIOp(T.i32, std_arith.CmpIOp(std_arith.CmpIPredicate.eq, old, last).result).result
    fx.rocdl.s_waitcnt(vmcnt=0)
    tag_lo = std_arith.TruncIOp(T.i32, tag).result
    tag_hi = std_arith.TruncIOp(T.i32, std_arith.ShRUIOp(tag, _i64c(32)).result).result
    tagv = _vector.FromElementsOp(T.vec(2, T.i32), [tag_lo, tag_hi]).result
    buffer_store(tagv, ws_rsrc, grp_i32 + fx.Index(s_idx) * 2, cpol=CPOL_SYS)
    if mode != "nowait":  # check arm "nowait": the tag reads issued without waiting for the tag store
        fx.rocdl.s_waitcnt(vmcnt=0)
    VW = min(4, 2 * S)
    vals = []
    for c in range((2 * S) // VW):
        v = buffer_load(ws_rsrc, grp_i32 + c * VW, VW, T.i32, cpol=CPOL_SYS)
        for e in range(VW):
            vals.append(v_extract(v, e))
    ok = None
    for sp in range(S):
        e_lo = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, vals[2 * sp], tag_lo).result
        e_hi = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, vals[2 * sp + 1], tag_hi).result
        e = std_arith.AndIOp(e_lo, e_hi).result
        ok = e if ok is None else std_arith.AndIOp(ok, e).result
    return rocdl.readfirstlane(T.i32, std_arith.ExtUIOp(T.i32, ok).result)


def _tile_of(pid, MT, S):
    """(split, row tile, N tile) of workgroup ``pid``: the S splits and MT row tiles of one N tile share an
    XCD (dispatch is round-robin over the XCDs)."""
    grp = pid // NUM_XCD
    rest = grp // S
    return grp % S, rest % MT, (rest // MT) * NUM_XCD + pid % NUM_XCD


def _tail(mode, counter, fold, fold_own, ops_i64, WAVE_BYTES, frags, W, NPW, ws_rsrc, plane_off, s_idx, WS,
          grp_i32, l, S, w0):
    """Check arms: from the waves' sums on (outside the kernel body, so the modes are plain Python)."""
    if mode == "nostore":
        # no scratch store, no arrival: split 0 writes its own sum (wrong output by design)
        guarded(arith.cmpi(arith.CmpIPredicate.eq, fx.Index(s_idx), fx.Index(0)), fold_own)
        return
    parts = [
        [
            llvm.LoadOp(T.vec(4, T.f32), _red_ptr(ops_i64, WAVE_BYTES, w, f, l), alignment=16).result
            for w in range_constexpr(W)
        ]
        for f in frags
    ]
    for i in range_constexpr(NPW):
        sm = parts[i][0]
        for w in range_constexpr(1, W):
            sm = std_arith.AddFOp(sm, parts[i][w]).result
        buffer_store(sm, ws_rsrc, plane_off(s_idx, frags[i]), cpol=CPOL_SYS)
    ok_i = _arrive(WS, ws_rsrc, grp_i32, s_idx, l, S, w0, counter, mode)
    guarded(std_arith.CmpIOp(std_arith.CmpIPredicate.ne, ok_i, _i32c(0)).result, fold_own if mode == "nopeer" else fold)


@functools.lru_cache(maxsize=64)
def _compile_skw_sk(
    n: int, k: int, W: int, TM: int, TN: int, MT: int, S: int, R: int, b_nt: bool, counter: bool, mode: str = "full"
):
    """Workgroup (tile, s) sums its waves' partials over K slice s into plane s of a per-call workspace, then
    each wave announces its arrival (per-split launch tags, or with ``counter`` one tagged atomic counter); the
    wave that sees all S arrivals folds the planes in order, so no workgroup waits and stale slots never match."""
    THREADS = WARP * W
    FR = TM // 16
    NF = TN // 16
    assert TM % 16 == 0 and TN % 16 == 0 and S > 1
    assert n % TN == 0 and k % (S * W * LINE) == 0
    NB = n // TN
    assert NB % NUM_XCD == 0
    KS = k // S
    KW = KS // W
    J = KW // LINE
    R = min(R, J)
    WAVE_BYTES = R * (TM + TN) * LINE_BYTES
    NFRAG = FR * NF
    assert NFRAG * WARP * 16 <= WAVE_BYTES
    assert W * WAVE_BYTES <= LDS_BYTES
    assert NFRAG % W == 0
    MAX_S = 8
    assert S <= MAX_S
    # i32 per (tile, wave) slot group: one 64-bit tag per split, or one 64-bit tagged arrival counter.
    SLOT_WORDS = 2 if counter else 2 * MAX_S
    TILE_F32 = NFRAG * WARP * 4  # f32 per plane
    SLOT_BASE = MT * NB * S * TILE_F32 * 4  # bytes of planes before the slot groups
    KERNEL_NAME = (
        f"fly_sksk_bf16_{TM}x{TN}_W{W}_S{S}_R{R}_MT{MT}"
        + ("_bnt" if b_nt else "")
        + ("_ctr" if counter else "")
        + ("" if mode == "full" else "_" + mode)
    )

    @fx.struct
    class SkStorage:
        ops: fx.Array[fx.BFloat16, W * WAVE_BYTES // BF16_BYTES, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def sk_kernel(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, WS: fx.Pointer, m: fx.Int32):
        b_rsrc = make_rsrc(B)
        ws_rsrc = make_rsrc(WS)
        m_i64 = std_arith.ExtUIOp(T.i64, as_ir_value(m)).result
        a_rsrc = make_rsrc(A, std_arith.MulIOp(m_i64, _i64c(k * BF16_BYTES)).result)

        lds = fx.SharedAllocator().allocate(SkStorage)
        ops_i64 = fx.Int64(fx.ptrtoint(lds.ops.peek().ptr))

        tid = fx.thread_idx.x
        wid = tid // WARP
        l = tid % WARP
        pid = fx.block_idx.x
        s_idx, m_tile, n_tile = _tile_of(pid, MT, S)
        tile = n_tile * MT + m_tile
        grp_i32 = fx.Index(SLOT_BASE // 4) + (fx.Index(tile) * W + fx.Index(wid)) * SLOT_WORDS
        w0 = _counter_preload(ws_rsrc, grp_i32, counter)
        n0 = n_tile * TN
        m0 = m_tile * TM
        _wave_partials(
            ops_i64, wid, l, a_rsrc, b_rsrc, m0, n0, s_idx * KS, KW, k, TM, TN, R, J, WAVE_BYTES, b_nt
        )

        # C rows at or past m fall outside the m-row descriptor, so those stores are dropped.
        c_rsrc = make_rsrc(C, std_arith.MulIOp(m_i64, _i64c(n * BF16_BYTES)).result)
        lr = l % 16
        g = l // 16
        # Wave wid reduces, stores and folds fragments wid + i*W.
        NPW = NFRAG // W
        frags = [fx.Index(wid) + i * W for i in range_constexpr(NPW)]

        def plane_off(sp, f):
            return fx.Index(tile * S + sp) * TILE_F32 + f * (WARP * 4) + fx.Index(l) * 4

        def fold_own():
            # check arm "nopeer" / "nostore" (wrong output by design): the folding wave writes its own split's
            # sum, read back from LDS, instead of reading its partners' planes.
            for i in range_constexpr(NPW):
                f = frags[i]
                sm = llvm.LoadOp(T.vec(4, T.f32), _red_ptr(ops_i64, WAVE_BYTES, 0, f, l), alignment=16).result
                for w in range_constexpr(1, W):
                    part = llvm.LoadOp(T.vec(4, T.f32), _red_ptr(ops_i64, WAVE_BYTES, w, f, l), alignment=16).result
                    sm = std_arith.AddFOp(sm, part).result
                outv = std_arith.TruncFOp(T.vec(4, T.bf16), sm).result
                a_row = fx.Index(m0) + (f // NF) * 16 + fx.Index(lr)
                col = fx.Index(n0) + (f % NF) * 16 + fx.Index(g) * 4
                buffer_store(outv, c_rsrc, a_row * n + col)

        def fold():
            parts = [
                [buffer_load(ws_rsrc, plane_off(sp, f), 4, T.f32, cpol=CPOL_SYS) for sp in range_constexpr(S)]
                for f in frags
            ]
            for i in range_constexpr(NPW):
                f = frags[i]
                sm = parts[i][0]
                for sp in range_constexpr(1, S):
                    sm = std_arith.AddFOp(sm, parts[i][sp]).result
                outv = std_arith.TruncFOp(T.vec(4, T.bf16), sm).result
                a_row = fx.Index(m0) + (f // NF) * 16 + fx.Index(lr)
                col = fx.Index(n0) + (f % NF) * 16 + fx.Index(g) * 4
                buffer_store(outv, c_rsrc, a_row * n + col)

        _tail(mode, counter, fold, fold_own, ops_i64, WAVE_BYTES, frags, W, NPW, ws_rsrc, plane_off, s_idx, WS,
              grp_i32, l, S, w0)

    @flyc.jit
    def launch_sk(
        C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, WS: fx.Pointer, m: fx.Int32, stream: fx.Stream
    ):
        sk_kernel._func.__name__ = KERNEL_NAME
        sk_kernel(C, A, B, WS, m).launch(
            grid=(MT * NB * S, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        )

    launch_sk.ws_bytes = SLOT_BASE + MT * NB * W * SLOT_WORDS * 4
    return launch_sk


# m -> (W, TM, R) for one workgroup per output tile; m not listed in either table runs torch.matmul.
_CONFIGS = {
    7: (4, 16, 10),
}

# m -> (W, TM, TN, S, R): split S ways in K across workgroups, ceil(m / TM) row tiles.
_SK_CONFIGS = {
    14: (1, 16, 32, 4, 6),
    21: (1, 32, 32, 4, 6),
    28: (1, 32, 32, 4, 6),
    35: (1, 48, 32, 4, 6),
    42: (1, 48, 32, 4, 6),
    49: (2, 64, 32, 4, 3),
    56: (2, 64, 32, 4, 3),
    70: (4, 48, 64, 4, 2),
    84: (4, 48, 64, 4, 2),
    98: (4, 64, 64, 4, 2),
    112: (4, 64, 64, 4, 2),
    126: (4, 64, 64, 4, 2),
    140: (4, 80, 64, 4, 2),
    154: (4, 80, 64, 4, 2),
    168: (4, 96, 64, 4, 2),
    182: (4, 96, 64, 4, 2),
    196: (4, 64, 64, 2, 2),
    210: (4, 64, 64, 2, 2),
    224: (4, 64, 64, 2, 2),
}


# m whose split-K fold is elected by the tagged arrival counter; the other split-K m keep the per-split tags.
_COUNTER = {21, 28, 42, 49, 56, 70, 84, 98, 112, 126, 140, 154, 168, 182, 196, 210, 224}


def _check_sk(m, TM, TN, S, R):
    MT = (m + TM - 1) // TM
    assert MT * (N_FIXED // TN) * S == NUM_CU
    assert R * (TM + TN) // 8 <= MAX_VMCNT
    return MT


@functools.cache
def _launcher(m: int):
    sk = _SK_CONFIGS.get(m)
    if sk is not None:
        W, TM, TN, S, R = sk
        MT = _check_sk(m, TM, TN, S, R)
        # Non-temporal B loads help when every B line is read by exactly one workgroup (MT == 1).
        gemm = _compile_skw_sk(N_FIXED, K_FIXED, W, TM, TN, MT, S, R, MT == 1, m in _COUNTER)
        nbytes = gemm.ws_bytes

        def launch(a, b, out):
            ws = torch.empty(nbytes, dtype=torch.uint8, device=a.device)
            stream = fx.Stream(torch._C._cuda_getCurrentRawStream(a.device.index))
            _run_compiled(gemm, ptr_arg(out), ptr_arg(a), ptr_arg(b), ptr_arg(ws), m, stream)

        return launch
    cfg = _CONFIGS.get(m)
    if cfg is None:
        return None
    W, TM, R = cfg
    assert m <= TM
    gemm = _compile_skw_av(N_FIXED, K_FIXED, W, TM, R)

    def launch(a, b, out):
        stream = fx.Stream(torch._C._cuda_getCurrentRawStream(a.device.index))
        _run_compiled(gemm, ptr_arg(out), ptr_arg(a), ptr_arg(b), m, stream)

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    """Write ``a @ b.T`` (b given as (n, k)) into ``out``."""
    bf16 = torch.bfloat16
    fast = (
        trans_b
        and bias is None
        and a.dtype == bf16
        and b.dtype == bf16
        and out.dtype == bf16
        and a.dim() == 2
        and b.dim() == 2
        and a.shape[1] == K_FIXED
        and b.shape[0] == N_FIXED
        and b.shape[1] == K_FIXED
        and tuple(out.shape) == (a.shape[0], N_FIXED)
        and a.is_contiguous()
        and b.is_contiguous()
        and out.is_contiguous()
    )
    launch = _launcher(a.shape[0]) if fast else None
    if launch is None:
        torch.matmul(a, b.t() if trans_b else b, out=out)
        if bias is not None:
            out.add_(bias)
        return
    launch(a, b, out)


def make_run(m, cfg, *, counter=False, mode="full", b_nt=None, ws_fill=None):
    """Check arm: ``run`` for one m with split-K configuration cfg = (W, TM, TN, S, R) (arrival by per-split
    tags, or ``counter``: the tagged arrival counter), or cfg = ("whole", W, TM, R) for the whole-K kernel.
    ``ws_fill``: a byte the scratch is filled with before each call (correctness runs only; 0xFF = NaN planes)."""
    if cfg[0] == "whole":
        _, W, TM, R = cfg
        assert m <= TM
        gemm = _compile_skw_av(N_FIXED, K_FIXED, W, TM, R)

        def run(*, a, b, trans_b, bias, out_dtype, out):
            stream = fx.Stream(torch._C._cuda_getCurrentRawStream(a.device.index))
            _run_compiled(gemm, ptr_arg(out), ptr_arg(a), ptr_arg(b), m, stream)

        return run
    W, TM, TN, S, R = cfg
    MT = (m + TM - 1) // TM
    gemm = _compile_skw_sk(N_FIXED, K_FIXED, W, TM, TN, MT, S, R, MT == 1 if b_nt is None else b_nt, counter, mode)
    nbytes = gemm.ws_bytes

    def run(*, a, b, trans_b, bias, out_dtype, out):
        ws = torch.empty(nbytes, dtype=torch.uint8, device=a.device)
        if ws_fill is not None:
            ws.fill_(ws_fill)
        stream = fx.Stream(torch._C._cuda_getCurrentRawStream(a.device.index))
        _run_compiled(gemm, ptr_arg(out), ptr_arg(a), ptr_arg(b), ptr_arg(ws), m, stream)

    run.ws_bytes = nbytes
    return run
