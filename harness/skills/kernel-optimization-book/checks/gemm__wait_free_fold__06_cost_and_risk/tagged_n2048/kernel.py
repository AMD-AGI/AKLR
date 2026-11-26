"""FlyDSL BF16 GEMM ``out = a @ b.T`` for small M: waves stream K slices of A and B through private
XOR-swizzled LDS rings into MFMA and sum their partials in a fixed order, so results are bitwise deterministic.
Larger M also splits K across workgroups; M sizes without a configuration use ``torch.matmul``."""

import functools

# kbcheck variant: a check may set WS_HOOK(nbytes, device) -> uint8 tensor to supply the workspace
WS_HOOK = None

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
MAX_IMM = ((1 << 12) - 1) // LINE_BYTES * LINE_BYTES  # largest 12-bit MUBUF offset in whole lines
RSRC_FLAGS = (7 << 12) | (4 << 15)  # buffer descriptor word 3: raw 32-bit data format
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
    base = create_llvm_ptr(fx.Int64(fx.ptrtoint(ptr)), 0)
    stride = std_arith.ConstantOp(T.i16, ir.IntegerAttr.get(T.i16, 0)).result
    records = _i64c(0xFFFFFFFF) if num_records is None else num_records
    return rocdl_d.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"), base, stride, records, _i32c(RSRC_FLAGS)
    ).result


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


def _wave_partials(lds_i64, wid, l, a_rsrc, b_rsrc, m0, n0, k0, KW, k, TM, TN, R, J, wave_bytes):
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
                f"{pre if d == 0 else ''}s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen offset:{imm} sc0 lds",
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
        _wave_partials(ops_i64, wid, l, a_rsrc, b_rsrc, 0, n0, 0, KW, k, TM, TN, R, J, WAVE_BYTES)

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


@functools.lru_cache(maxsize=64)
def _compile_skw_sk(n: int, k: int, W: int, TM: int, TN: int, MT: int, S: int, R: int):
    """Workgroup (tile, s) sums its waves' partials over K slice s into plane s of a per-call workspace,
    then each wave tags its slot with this launch; a wave that sees all S tags folds the planes in order,
    so no workgroup waits, a stale slot never matches, and duplicate folds write identical bytes."""
    THREADS = WARP * W
    FR = TM // 16
    NF = TN // 16
    assert TM % 16 == 0 and TN % 16 == 0 and S > 1
    assert n % TN == 0 and k % (S * W * LINE) == 0
    NB = n // TN
    assert NB % 8 == 0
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
    SLOT_WORDS = 2 * MAX_S  # i32 per (tile, wave) slot group: one 64-bit tag per split
    TILE_F32 = NFRAG * WARP * 4  # f32 per plane
    SLOT_BASE = MT * NB * S * TILE_F32 * 4  # bytes of planes before the slot groups
    KERNEL_NAME = f"fly_sksk_bf16_{TM}x{TN}_W{W}_S{S}_R{R}_MT{MT}"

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
        # The S splits and MT row tiles of one N tile share an XCD (dispatch is pid % 8).
        grp = pid // 8
        s_idx = grp % S
        rest = grp // S
        m_tile = rest % MT
        n_tile = (rest // MT) * 8 + pid % 8
        tile = n_tile * MT + m_tile
        n0 = n_tile * TN
        m0 = m_tile * TM
        _wave_partials(ops_i64, wid, l, a_rsrc, b_rsrc, m0, n0, s_idx * KS, KW, k, TM, TN, R, J, WAVE_BYTES)

        # C rows at or past m fall outside the m-row descriptor, so those stores are dropped.
        c_rsrc = make_rsrc(C, std_arith.MulIOp(m_i64, _i64c(n * BF16_BYTES)).result)
        lr = l % 16
        g = l // 16
        # Wave wid reduces, stores and folds fragments wid + i*W.
        NPW = NFRAG // W
        frags = [fx.Index(wid) + i * W for i in range_constexpr(NPW)]

        def plane_off(sp, f):
            return fx.Index(tile * S + sp) * TILE_F32 + f * (WARP * 4) + fx.Index(l) * 4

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
        fx.rocdl.s_waitcnt(vmcnt=0)

        did = llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
        qp = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
        qpi = llvm.PtrToIntOp(T.i64, qp).result
        qrot = std_arith.OrIOp(
            std_arith.ShLIOp(qpi, _i64c(32)).result, std_arith.ShRUIOp(qpi, _i64c(32)).result
        ).result
        tag = std_arith.XOrIOp(did, qrot).result
        tag_lo = std_arith.TruncIOp(T.i32, tag).result
        tag_hi = std_arith.TruncIOp(T.i32, std_arith.ShRUIOp(tag, _i64c(32)).result).result
        grp_i32 = fx.Index(SLOT_BASE // 4) + (fx.Index(tile) * W + fx.Index(wid)) * SLOT_WORDS
        tagv = _vector.FromElementsOp(T.vec(2, T.i32), [tag_lo, tag_hi]).result
        buffer_store(tagv, ws_rsrc, grp_i32 + fx.Index(s_idx) * 2, cpol=CPOL_SYS)
        fx.rocdl.s_waitcnt(vmcnt=0)
        VW = min(4, 2 * S)
        vals = []
        for c in range_constexpr((2 * S) // VW):
            v = buffer_load(ws_rsrc, grp_i32 + c * VW, VW, T.i32, cpol=CPOL_SYS)
            for e in range_constexpr(VW):
                vals.append(v_extract(v, e))
        ok = None
        for sp in range_constexpr(S):
            e_lo = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, vals[2 * sp], tag_lo).result
            e_hi = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, vals[2 * sp + 1], tag_hi).result
            e = std_arith.AndIOp(e_lo, e_hi).result
            ok = e if ok is None else std_arith.AndIOp(ok, e).result
        ok_i = rocdl.readfirstlane(T.i32, std_arith.ExtUIOp(T.i32, ok).result)
        guarded(std_arith.CmpIOp(std_arith.CmpIPredicate.ne, ok_i, _i32c(0)).result, fold)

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
    1: (4, 16, 10),
    2: (4, 16, 10),
    4: (4, 16, 10),
    8: (4, 16, 10),
}

# m -> (W, TM, TN, S, R): split S ways in K across workgroups.
_SK_CONFIGS = {
    16: (1, 16, 32, 4, 6),
    32: (1, 32, 32, 4, 6),
    64: (2, 64, 32, 4, 3),
    128: (2, 64, 64, 4, 3),
}


@functools.cache
def _launcher(m: int):
    sk = _SK_CONFIGS.get(m)
    if sk is not None:
        W, TM, TN, S, R = sk
        gemm = _compile_skw_sk(N_FIXED, K_FIXED, W, TM, TN, (m + TM - 1) // TM, S, R)
        nbytes = gemm.ws_bytes

        def launch(a, b, out):
            ws = WS_HOOK(nbytes, a.device) if WS_HOOK else torch.empty(nbytes, dtype=torch.uint8, device=a.device)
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
    shapes_ok = trans_b and a.shape[1] == K_FIXED and b.shape[0] == N_FIXED
    launch = _launcher(a.shape[0]) if shapes_ok and a.is_contiguous() and b.is_contiguous() else None
    if launch is None:
        torch.matmul(a, b.t() if trans_b else b, out=out)
        return
    launch(a, b, out)

