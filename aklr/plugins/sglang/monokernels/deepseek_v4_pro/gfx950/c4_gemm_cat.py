# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The three bf16 GEMMs of a DeepSeek-V4 C4 layer that read the attention input x
(K 7168) -- the main compressor's wkv_gate (N 2048), the indexer compressor's (N 512) and the indexer's
weights_proj (N 64) -- as ONE launch over their concatenated weight, each output written to its own contiguous
buffer. The kernel is AKLR's split-K FlyDSL GEMM for gemm_n2048_k7168 (aiter provider; the helpers below are its
source) with the fold's store routed by column range: a workgroup's waves split its K slice and sum their FP32
partials in wave order, S workgroups per output tile publish FP32 planes, and the last to arrive (launch-tagged
counter) folds them in split order before one bf16 rounding.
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
from flydsl.expr import arith, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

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


N_MAIN, N_IDX, N_W = 2048, 512, 64
N_CAT = N_MAIN + N_IDX + N_W
K_CAT = 7168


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


def _arrive(WS, ws_rsrc, grp_i32, s_idx, l, S, w0, counter):
    """After this split's plane stores are issued: announce arrival and return a wave-uniform i32 that is
    nonzero in exactly the wave that must fold (the last to arrive; possibly several under the tag scheme)."""
    tag = _launch_tag()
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


def _tile_of(pid, MT, S, XG):
    """(split, row tile, N tile) of workgroup ``pid``: AKLR's grouping with XG in place of the 8 XCDs (the
    concatenation's 82 N tiles do not split 8 ways; the tile math is the same)."""
    grp = pid // XG
    rest = grp // S
    return grp % S, rest % MT, (rest // MT) * XG + pid % XG


@functools.lru_cache(maxsize=16)
def _compile_skw_sk3(k: int, W: int, TM: int, TN: int, MT: int, S: int, R: int, b_nt: bool, XG: int = 2):
    """AKLR's _compile_skw_sk (tagged arrival counter) over N_CAT columns with the fold's store routed to the
    three outputs; a TN-wide N tile lies in one of them."""
    n = N_CAT
    counter = True
    THREADS = WARP * W
    FR = TM // 16
    NF = TN // 16
    assert TM % 16 == 0 and TN % 16 == 0 and S > 1
    assert n % TN == 0 and k % (S * W * LINE) == 0 and N_MAIN % TN == 0 and N_IDX % TN == 0
    NB = n // TN
    assert NB % XG == 0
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
    SLOT_WORDS = 2 if counter else 2 * MAX_S
    TILE_F32 = NFRAG * WARP * 4
    SLOT_BASE = MT * NB * S * TILE_F32 * 4
    KERNEL_NAME = f"c4cat_sksk_bf16_{TM}x{TN}_W{W}_S{S}_R{R}_MT{MT}" + ("_bnt" if b_nt else "")

    @fx.struct
    class SkStorage:
        ops: fx.Array[fx.BFloat16, W * WAVE_BYTES // BF16_BYTES, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def sk3_kernel(
        C0: fx.Pointer,
        C1: fx.Pointer,
        C2: fx.Pointer,
        A: fx.Pointer,
        B: fx.Pointer,
        WS: fx.Pointer,
        m: fx.Int32,
    ):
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
        s_idx, m_tile, n_tile = _tile_of(pid, MT, S, XG)
        tile = n_tile * MT + m_tile
        grp_i32 = fx.Index(SLOT_BASE // 4) + (fx.Index(tile) * W + fx.Index(wid)) * SLOT_WORDS
        w0 = _counter_preload(ws_rsrc, grp_i32, counter)
        n0 = n_tile * TN
        m0 = m_tile * TM
        _wave_partials(
            ops_i64, wid, l, a_rsrc, b_rsrc, m0, n0, s_idx * KS, KW, k, TM, TN, R, J, WAVE_BYTES, b_nt
        )

        # each output's rows at or past m fall outside its m-row descriptor, so those stores are dropped
        outs = (
            (make_rsrc(C0, std_arith.MulIOp(m_i64, _i64c(N_MAIN * BF16_BYTES)).result), 0, N_MAIN),
            (make_rsrc(C1, std_arith.MulIOp(m_i64, _i64c(N_IDX * BF16_BYTES)).result), N_MAIN, N_IDX),
            (make_rsrc(C2, std_arith.MulIOp(m_i64, _i64c(N_W * BF16_BYTES)).result), N_MAIN + N_IDX, N_W),
        )
        lr = l % 16
        g = l // 16
        NPW = NFRAG // W
        frags = [fx.Index(wid) + i * W for i in range_constexpr(NPW)]

        def plane_off(sp, f):
            return fx.Index(tile * S + sp) * TILE_F32 + f * (WARP * 4) + fx.Index(l) * 4

        def fold():
            parts = [
                [buffer_load(ws_rsrc, plane_off(sp, f), 4, T.f32, cpol=CPOL_SYS) for sp in range_constexpr(S)]
                for f in frags
            ]
            sums = []
            for i in range_constexpr(NPW):
                sm = parts[i][0]
                for sp in range_constexpr(1, S):
                    sm = std_arith.AddFOp(sm, parts[i][sp]).result
                sums.append(std_arith.TruncFOp(T.vec(4, T.bf16), sm).result)
            for c_rsrc, col0, ld in outs:

                def store(c_rsrc=c_rsrc, col0=col0, ld=ld):
                    for i in range_constexpr(NPW):
                        f = frags[i]
                        a_row = fx.Index(m0) + (f // NF) * 16 + fx.Index(lr)
                        col = fx.Index(n0 - col0) + (f % NF) * 16 + fx.Index(g) * 4
                        buffer_store(sums[i], c_rsrc, a_row * ld + col)

                inside = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sge, fx.Index(n0), fx.Index(col0)),
                    arith.cmpi(arith.CmpIPredicate.slt, fx.Index(n0), fx.Index(col0 + ld)),
                )
                guarded(inside, store)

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
        ok_i = _arrive(WS, ws_rsrc, grp_i32, s_idx, l, S, w0, counter)
        guarded(std_arith.CmpIOp(std_arith.CmpIPredicate.ne, ok_i, _i32c(0)).result, fold)

    @flyc.jit
    def launch_sk3(
        C0: fx.Pointer,
        C1: fx.Pointer,
        C2: fx.Pointer,
        A: fx.Pointer,
        B: fx.Pointer,
        WS: fx.Pointer,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        sk3_kernel._func.__name__ = KERNEL_NAME
        sk3_kernel(C0, C1, C2, A, B, WS, m).launch(
            grid=(MT * NB * S, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        )

    launch_sk3.ws_bytes = SLOT_BASE + MT * NB * W * SLOT_WORDS * 4
    return launch_sk3


# rows up to the key: (W, TM, TN, S, R) of the split-K kernel (measured at N 2624; tests/bench_c4_gemm_cat_sk.py)
_SK_CONFIGS = (
    (16, (1, 16, 32, 8, 6)),
    (32, (1, 32, 32, 8, 6)),
    (48, (1, 48, 32, 4, 6)),
    (64, (1, 64, 32, 4, 3)),
    (96, (2, 48, 32, 4, 3)),
)
MAX_ROWS = 96


def c4_gemm_cat(x: torch.Tensor, wcat: torch.Tensor):
    """(x @ wcat[:2048].T, x @ wcat[2048:2560].T, x @ wcat[2560:].T), bf16, for x [m <= 96, 7168] bf16."""
    m = x.shape[0]
    assert 0 < m <= MAX_ROWS and x.shape[1] == K_CAT and tuple(wcat.shape) == (N_CAT, K_CAT)
    outs = tuple(torch.empty(m, n, dtype=torch.bfloat16, device=x.device) for n in (N_MAIN, N_IDX, N_W))
    stream = fx.Stream(torch._C._cuda_getCurrentRawStream(x.device.index))
    W, TM, TN, S, R = next(cfg for rows, cfg in _SK_CONFIGS if m <= rows)
    MT = (m + TM - 1) // TM
    gemm = _compile_skw_sk3(K_CAT, W, TM, TN, MT, S, R, MT == 1)
    ws = torch.empty(gemm.ws_bytes, dtype=torch.uint8, device=x.device)  # tagged slots: any contents
    _run_compiled(gemm, *(ptr_arg(o) for o in outs), ptr_arg(x), ptr_arg(wcat), ptr_arg(ws), m, stream)
    return outs
