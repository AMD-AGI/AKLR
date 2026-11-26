"""FlyDSL bf16 GEMM out[m, _N] = a[m, _K] @ b[_N, _K]^T without atomics. Small m splits K
across workgroups: the last split waits on the other splits' flagged fp32 partials and sums
them in fixed order before it rounds once to bf16."""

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
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 6144
_K = 7168
_BK = 64  # K elements per pipeline stage

# m upper bound -> (tile_m, tile_n, m_warps, n_warps, stages, split_k, b_cache_policy);
# small m reads B once, so its B loads stream past the caches (nt).
_NT = "sc0 nt"
_CONFIGS = types.MappingProxyType(
    {
        # one producer per narrow tile shortens the fold wait against more splits of wider tiles
        16: (16, 48, 1, 1, 7, 2, _NT),
        32: (32, 48, 2, 1, 7, 2, _NT),
        40: (48, 48, 3, 1, 7, 2, _NT),
        48: (48, 96, 1, 3, 6, 4, _NT),
        64: (64, 96, 2, 3, 6, 4, _NT),
        80: (80, 96, 1, 3, 5, 4, _NT),
        96: (96, 96, 2, 2, 6, 4, _NT),
        112: (128, 96, 2, 3, 4, 4, _NT),
        # two splits of these tiles give every CU one workgroup with less operand traffic
        # than a narrower tile over full K
        960: (224, 192, 2, 4, 3, 2, "sc0"),
        4096: (352, 192, 2, 4, 2, 1, "sc0"),
    }
)
_GROUP_M = 4
_DMA_MODE = "icount"  # 4-wave: "slot" (delivered), "head", "icount"
_RD_SHIFT = 0
_SPREAD8 = 0
_FORCE8 = False
_NOSCHED = False
_FORCE4 = False
_XCDS = 8
_RD_GAP = 2  # 4-wave kernel: MFMAs between fragment reads of a half K step
_RD_OFF = 32  # MFMA of the first read in a half that also issues DMAs
_VMCNT_MAX = 63  # an s_waitcnt vmcnt that waits on no load
_OOB = 0x7FFFFFF0  # buffer offset past every descriptor: the access is dropped

_MAGIC = 0x5A17C0DE
_SPLIT_TAG = 1 << 16
_SC01 = 17  # sc0 | sc1: device-coherent access that bypasses the non-coherent caches
_MAX_POLLS = 1 << 16
_FLAG_LINE = 32  # dwords per tile: one cache line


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


def _rsrc(ptr, nbytes):
    """Buffer descriptor built straight from a raw pointer argument, of nbytes: an int
    or a runtime i64."""
    if isinstance(nbytes, int):
        nbytes = arith.constant(nbytes, type=T.i64)
    addr = fx.Int64(fx.ptrtoint(ptr))
    base = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), fx.arith.unwrap(addr)).result
    return rocdl.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"),
        base,
        fx.arith.unwrap(arith.constant(0, type=T.i16)),
        fx.arith.unwrap(nbytes),
        fx.arith.unwrap(arith.constant((7 << 12) | (4 << 15), type=T.i32)),
    ).result


def _ptr(tensor, dtype):
    return from_c_void_p(dtype, tensor.data_ptr(), assumed_align=16)


def _aux(v):
    return ir.IntegerAttr.get(T.i32, v)


def _bload(res_ty, rsrc, byte_off, aux=0):
    return rocdl_d.RawPtrBufferLoadOp(
        res_ty, rsrc, _as_i32(byte_off), fx.arith.constant(0), aux=_aux(aux)
    ).result


def _bstore(data, rsrc, byte_off, aux=0):
    rocdl_d.RawPtrBufferStoreOp(
        fx.arith.unwrap(data),
        rsrc,
        _as_i32(byte_off),
        fx.arith.constant(0),
        aux=_aux(aux),
    )


def _lds_ptr(addr_i64):
    v = fx.arith.unwrap(addr_i64)
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), v).result


def _gep(base_ptr, byte_offset=None, static_byte_offset=0):
    base_ptr = fx.arith.unwrap(base_ptr)
    i8 = ir.IntegerType.get_signless(8)
    if byte_offset is None:
        return llvm.GEPOp(
            base_ptr.type, base_ptr, [], [int(static_byte_offset)], i8, None
        ).result
    off = fx.arith.unwrap(byte_offset)
    return llvm.GEPOp(base_ptr.type, base_ptr, [off], [-(2**31)], i8, None).result


def _count_ready(rsrc, flag_byte_base, tile, nprod):
    """Count the producer flags of `tile` that hold this call's tag."""
    nvec = (nprod + 3) // 4
    loads = [_bload(T.i32x4, rsrc, flag_byte_base + q * 16, _SC01) for q in range(nvec)]
    magic_t = std_arith.XOrIOp(fx.arith.constant(_MAGIC), _as_i32(tile)).result
    cnt = None
    for sp in range(nprod):
        v = _as_i32(Vector(loads[sp // 4])[sp % 4])
        want = std_arith.XOrIOp(magic_t, fx.arith.constant(sp * _SPLIT_TAG)).result
        eq = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, v, want).result
        c = std_arith.ExtUIOp(T.i32, eq).result
        cnt = c if cnt is None else std_arith.AddIOp(cnt, c).result
    return cnt


def _build(m, BM, BN, WM, WN, STAGES, SPLIT, BPOL):
    n, k = _N, _K
    WAVES = WM * WN
    THREADS = WAVES * 64
    WARP_M = BM // WM
    WARP_N = BN // WN
    MS = WARP_M // 16
    NS = WARP_N // 16
    assert MS * 16 * WM == BM and NS * 16 * WN == BN
    NF = MS * NS
    N_BLOCKS = n // BN
    assert N_BLOCKS * BN == n
    M_BLOCKS = (m + BM - 1) // BM
    TILES = M_BLOCKS * N_BLOCKS
    ks = k // SPLIT
    assert ks * SPLIT == k and ks % _BK == 0
    LOOPS = ks // _BK
    assert LOOPS >= STAGES >= 2
    K_STEPS = _BK // 32
    KV = _BK // 8  # 16-byte vectors per LDS row
    # 16-byte chunks per tile; the last pass may cover only the first waves
    A_CH = BM * KV
    B_CH = BN * KV
    C_CH = BM * BN // 8
    A_DMA = (A_CH + THREADS - 1) // THREADS
    B_DMA = (B_CH + THREADS - 1) // THREADS
    C_VECS = (C_CH + THREADS - 1) // THREADS
    for ch in (A_CH, B_CH) + ((C_CH,) if SPLIT == 1 else ()):
        assert ch % 64 == 0 and ch >= THREADS
    A_TAIL = (A_CH - (A_DMA - 1) * THREADS) // 64  # waves issuing the last pass
    B_TAIL = (B_CH - (B_DMA - 1) * THREADS) // 64
    # vmcnt is per wave: wait on the fewest loads any wave issues per stage
    WAIT = A_DMA - (A_TAIL < WAVES) + B_DMA - (B_TAIL < WAVES)
    assert (STAGES - 2) * (A_DMA + B_DMA) < 63
    C_XV = BN // 8
    NPROD = SPLIT - 1
    assert NPROD < _FLAG_LINE
    part_numel = NPROD * TILES * BM * BN
    flag_base_bytes = part_numel * 4
    ws_numel = part_numel + TILES * _FLAG_LINE if SPLIT > 1 else 0

    AS_ELEMS = STAGES * BM * _BK
    BS_ELEMS = STAGES * BN * _BK
    CS_ELEMS = BM * BN

    # The A/B pipeline and the C staging tile are live at disjoint times: one
    # LDS array holds both.
    LDS_ELEMS = max(AS_ELEMS + BS_ELEMS, CS_ELEMS)

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n6144_k7168_hgemm(
        A: fx.Pointer, B: fx.Pointer, C: fx.Pointer, W: fx.Pointer
    ):
        bf16x8 = fx.Vector.make_type(8, fx.BFloat16)
        a_rsrc = _rsrc(A, m * k * 2)
        b_rsrc = _rsrc(B, n * k * 2)
        c_rsrc = _rsrc(C, m * n * 2)
        lds = fx.SharedAllocator().allocate(SharedStorage)
        a_lds_ptr = lds.buf.peek().ptr
        b_lds_ptr = a_lds_ptr + fx.Int64(AS_ELEMS)
        c_lds_ptr = a_lds_ptr
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = fx.Int64(fx.ptrtoint(b_lds_ptr))

        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        bid = fx.block_idx.x
        s_idx = fx.block_idx.y
        if const_expr(SPLIT == 1):
            # workgroups dispatch round-robin over the XCDs: give each XCD a contiguous
            # run of tiles, walked in column-major groups of block rows, so the tiles it
            # runs at once share a few A rows and B columns in its L2
            x_q, x_r = TILES // _XCDS, TILES % _XCDS
            xcd = bid % _XCDS
            logical = xcd * x_q + arith.select(xcd < x_r, xcd, x_r) + bid // _XCDS
            g_id = logical // (_GROUP_M * N_BLOCKS)
            g_in = logical % (_GROUP_M * N_BLOCKS)
            first_m = g_id * _GROUP_M
            if const_expr(M_BLOCKS % _GROUP_M == 0):
                block_m = first_m + g_in % _GROUP_M
                block_n = g_in // _GROUP_M
            else:
                g_sz = arith.select(
                    fx.Int32(first_m + _GROUP_M) <= fx.Int32(M_BLOCKS),
                    fx.Int32(_GROUP_M),
                    fx.Int32(M_BLOCKS - first_m),
                )
                block_m = first_m + g_in % g_sz
                block_n = g_in // g_sz
        else:
            block_m = bid // N_BLOCKS
            block_n = bid % N_BLOCKS
        m_off = block_m * BM
        n_off = block_n * BN
        ks_begin = _as_i32(s_idx * ks)

        def kpos(j):
            return ks_begin + _as_i32(fx.Int32(j) * _BK)

        warp_m = wid // WN * WARP_M
        warp_n = wid % WN * WARP_N
        frag_r = lane % 16
        frag_k = lane // 16 * 8

        warp_offset = rocdl.readfirstlane(
            T.i64, arith.index_cast(T.i64, fx.Index(wid) * fx.Index(64 * 16))
        )
        wid_s = None
        if const_expr(A_TAIL < WAVES or B_TAIL < WAVES):
            wid_s = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(wid)))

        def barrier(vmcnt):
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier",
                "",
                has_side_effects=True,
            )

        _q = {"on": False, "ops": []}

        def dma_now(rsrc, lds_ptr, goff, pol="sc0"):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, goff, rsrc],
                f"s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen {pol} lds",
                "s,v,s",
                has_side_effects=True,
            )

        def dma(rsrc, lds_ptr, goff, pol="sc0"):
            if const_expr(_SPREAD8 > 0 and _q["on"]):
                _q["ops"].append(functools.partial(dma_now, rsrc, lds_ptr, goff, pol))
            else:
                dma_now(rsrc, lds_ptr, goff, pol)

        def dma_tile(
            rsrc, lds_i64, rows, row_off, row_lim, count, tail, k_off, stage, pol="sc0"
        ):
            lds_p = None
            for ii in range_constexpr(count):
                gtid = THREADS * ii + tid
                r = gtid // KV
                col_bytes = (gtid % KV * 16) ^ (r % KV * 16)
                row = row_off + r
                if const_expr(row_lim is not None):
                    row = arith.select(
                        arith.cmpi(
                            arith.CmpIPredicate.ult, fx.Index(row), fx.Index(row_lim)
                        ),
                        fx.Index(row),
                        fx.Index(0),
                    )
                goff = (
                    _as_i32(fx.Index(row) * fx.Index(k * 2))
                    + _as_i32(k_off * 2)
                    + _as_i32(col_bytes)
                )
                if const_expr(lds_p is None):
                    base = lds_i64 + fx.Int64(
                        arith.index_cast(
                            T.i64, fx.Index(stage) * fx.Index(rows * _BK * 2)
                        )
                    )
                    lds_p = _gep(_lds_ptr(base), warp_offset)
                else:
                    lds_p = _gep(lds_p, static_byte_offset=THREADS * 16)
                if const_expr(ii == count - 1 and tail < WAVES):
                    if wid_s < fx.Int32(tail):
                        dma_now(rsrc, lds_p, goff, pol)
                else:
                    dma(rsrc, lds_p, goff, pol)

        def dma_a(k_off, stage):
            dma_tile(a_rsrc, a_lds_i64, BM, m_off, m, A_DMA, A_TAIL, k_off, stage)

        def dma_b(k_off, stage):
            dma_tile(
                b_rsrc, b_lds_i64, BN, n_off, None, B_DMA, B_TAIL, k_off, stage, BPOL
            )

        def lds_frag(base_ptr, rows, stage, row, kcol):
            col_bytes = (kcol * 2) ^ (row % KV * 16)
            off = (
                fx.Int64(stage) * (rows * _BK)
                + fx.Int64(row) * _BK
                + fx.Int64(col_bytes // 2)
            )
            return fx.ptr_load(base_ptr + off, result_type=bf16x8)

        def compute(stage, frags):
            s = fx.Index(stage)
            out = [x for x in frags]
            for kk in range_constexpr(K_STEPS):
                kcol = kk * 32 + frag_k
                b_fr = [
                    lds_frag(b_lds_ptr, BN, s, warp_n + j * 16 + frag_r, kcol)
                    for j in range_constexpr(NS)
                ]
                a_fr = [
                    lds_frag(a_lds_ptr, BM, s, warp_m + i * 16 + frag_r, kcol)
                    for i in range_constexpr(MS)
                ]
                rocdl.sched_barrier(0)
                for i in range_constexpr(MS):
                    for j in range_constexpr(NS):
                        out[i * NS + j] = rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32),
                            [a_fr[i], b_fr[j], out[i * NS + j], 0, 0, 0],
                        )
                        if const_expr(_SPREAD8 > 0 and (i * NS + j + 1) % _SPREAD8 == 0 and _q["ops"]):
                            _q["ops"].pop(0)()
                            rocdl.sched_barrier(0)
            for op in _q["ops"]:
                op()
            _q["ops"].clear()
            return out

        def hot_loop_scheduler():
            for _ in range_constexpr(B_DMA + A_DMA):
                rocdl.sched_vmem(1)
            for _ in range_constexpr(K_STEPS):
                for _ in range_constexpr(NS + MS):
                    rocdl.sched_dsrd(1)
                for _ in range_constexpr(MS):
                    rocdl.sched_mfma(NS)
            rocdl.sched_barrier(0)

        def mainloop():
            for st in range_constexpr(STAGES - 1):
                dma_b(kpos(st), st)
                dma_a(kpos(st), st)
            rocdl.sched_barrier(0)

            acc0 = [arith.constant_vector(0.0, T.vec(4, T.f32))] * NF
            init_state = [fx.Int32(0), arith.constant(0, index=True)] + acc0
            for bki, state in range(0, LOOPS - (STAGES - 1), 1, init=init_state):
                k_offset = state[0]
                cur = fx.Index(state[1])
                frags = state[2:]
                nxt = (cur + 1) % STAGES
                wst = (cur + STAGES - 1) % STAGES
                barrier((STAGES - 2) * WAIT)
                _q["on"] = True
                dma_b(kpos(k_offset + (STAGES - 1)), wst)
                dma_a(kpos(k_offset + (STAGES - 1)), wst)
                _q["on"] = False
                new = compute(cur, frags)
                if const_expr(_SPREAD8 == 0 and not _NOSCHED):
                    hot_loop_scheduler()
                else:
                    rocdl.sched_barrier(0)
                results = yield [k_offset + fx.Int32(1), nxt] + new
            cur = fx.Index(results[1])
            m_frags = results[2:]
            for st in range_constexpr(STAGES - 1):
                barrier((STAGES - 2 - st) * WAIT)
                m_frags = compute(cur, m_frags)
                cur = (cur + 1) % STAGES
            return m_frags

        c_frags = mainloop()

        def store_c(frags):
            gpu.barrier()
            c_m = lane // 16 * 4
            c_n = lane % 16
            for i in range_constexpr(MS):
                for j in range_constexpr(NS):
                    cast = Vector(frags[i * NS + j]).to(fx.BFloat16)
                    for e in range_constexpr(4):
                        row = warp_m + i * 16 + c_m + e
                        col = warp_n + j * 16 + c_n
                        fx.ptr_store(cast[e], c_lds_ptr + fx.Int64(row * BN + col))
            gpu.barrier()
            for i in range_constexpr(C_VECS):
                g = THREADS * i + tid
                r = g // C_XV
                cc = g % C_XV * 8
                row = m_off + r
                if const_expr(i == C_VECS - 1 and C_CH % THREADS != 0):
                    row = arith.select(g < fx.Int32(C_CH), fx.Int32(row), fx.Int32(m))
                if row < fx.Int32(m):
                    v = fx.ptr_load(
                        c_lds_ptr + fx.Int64(r * BN + cc), result_type=bf16x8
                    )
                    _bstore(v, c_rsrc, (row * n + n_off + cc) * 2)

        if const_expr(SPLIT == 1):
            store_c(c_frags)
        else:
            w_rsrc = _rsrc(W, ws_numel * 4)
            # fragment-major partials: (split, tile, wave, frag, lane), one accumulator each
            frag_base = (bid * WAVES + wid) * NF
            flag_bytes = flag_base_bytes + bid * (_FLAG_LINE * 4)
            if s_idx == fx.Int32(NPROD):
                nready = fx.Int32(_count_ready(w_rsrc, flag_bytes, bid, NPROD))
                polls = fx.Int32(0)
                while (nready != fx.Int32(NPROD)) & (polls < fx.Int32(_MAX_POLLS)):
                    rocdl_d.s_sleep(1)
                    nready = fx.Int32(_count_ready(w_rsrc, flag_bytes, bid, NPROD))
                    polls = polls + fx.Int32(1)
                ready = std_arith.CmpIOp(
                    std_arith.CmpIPredicate.eq,
                    _as_i32(nready),
                    fx.arith.constant(NPROD),
                ).result
                nan4 = fx.arith.unwrap(fx.constant_vector(float("nan"), T.f32x4))
                sums = []
                for f in range_constexpr(NF):
                    tot = None
                    live = None
                    if const_expr(M_BLOCKS * BM > m):
                        live = m_off + warp_m + (
                            f // NS
                        ) * 16 + lane // 16 * 4 < fx.Int32(m)
                    for sp in range_constexpr(NPROD):
                        off = (
                            ((sp * TILES * WAVES * NF) + frag_base + f) * 64 + lane
                        ) * 16
                        if const_expr(live is not None):
                            off = arith.select(live, fx.Int32(off), fx.Int32(_OOB))
                        v = Vector(_bload(T.f32x4, w_rsrc, off, _SC01))
                        tot = v if tot is None else tot + v
                    tot = tot + Vector(c_frags[f])
                    sums.append(
                        Vector(
                            std_arith.SelectOp(ready, fx.arith.unwrap(tot), nan4).result
                        )
                    )
                # bf16 straight from the fragments: no LDS staging, no barriers
                for f in range_constexpr(NF):
                    cast = sums[f].to(fx.BFloat16)
                    r0 = m_off + warp_m + (f // NS) * 16 + lane // 16 * 4
                    col = n_off + warp_n + (f % NS) * 16 + lane % 16
                    for e in range_constexpr(4):
                        row = r0 + e
                        coff = arith.select(
                            row < fx.Int32(m),
                            fx.Int32((row * n + col) * 2),
                            fx.Int32(_OOB),
                        )
                        _bstore(cast[e], c_rsrc, coff)
                if tid < fx.Int32(NPROD):
                    _bstore(fx.Int32(0), w_rsrc, flag_bytes + tid * 4, _SC01)
            else:
                for f in range_constexpr(NF):
                    off = (
                        (s_idx * (TILES * WAVES * NF) + frag_base + f) * 64 + lane
                    ) * 16
                    if const_expr(M_BLOCKS * BM > m):
                        live = m_off + warp_m + (
                            f // NS
                        ) * 16 + lane // 16 * 4 < fx.Int32(m)
                        off = arith.select(live, fx.Int32(off), fx.Int32(_OOB))
                    _bstore(Vector(c_frags[f]), w_rsrc, off, _SC01)
                rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                if tid == fx.Int32(0):
                    tag = std_arith.XOrIOp(
                        fx.arith.constant(_MAGIC), _as_i32(s_idx * _SPLIT_TAG + bid)
                    ).result
                    _bstore(tag, w_rsrc, flag_bytes + s_idx * 4, _SC01)

    @flyc.jit
    def launch(
        A: fx.Pointer, B: fx.Pointer, C: fx.Pointer, W: fx.Pointer, stream: fx.Stream
    ):
        gemm_n6144_k7168_hgemm(A, B, C, W).launch(
            grid=(TILES, SPLIT, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch, ws_numel


# m past _CONFIGS: m upper bound -> (tile_m, tile_n, column blocks per group) of _build4
_CONFIGS4 = types.MappingProxyType(
    {
        12288: (224, 256, 6),  # shorter tiles fill the last round of CUs better
        1 << 30: (256, 256, 6),
    }
)

_C_AUX = 2  # nt C stores: written tiles do not evict A and B panels still in use
_CUS = 256  # compute units of an MI355X: the persistent grid


def _dma_slot(q, nd, total, rd0, nr):
    """MFMA slot after which DMA q of nd goes."""
    if _DMA_MODE == "head":
        return 0
    if _DMA_MODE == "icount":
        # even over the instruction stream (MFMAs and fragment reads), not over the MFMAs
        stream = []
        reads = {min(rd0 + i * _RD_GAP, total - 1) for i in range(nr)}
        for t in range(total):
            stream.append(t)
            stream += [t] * sum(1 for i in range(nr) if min(rd0 + i * _RD_GAP, total - 1) == t)
        return stream[q * len(stream) // nd]
    return q * (total // nd)


def _build4(m, BM, BN, GROUP_N):
    """Four waves, each owning a WARP_M x WARP_N block with its accumulators in AGPRs.
    Two LDS stages; one barrier per K step, between its two halves, so the next stage's
    first fragments load under this step's MFMAs."""
    n, k = _N, _K
    WM = WN = 2
    THREADS = WM * WN * 64
    WARP_M = BM // WM
    WARP_N = BN // WN
    MS = WARP_M // 16
    NS = WARP_N // 16
    NF = MS * NS
    N_BLOCKS = n // BN
    assert N_BLOCKS * BN == n and N_BLOCKS % GROUP_N == 0
    M_BLOCKS = (m + BM - 1) // BM
    TILES = M_BLOCKS * N_BLOCKS
    # tiles that fill whole rounds of CUs run on a persistent grid, where a tile's last
    # K step loads the next tile's first stage so it streams in under the epilogue
    PERSISTENT = TILES % _CUS == 0
    GRID = _CUS if PERSISTENT else TILES
    LOOPS = k // _BK
    assert LOOPS % 2 == 0 and LOOPS >= 4
    KV = _BK // 8
    A_CH = BM * KV
    B_CH = BN * KV
    assert A_CH % THREADS == 0 and B_CH % THREADS == 0
    A_DMA = A_CH // THREADS
    B_DMA = B_CH // THREADS
    AS_ELEMS = 2 * BM * _BK
    BS_ELEMS = 2 * BN * _BK
    EP_F = 3  # fragment rows per epilogue pass
    CP = WARP_N + 8  # staging pitch: 16-byte aligned rows, banks shifted per row
    assert EP_F * 16 * CP <= min(BM, BN) * _BK // 2

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, AS_ELEMS + BS_ELEMS, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n6144_k7168_hgemm(
        A: fx.Pointer, B: fx.Pointer, C: fx.Pointer, W: fx.Pointer
    ):
        # an AGPR use keeps LLVM from inferring the kernel needs none, so the
        # accumulators may live in AGPRs
        llvm.InlineAsmOp(
            None, [], "v_accvgpr_write_b32 a255, 0", "~{a255}", has_side_effects=True
        )
        bf16x8 = fx.Vector.make_type(8, fx.BFloat16)
        lds = fx.SharedAllocator().allocate(SharedStorage)
        a_lds_ptr = lds.buf.peek().ptr
        b_lds_ptr = a_lds_ptr + fx.Int64(AS_ELEMS)
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = fx.Int64(fx.ptrtoint(b_lds_ptr))
        c_rsrc = _rsrc(C, m * n * 2)

        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        bid = fx.block_idx.x
        x_q, x_r = TILES // _XCDS, TILES % _XCDS

        def tile_of(vb):
            """(m_off, n_off) of virtual block vb: XCD-major, then groups of GROUP_N
            column blocks walked row by row."""
            xcd = vb % _XCDS
            logical = xcd * x_q + (xcd < x_r).select(xcd, x_r) + vb // _XCDS
            g_id = logical // (GROUP_N * M_BLOCKS)
            g_in = logical % (GROUP_N * M_BLOCKS)
            block_n = g_id * GROUP_N + g_in % GROUP_N
            block_m = g_in // GROUP_N
            return block_m * BM, block_n * BN

        def rsrcs(valid):
            """Operand descriptors; an invalid tile's are empty, so its loads drop."""
            if const_expr(valid is None):
                return _rsrc(A, m * k * 2), _rsrc(B, n * k * 2)
            return (
                _rsrc(A, valid.select(fx.Int64(m * k * 2), fx.Int64(0))),
                _rsrc(B, valid.select(fx.Int64(n * k * 2), fx.Int64(0))),
            )

        warp_m = wid // WN * WARP_M
        warp_n = wid % WN * WARP_N
        frag_r = lane % 16
        frag_k = lane // 16 * 8

        warp_offset = rocdl.readfirstlane(T.i64, fx.Int64(wid) * (64 * 16))

        def barrier(vmcnt):
            rocdl.sched_barrier(0)
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({vmcnt}) lgkmcnt(0)\n\ts_barrier",
                "",
                has_side_effects=True,
            )
            rocdl.sched_barrier(0)

        def dma(rsrc, lds_ptr, goff):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, goff, rsrc],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen sc0 lds",
                "s,v,s",
                has_side_effects=True,
            )

        def dma_ops(rsrc, lds_i64, rows, row_off, row_lim, count, kstep, stage):
            """One closure per 16-byte DMA instruction of one operand's stage."""
            ops = []
            for ii in range_constexpr(count):

                def op(ii=ii):
                    gtid = THREADS * ii + tid
                    r = gtid // KV
                    col_bytes = (gtid % KV * 16) ^ (r % KV * 16)
                    row = row_off + r
                    if const_expr(row_lim is not None):
                        row = (row < row_lim).select(row, 0)
                    goff = row * (k * 2) + fx.Int32(kstep) * (_BK * 2) + col_bytes
                    base = lds_i64 + fx.Int64(
                        stage * rows * _BK * 2 + ii * THREADS * 16
                    )
                    lds_p = _gep(_lds_ptr(base), warp_offset)
                    dma(rsrc, lds_p, _as_i32(goff))

                ops.append(op)
            return ops

        def dma_stage(kstep, stage, tile):
            m_off, n_off, a_rsrc, b_rsrc = tile
            a_lim = m if M_BLOCKS * BM > m else None
            return dma_ops(
                b_rsrc, b_lds_i64, BN, n_off, None, B_DMA, kstep, stage
            ) + dma_ops(a_rsrc, a_lds_i64, BM, m_off, a_lim, A_DMA, kstep, stage)

        def lds_frag(base_ptr, rows, stage, row, kcol):
            col_bytes = (kcol * 2) ^ (row % KV * 16)
            off = (
                fx.Int64(stage * rows * _BK)
                + fx.Int64(row) * _BK
                + fx.Int64(col_bytes // 2)
            )
            return fx.ptr_load(base_ptr + off, result_type=bf16x8)

        def read_ops(stage, kk):
            """Fragment reads of one 32-wide half: B columns, then A rows in the
            order the MFMAs consume them."""
            kcol = kk * 32 + frag_k
            ops = []
            for j in range_constexpr(NS):
                ops.append(
                    lambda j=j: lds_frag(
                        b_lds_ptr, BN, stage, warp_n + j * 16 + frag_r, kcol
                    )
                )
            for i in range_constexpr(MS):
                ops.append(
                    lambda i=i: lds_frag(
                        a_lds_ptr, BM, stage, warp_m + i * 16 + frag_r, kcol
                    )
                )
            return ops

        def mfma_half(acc, frags, reads, dmas):
            """MS*NS MFMAs on one half's fragments (B then A), with the next reads
            and the DMAs spread evenly between them in emission order."""
            b_fr = frags[:NS]
            a_fr = frags[NS:]
            out = list(acc)
            res = []
            total = MS * NS
            slots = {}
            rd0 = (_RD_OFF if dmas else 0) + (_RD_SHIFT if dmas else 0)
            for q in range_constexpr(len(reads)):
                slots.setdefault(min(rd0 + q * _RD_GAP, total - 1), []).append(
                    (reads[q], True)
                )
            for q in range_constexpr(len(dmas)):
                slots.setdefault(_dma_slot(q, len(dmas), total, rd0, len(reads)), []).append((dmas[q], False))
            for t in range_constexpr(total):
                i = t // NS
                j = t % NS
                out[i * NS + j] = rocdl.mfma_f32_16x16x32_bf16(
                    T.vec(4, T.f32), [b_fr[j], a_fr[i], out[i * NS + j], 0, 0, 0]
                )
                for op, keep in slots.get(t, []):
                    r = op()
                    if const_expr(keep):
                        res.append(r)
                # a fence every two MFMAs keeps each read and DMA beside its slot
                if const_expr(t % 2 == 1):
                    rocdl.sched_barrier(0)
            return out, res

        def step(acc, f0, stage, kstep, dmas_of, read_next):
            """K step `kstep` from LDS stage `stage`, entered with its first half's
            fragments f0. Returns the accumulators and the next step's f0."""
            acc, f1 = mfma_half(acc, f0, read_ops(stage, 1), [])
            # every wave's reads of this stage are done and the other stage has landed
            barrier(0)
            dmas = dmas_of() if dmas_of is not None else []
            reads = read_ops(1 - stage, 0) if read_next else []
            acc, nf0 = mfma_half(acc, f1, reads, dmas)
            return acc, nf0

        # this wave's private C staging: its half of the second stage of A or B
        stage_base = (wid < WM).select(
            wid * (BM * _BK // 2) + BM * _BK,
            (wid - WM) * (BN * _BK // 2) + AS_ELEMS + BN * _BK,
        )
        c_lds_ptr = a_lds_ptr + fx.Int64(stage_base)

        m0_off, n0_off = tile_of(bid)
        first = (m0_off, n0_off) + rsrcs(None)
        for op in dma_stage(0, 0, first):
            op()
        for op in dma_stage(1, 1, first):
            op()
        for t in range(0, TILES // GRID, 1):
            vb = bid + t * GRID
            m_off, n_off = tile_of(vb)
            cur = (m_off, n_off) + rsrcs(None)
            last_dmas = None
            if const_expr(PERSISTENT):
                vn = vb + GRID
                nm_off, nn_off = tile_of(vn)
                nxt = (nm_off, nn_off) + rsrcs(vn < fx.Int32(TILES))
                last_dmas = functools.partial(dma_stage, 0, 0, nxt)
            barrier(A_DMA + B_DMA)
            f0 = [op() for op in read_ops(0, 0)]
            acc = [arith.constant_vector(0.0, T.vec(4, T.f32))] * NF
            nfr = MS + NS
            init_state = [fx.Int32(0)] + acc + f0
            for _it, state in range(0, LOOPS // 2 - 1, 1, init=init_state):
                kb = state[0]
                acc = state[1 : 1 + NF]
                f0 = state[1 + NF :]
                acc, f0 = step(
                    acc,
                    f0,
                    0,
                    kb,
                    lambda kb=kb, cur=cur: dma_stage(kb + 2, 0, cur),
                    True,
                )
                acc, f0 = step(
                    acc,
                    f0,
                    1,
                    kb + fx.Int32(1),
                    lambda kb=kb, cur=cur: dma_stage(kb + fx.Int32(3), 1, cur),
                    True,
                )
                results = yield [kb + fx.Int32(2)] + acc + f0
            kb = results[0]
            acc = results[1 : 1 + NF]
            f0 = results[1 + NF : 1 + NF + nfr]
            acc, f0 = step(acc, f0, 0, kb, None, True)
            # both stages are free past this barrier: the next tile's first stage loads
            acc, _ = step(acc, f0, 1, kb + fx.Int32(1), last_dmas, False)

            c_r = lane % 16
            c_c = lane // 16 * 4
            for p in range_constexpr((MS + EP_F - 1) // EP_F):
                i0 = p * EP_F
                i1 = min(MS, i0 + EP_F)
                for i in range_constexpr(i0, i1):
                    for j in range_constexpr(NS):
                        cast = Vector(acc[i * NS + j]).to(fx.BFloat16)
                        lrow = (i - i0) * 16 + c_r
                        lcol = j * 16 + c_c
                        fx.ptr_store(cast, c_lds_ptr + fx.Int64(lrow * CP + lcol))
                for q in range_constexpr((i1 - i0) * 16 * WARP_N // (64 * 8)):
                    r = q * 4 + lane // 16
                    cc = lane % 16 * 8
                    v = fx.ptr_load(
                        c_lds_ptr + fx.Int64(r * CP + cc), result_type=bf16x8
                    )
                    row = m_off + warp_m + i0 * 16 + r
                    off = (row * n + n_off + warp_n + cc) * 2
                    if const_expr(M_BLOCKS * BM > m):
                        off = (row < fx.Int32(m)).select(off, _OOB)
                    _bstore(v, c_rsrc, off, _C_AUX)
            if const_expr(PERSISTENT):
                # every wave has read its staged C back before the second stage refills
                barrier(_VMCNT_MAX)
                for op in dma_stage(1, 1, nxt):
                    op()

    @flyc.jit
    def launch(
        A: fx.Pointer, B: fx.Pointer, C: fx.Pointer, W: fx.Pointer, stream: fx.Stream
    ):
        gemm_n6144_k7168_hgemm(A, B, C, W).launch(
            grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch, 0


@functools.cache
def _compiled(m, device):
    """Compile the kernel for this m once, with its four pointer arguments (eight dwords)
    preloaded into user SGPRs so the first DMA need not wait on kernarg loads."""
    opts = {"amdgpu-kernarg-preload-count": 8}
    if (m > max(_CONFIGS) or _FORCE4) and not _FORCE8:
        launch, ws_numel = _build4(m, *_CONFIGS4[min(b for b in _CONFIGS4 if m <= b)])
        opts["amdgpu-mfma-vgpr-form"] = False  # accumulators in AGPRs
    else:
        launch, ws_numel = _build(
            m, *_CONFIGS[min([bound for bound in _CONFIGS if m <= bound] or [max(_CONFIGS)])]
        )
    a_ex = torch.empty((m, _K), device=device, dtype=torch.bfloat16)
    b_ex = torch.empty((_N, _K), device=device, dtype=torch.bfloat16)
    c_ex = torch.empty((m, _N), device=device, dtype=torch.bfloat16)
    w_ex = torch.empty((max(ws_numel, 1),), device=device, dtype=torch.float32)
    compiled = flyc.compile[{"llvm_options": opts}](
        launch,
        _ptr(a_ex, fx.BFloat16),
        _ptr(b_ex, fx.BFloat16),
        _ptr(c_ex, fx.BFloat16),
        _ptr(w_ex, fx.Float32),
        fx.Stream(torch.cuda.current_stream(device)),
    )
    return compiled, ws_numel


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("gemm_n6144_k7168 expects trans_b=True and no bias")
    compiled, ws_numel = _compiled(a.shape[0], a.device)
    # split-K-1 kernels never read the workspace argument
    ws = (
        torch.empty((ws_numel,), dtype=torch.float32, device=a.device)
        if ws_numel
        else out
    )
    compiled(
        _ptr(a, fx.BFloat16),
        _ptr(b, fx.BFloat16),
        _ptr(out, fx.BFloat16),
        _ptr(ws, fx.Float32),
        fx.Stream(torch.cuda.current_stream(a.device)),
    )
