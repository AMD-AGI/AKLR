"""FlyDSL split-K bf16 GEMM out = a @ b^T: each split publishes shared-exponent partials of its
tile and counts itself in, and the last to arrive sums them in split order, so no workgroup waits
for another. Other m run the library GEMM, on a fixed hipBLASLt solution where one is listed.
"""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import math as math_d
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl._mlir.dialects import vector as vector_d
from flydsl.compiler import from_c_void_p
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 6144
_K = 16384
_BK = 64  # K elements per pipeline stage

_NT = "sc0 nt"  # B is read once at these m: stream it past the caches
# m -> (tile_m, tile_n, m_warps, n_warps, a_stages, b_stages, split_k, b_cache_policy); B's
# ring is the deepest that fits in LDS and each grid fills the CUs once
_CONFIGS = types.MappingProxyType(
    {
        256: (256, 192, 4, 2, 2, 4, 8, _NT),
        512: (256, 192, 4, 2, 2, 4, 4, _NT),
    }
)
# m -> stages per K chunk: split s takes K chunks s, s + SPLIT, ... (a chunk may be the
# split's whole K range)
_K_CHUNK = types.MappingProxyType({256: 32, 512: 16})
# m -> XCD groups that share K: each XCD runs one group's splits, so its L2 fetches only
# that share of A; a tile's splits then span XCDs, so its hand-off is device-scope
_K_GROUPS = types.MappingProxyType({256: 2, 512: 2})
# m whose second wave group runs its K steps half a step behind the first
_SHIFT = frozenset({256, 512})  # check variant: shift schedule changed
_XCDS = 8

_SC01 = 17  # sc0 | sc1: device-coherent access that bypasses the non-coherent caches
_CTR_LINE = 32  # dwords per arrival counter: one cache line each
# Per-call counter workspace, zeroed before the GEMM launch.
_COUNTER_BYTES = 512 * _CTR_LINE * 4
_FOLD_BATCH = 4  # fragments whose partials the fold loads at once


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


def _c32(v):
    return fx.arith.constant(v)


_RNE_MAGIC = 12582912.0  # 1.5 * 2**23: adding it rounds |x| < 2**22 to an integer (RNE)


def _f32c(v):
    return std_arith.ConstantOp(T.f32, ir.FloatAttr.get(T.f32, v)).result


def _splat4(x):
    return vector_d.BroadcastOp(T.f32x4, x).result


def _pack16e(v4):
    """Pack four floats into two words: 14-bit signed integers q on one shared power-of-two
    scale whose exponent field t, set from the largest magnitude, inverts it exactly. Word 0
    holds q0, q1, then t's low nibble; word 1 t's high nibble, then q2, q3."""
    v4 = fx.arith.unwrap(v4)
    vec = Vector(v4)
    xs = [fx.arith.unwrap(vec[e]) for e in range(4)]
    # check variant (gemm/correctness.md section 7, E21): the same max of |x| as inline asm, which the
    # compiler's MFMA hazard model does not see
    m3 = llvm.InlineAsmOp(
        T.f32, [xs[0], xs[1], xs[2]], "v_max3_f32 $0, |$1|, |$2|, |$3|", "=v,v,v,v", has_side_effects=False
    ).result
    mag = llvm.InlineAsmOp(
        T.f32, [m3, xs[3]], "v_max_f32_e64 $0, $1, |$2|", "=v,v,v", has_side_effects=False
    ).result
    ex = std_arith.ShRUIOp(std_arith.BitcastOp(T.i32, mag).result, _c32(23)).result
    t = std_arith.MaxSIOp(std_arith.SubIOp(ex, _c32(11)).result, _c32(0)).result
    mult = std_arith.BitcastOp(
        T.f32, std_arith.ShLIOp(std_arith.SubIOp(_c32(254), t).result, _c32(23)).result
    ).result
    # x * mult is exact: one fma rounds it to an integer (RNE) in the low mantissa bits
    y = math_d.fma(v4, _splat4(mult), _splat4(_f32c(_RNE_MAGIC)))
    yi = std_arith.BitcastOp(T.vec(4, T.i32), y).result
    q = [
        vector_d.ExtractOp(yi, static_position=[e], dynamic_position=[]).result
        for e in range(4)
    ]

    def bfi(mask, a, b):
        return std_arith.OrIOp(
            std_arith.AndIOp(a, _c32(mask)).result,
            std_arith.AndIOp(b, _c32(~mask & 0xFFFFFFFF)).result,
        ).result

    def shl(a, c):
        return std_arith.ShLIOp(a, _c32(c)).result

    d0 = bfi(0x0FFFFFFF, bfi(0x3FFF, q[0], shl(q[1], 14)), shl(t, 28))
    d1 = bfi(
        0xF,
        std_arith.ShRUIOp(t, _c32(4)).result,
        bfi(0x3FFF0, shl(q[2], 4), shl(q[3], 18)),
    )
    return vector_d.FromElementsOp(T.vec(2, T.i32), [d0, d1]).result


def _unpack16e_acc(d2, tot):
    """tot plus the four values _pack16e packed (the values alone when tot is None); q times
    its scale is exact, so the fma rounds once, as the add would."""
    d = [
        vector_d.ExtractOp(d2, static_position=[i], dynamic_position=[]).result
        for i in range(2)
    ]
    al = llvm.InlineAsmOp(
        T.i32,
        [d[1], d[0]],
        "v_alignbit_b32 $0, $1, $2, 5",
        "=v,v,v",
        has_side_effects=False,
    ).result
    inv = std_arith.BitcastOp(
        T.f32, std_arith.AndIOp(al, _c32(0x7F800000)).result
    ).result

    def field(w, off):
        x = std_arith.ShLIOp(w, _c32(32 - 14 - off)).result
        x = std_arith.ShRSIOp(x, _c32(18)).result
        return std_arith.SIToFPOp(T.f32, x).result

    qs = [field(d[0], 0), field(d[0], 14), field(d[1], 4), field(d[1], 18)]
    qv = vector_d.FromElementsOp(T.f32x4, qs).result
    if tot is None:
        return Vector(std_arith.MulFOp(qv, _splat4(inv)).result)
    return Vector(math_d.fma(qv, _splat4(inv), fx.arith.unwrap(tot)))


def _issue_plan(loops, sa, sb):
    """Program order of the A/B stage loads: the prologue, then one group per step. A is
    issued first, so with a shallower A ring the wait for A(t) leaves B(t + 1) in flight.
    """

    def group(ia, ib):
        g = []
        if ia is not None and ia < loops:
            g.append(("a", ia))
        if ib is not None and ib < loops:
            g.append(("b", ib))
        return g

    pro = []
    for i in range(max(sa, sb) - 1):
        pro += group(i if i < sa - 1 else None, i if i < sb - 1 else None)
    steps = [group(t + sa - 1, t + sb - 1) for t in range(loops)]
    return pro, steps


def _build(m, BM, BN, WM, WN, SA, SB, SPLIT, BPOL, KINT, KGROUPS, SHIFT):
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
    M_BLOCKS = m // BM
    assert M_BLOCKS * BM == m
    TILES = M_BLOCKS * N_BLOCKS
    ks = k // SPLIT
    assert ks * SPLIT == k and ks % _BK == 0
    LOOPS = ks // _BK
    assert LOOPS % KINT == 0
    SMAX = max(SA, SB)
    assert LOOPS >= SMAX + 2 and min(SA, SB) >= 2
    K_STEPS = _BK // 32
    KV = _BK // 8  # 16-byte vectors per LDS row
    A_DMA = BM * KV // THREADS
    B_DMA = BN * KV // THREADS
    assert A_DMA * THREADS == BM * KV and B_DMA * THREADS == BN * KV
    N_LD = {"a": A_DMA, "b": B_DMA}  # vmcnt is per wave: each wave's loads per stage
    PRO, STEPS = _issue_plan(LOOPS, SA, SB)
    seq = PRO + [x for g in STEPS for x in g]
    pos = {x: i for i, x in enumerate(seq)}
    WAITS = []
    for t in range(LOOPS):
        issued = len(PRO) + sum(len(g) for g in STEPS[:t])
        last = max(pos[("a", t)], pos[("b", t)])
        WAITS.append(sum(N_LD[x[0]] for x in seq[last + 1 : issued]))
    LOOP_N = LOOPS - (SMAX - 1)  # steps that issue both operands: the rolled loop
    LOOP_WAIT = min(WAITS[:LOOP_N])  # one count serves every rolled step
    assert max(WAITS) < 63
    NPROD = SPLIT - 1
    assert SPLIT > 1
    PL_BYTES = 8  # plane bytes per lane and fragment: four packed partials
    ws_numel = SPLIT * TILES * BM * BN * PL_BYTES // 16
    CTR_BYTES = TILES * WAVES * _CTR_LINE * 4
    assert CTR_BYTES <= _COUNTER_BYTES
    OOB = CTR_BYTES  # a counter offset past the end: the atomic there is dropped

    AS_ELEMS = SA * BM * _BK

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, AS_ELEMS + SB * BN * _BK, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n6144_k16384_hgemm(
        A: fx.Pointer, B: fx.Pointer, C: fx.Pointer, W: fx.Pointer, S: fx.Pointer
    ):
        bf16x8 = fx.Vector.make_type(8, fx.BFloat16)
        a_rsrc = _rsrc(A, m * k * 2)
        b_rsrc = _rsrc(B, n * k * 2)
        c_rsrc = _rsrc(C, m * n * 2)
        lds = fx.SharedAllocator().allocate(SharedStorage)
        a_lds_ptr = lds.buf.peek().ptr
        b_lds_ptr = a_lds_ptr + fx.Int64(AS_ELEMS)
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = fx.Int64(fx.ptrtoint(b_lds_ptr))

        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        bid = fx.block_idx.x
        s_idx = fx.block_idx.y
        if const_expr(KGROUPS > 1):
            # workgroups dispatch round-robin over the XCDs: XCD x takes the splits of K
            # group x % KGROUPS for tiles x // KGROUPS + j * XPG, tile-major
            XPG = _XCDS // KGROUPS
            SPG = SPLIT // KGROUPS
            TPX = TILES // XPG  # tiles per XCD
            assert (
                XPG * KGROUPS == _XCDS and SPG * KGROUPS == SPLIT and TPX * XPG == TILES
            )
            lin = fx.Int32(bid) + fx.Int32(s_idx) * fx.Int32(TILES)
            xcd = lin % _XCDS
            slot = lin // _XCDS
            bid = xcd // KGROUPS + (slot % TPX) * XPG
            s_idx = (xcd % KGROUPS) * SPG + slot // TPX
        m_off = bid // N_BLOCKS * BM
        n_off = bid % N_BLOCKS * BN

        def kpos(j):
            # split s takes K chunks of KINT stages at chunk index c * SPLIT + s
            jj = fx.Int32(j)
            return _as_i32(
                ((jj // KINT) * SPLIT + fx.Int32(s_idx)) * (KINT * _BK)
                + (jj % KINT) * _BK
            )

        warp_m = wid // WN * WARP_M
        warp_n = wid % WN * WARP_N
        frag_r = lane % 16
        frag_k = lane // 16 * 8

        warp_offset = rocdl.readfirstlane(
            T.i64, arith.index_cast(T.i64, fx.Index(wid) * fx.Index(64 * 16))
        )

        def barrier(vmcnt, lgkm=False):
            # lgkm: the wave's carried LDS reads land before any wave refills their slot
            lg = " lgkmcnt(0)" if lgkm else ""
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({vmcnt}){lg}\n\ts_barrier",
                "",
                has_side_effects=True,
            )

        def dma(rsrc, lds_ptr, goff, pol="sc0"):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, goff, rsrc],
                f"s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen {pol} lds",
                "s,v,s",
                has_side_effects=True,
            )

        def dma_tile(rsrc, lds_i64, rows, row_off, count, k_off, stage, pol="sc0"):
            lds_p = None
            for ii in range_constexpr(count):
                gtid = THREADS * ii + tid
                r = gtid // KV
                col_bytes = (gtid % KV * 16) ^ (r % KV * 16)
                row = row_off + r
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
                dma(rsrc, lds_p, goff, pol)

        def dma_a(k_off, stage):
            dma_tile(a_rsrc, a_lds_i64, BM, m_off, A_DMA, k_off, stage)

        def dma_b(k_off, stage):
            dma_tile(b_rsrc, b_lds_i64, BN, n_off, B_DMA, k_off, stage, BPOL)

        def lds_frag(base_ptr, rows, stage, row, kcol):
            col_bytes = (kcol * 2) ^ (row % KV * 16)
            off = (
                fx.Int64(stage) * (rows * _BK)
                + fx.Int64(row) * _BK
                + fx.Int64(col_bytes // 2)
            )
            return fx.ptr_load(base_ptr + off, result_type=bf16x8)

        def read_frags(sa_i, sb_i, kk):
            kcol = kk * 32 + frag_k
            b_fr = [
                lds_frag(b_lds_ptr, BN, sb_i, warp_n + j * 16 + frag_r, kcol)
                for j in range_constexpr(NS)
            ]
            a_fr = [
                lds_frag(a_lds_ptr, BM, sa_i, warp_m + i * 16 + frag_r, kcol)
                for i in range_constexpr(MS)
            ]
            return a_fr, b_fr

        def mfmas(out, a_fr, b_fr):
            for i in range_constexpr(MS):
                for j in range_constexpr(NS):
                    out[i * NS + j] = rocdl.mfma_f32_16x16x32_bf16(
                        T.vec(4, T.f32),
                        [a_fr[i], b_fr[j], out[i * NS + j], 0, 0, 0],
                    )

        def compute(stage_a, stage_b, frags):
            # sub-step kk + 1's fragment reads are issued before kk's MFMAs
            sa_i = fx.Index(stage_a)
            sb_i = fx.Index(stage_b)
            out = [x for x in frags]
            cur = read_frags(sa_i, sb_i, 0)
            for kk in range_constexpr(K_STEPS):
                nxt = read_frags(sa_i, sb_i, kk + 1) if kk + 1 < K_STEPS else None
                mfmas(out, *cur)
                cur = nxt
            return out

        def hot_loop_scheduler():
            # the stage loads, sub-step 0's reads, then sub-step kk + 1's reads one between
            # each few of kk's MFMAs
            NR = NS + MS
            r = NF // NR
            for _ in range_constexpr(B_DMA + A_DMA):
                rocdl.sched_vmem(1)
            rocdl.sched_dsrd(NR)
            for kk in range_constexpr(K_STEPS):
                if const_expr(kk + 1 < K_STEPS):
                    for _ in range_constexpr(NR):
                        rocdl.sched_mfma(r)
                        rocdl.sched_dsrd(1)
                    if const_expr(NF - r * NR > 0):
                        rocdl.sched_mfma(NF - r * NR)
                else:
                    rocdl.sched_mfma(NF)
            rocdl.sched_barrier(0)

        def rot_next(c, S):
            c1 = c + 1
            return arith.select(c1 == fx.Index(S), fx.Index(0), c1)

        def rot_prev(c, S):
            return arith.select(c == fx.Index(0), fx.Index(S - 1), c - 1)

        def mainloop():
            for op, j in PRO:
                if const_expr(op == "a"):
                    dma_a(kpos(j), j % SA)
                else:
                    dma_b(kpos(j), j % SB)
            rocdl.sched_barrier(0)

            acc0 = [arith.constant_vector(0.0, T.vec(4, T.f32))] * NF
            zero = arith.constant(0, index=True)
            init_state = [fx.Int32(0), zero, zero] + acc0
            # step t reads A slot t % SA and B slot t % SB, and loads A(t + SA - 1) and
            # B(t + SB - 1) into the slots step t - 1 just read
            for bki, state in range(0, LOOP_N, 1, init=init_state):
                k_offset = state[0]
                cur_a = fx.Index(state[1])
                cur_b = fx.Index(state[2])
                frags = state[3:]
                barrier(LOOP_WAIT)
                slots = {"a": rot_prev(cur_a, SA), "b": rot_prev(cur_b, SB)}
                ks_rel = {"a": SA - 1, "b": SB - 1}
                for op, _ in STEPS[0]:
                    if const_expr(op == "a"):
                        dma_a(kpos(k_offset + ks_rel["a"]), slots["a"])
                    else:
                        dma_b(kpos(k_offset + ks_rel["b"]), slots["b"])
                new = compute(cur_a, cur_b, frags)
                hot_loop_scheduler()
                nxt = [rot_next(cur_a, SA), rot_next(cur_b, SB)]
                results = yield [k_offset + fx.Int32(1)] + nxt + new
            m_frags = results[3:]
            for t in range_constexpr(LOOP_N, LOOPS):
                barrier(WAITS[t])
                for op, j in STEPS[t]:
                    if const_expr(op == "a"):
                        dma_a(kpos(j), j % SA)
                    else:
                        dma_b(kpos(j), j % SB)
                m_frags = compute(t % SA, t % SB, m_frags)
            return m_frags

        def compute_shift(stage_a, stage_b, frags, carry):
            # the previous step's sub-step 1 runs from registers while this step's
            # sub-step 0 reads land; sub-step 1's reads are carried to the next step
            sa_i = fx.Index(stage_a)
            sb_i = fx.Index(stage_b)
            out = [x for x in frags]
            cur = read_frags(sa_i, sb_i, 0)
            if const_expr(carry is not None):
                mfmas(out, carry[:MS], carry[MS:])
            nxt = read_frags(sa_i, sb_i, 1)
            mfmas(out, *cur)
            return out, list(nxt[0]) + list(nxt[1])

        def hot_loop_scheduler_shift():
            NR = NS + MS
            r = NF // NR
            rocdl.sched_dsrd(NR)
            rocdl.sched_mfma(NF)
            for _ in range_constexpr(B_DMA + A_DMA):
                rocdl.sched_vmem(1)
            for _ in range_constexpr(NR):
                rocdl.sched_mfma(r)
                rocdl.sched_dsrd(1)
            if const_expr(NF - r * NR > 0):
                rocdl.sched_mfma(NF - r * NR)
            rocdl.sched_barrier(0)

        def mainloop_shift():
            # the same steps as mainloop, half a step out of phase: its MFMAs fill the
            # SIMDs while the other wave group waits on its post-barrier reads
            for op, j in PRO:
                if const_expr(op == "a"):
                    dma_a(kpos(j), j % SA)
                else:
                    dma_b(kpos(j), j % SB)
            rocdl.sched_barrier(0)
            acc0 = [arith.constant_vector(0.0, T.vec(4, T.f32))] * NF
            barrier(WAITS[0], True)
            for op, j in STEPS[0]:
                if const_expr(op == "a"):
                    dma_a(kpos(j), j % SA)
                else:
                    dma_b(kpos(j), j % SB)
            acc, carry = compute_shift(0, 0, acc0, None)
            one = arith.constant(1, index=True)
            init_state = [fx.Int32(1), one, one] + acc + carry
            for bki, state in range(1, LOOP_N, 1, init=init_state):
                k_offset = state[0]
                cur_a = fx.Index(state[1])
                cur_b = fx.Index(state[2])
                frags = state[3 : 3 + NF]
                carry_in = state[3 + NF :]
                barrier(LOOP_WAIT, True)
                slots = {"a": rot_prev(cur_a, SA), "b": rot_prev(cur_b, SB)}
                ks_rel = {"a": SA - 1, "b": SB - 1}
                for op, _ in STEPS[0]:
                    if const_expr(op == "a"):
                        dma_a(kpos(k_offset + ks_rel["a"]), slots["a"])
                    else:
                        dma_b(kpos(k_offset + ks_rel["b"]), slots["b"])
                new, carry_out = compute_shift(cur_a, cur_b, frags, carry_in)
                hot_loop_scheduler_shift()
                nxt = [rot_next(cur_a, SA), rot_next(cur_b, SB)]
                results = yield [k_offset + fx.Int32(1)] + nxt + new + carry_out
            m_frags = results[3 : 3 + NF]
            carry = results[3 + NF :]
            for t in range_constexpr(LOOP_N, LOOPS):
                barrier(WAITS[t], True)
                for op, j in STEPS[t]:
                    if const_expr(op == "a"):
                        dma_a(kpos(j), j % SA)
                    else:
                        dma_b(kpos(j), j % SB)
                m_frags, carry = compute_shift(t % SA, t % SB, m_frags, carry)
            out = [x for x in m_frags]
            mfmas(out, carry[:MS], carry[MS:])
            return out

        if const_expr(SHIFT):
            assert K_STEPS == 2 and LOOP_N >= 2 and WAVES % 2 == 0
            grp = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(wid // (WAVES // 2))))
            c_frags = [arith.constant_vector(0.0, T.vec(4, T.f32))] * NF
            if grp == fx.Int32(1):
                c_frags = mainloop_shift()
            else:
                c_frags = mainloop()
        else:
            c_frags = mainloop()

        def plane_off(sp, frag_base, f):
            return ((sp * (TILES * WAVES * NF) + frag_base + f) * 64 + lane) * PL_BYTES

        def lane0_off(off):
            """Lane 0's offset; the others address past the buffer, so only lane 0's atomic runs."""
            return std_arith.SelectOp(
                fx.arith.unwrap(lane == fx.Int32(0)), _as_i32(off), _as_i32(OOB)
            ).result

        def cas(new, cmp, off):
            old = rocdl_d.RawPtrBufferAtomicCmpSwap(
                T.i64,
                fx.arith.unwrap(new),
                fx.arith.unwrap(cmp),
                s_rsrc,
                off,
                fx.arith.constant(0),
                aux=_aux(0),
            ).result
            return fx.Int64(rocdl.readfirstlane(T.i64, old))

        def arrive(ctr_bytes):
            """Count this wave in on its slice's counter, at zero between calls, with a device-scope
            compare-and-swap; returns how many splits arrived before it. A failed swap means
            another split's succeeded, so the retries are bounded by the split count."""
            off = lane0_off(ctr_bytes)
            cmp = fx.Int64(0)
            old = cas(cmp + fx.Int64(1), cmp, off)
            while old != cmp:
                cmp = old
                old = cas(cmp + fx.Int64(1), cmp, off)
            return fx.Int32(cmp)

        w_rsrc = _rsrc(W, ws_numel * 4)
        s_rsrc = _rsrc(S, CTR_BYTES)
        # fragment-major partials: (split, tile, wave, frag, lane), one accumulator each
        frag_base = (bid * WAVES + wid) * NF
        for f in range_constexpr(NF):
            pv = _pack16e(c_frags[f])
            _bstore(pv, w_rsrc, plane_off(s_idx, frag_base, f), _SC01)
        # the partials reach the device-coherent level before the arrival is counted
        rocdl.s_waitcnt(vmcnt=0)
        ctr = (bid * WAVES + wid) * (_CTR_LINE * 4)
        nprev = arrive(ctr)
        if nprev == fx.Int32(NPROD):
            cas(fx.Int64(0), fx.Int64(SPLIT), lane0_off(ctr))
            for f0 in range_constexpr(0, NF, _FOLD_BATCH):
                fs = range(f0, min(f0 + _FOLD_BATCH, NF))
                pls = {
                    (f, sp): _bload(
                        T.vec(2, T.i32), w_rsrc, plane_off(sp, frag_base, f), _SC01
                    )
                    for f in fs
                    for sp in range(SPLIT)
                }
                for f in fs:
                    tot = None
                    for sp in range_constexpr(SPLIT):
                        tot = _unpack16e_acc(pls[f, sp], tot)
                    cast = tot.to(fx.BFloat16)
                    r0 = m_off + warp_m + (f // NS) * 16 + lane // 16 * 4
                    col = n_off + warp_n + (f % NS) * 16 + lane % 16
                    for e in range_constexpr(4):
                        _bstore(cast[e], c_rsrc, ((r0 + e) * n + col) * 2)

    @flyc.jit
    def launch(
        A: fx.Pointer,
        B: fx.Pointer,
        C: fx.Pointer,
        W: fx.Pointer,
        S: fx.Pointer,
        stream: fx.Stream,
    ):
        gemm_n6144_k16384_hgemm(A, B, C, W, S).launch(
            grid=(TILES, SPLIT, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch, ws_numel


# m -> hipBLASLt solution raced offline, used where this hipBLASLt offers it for the shape
_HIPB_SOL = types.MappingProxyType({1024: 18171, 2048: 18171})


@functools.cache
def _hipb(m, device):
    """The library GEMM entry for this m, or None to run torch.matmul."""
    if m not in _HIPB_SOL:
        return None
    try:
        from aiter.ops.gradlib import _hipb_mm, hipb_create_extension, hipb_findallsols

        hipb_create_extension()
        a_ex = torch.empty((m, _K), device=device, dtype=torch.bfloat16)
        b_ex = torch.empty((_N, _K), device=device, dtype=torch.bfloat16)
        sols = hipb_findallsols(a_ex, b_ex.t(), out_dtype=torch.bfloat16)
    except (ImportError, OSError, RuntimeError):
        return None
    if _HIPB_SOL[m] not in sols:
        return None
    return functools.partial(_hipb_mm, solution_index=_HIPB_SOL[m])


@functools.cache
def _compiled(m, device):
    """Compile the kernel for this m once, with its first four pointer arguments (eight dwords)
    preloaded into user SGPRs so the first DMA need not wait on kernarg loads."""
    opts = {"amdgpu-kernarg-preload-count": 8}
    if m not in _CONFIGS:
        return None, 0
    launch, ws_numel = _build(
        m,
        *_CONFIGS[m],
        KINT=_K_CHUNK[m],
        KGROUPS=_K_GROUPS[m],
        SHIFT=m in _SHIFT,
    )
    a_ex = torch.empty((m, _K), device=device, dtype=torch.bfloat16)
    b_ex = torch.empty((_N, _K), device=device, dtype=torch.bfloat16)
    c_ex = torch.empty((m, _N), device=device, dtype=torch.bfloat16)
    w_ex = torch.empty((ws_numel,), device=device, dtype=torch.float32)
    s_ex = torch.empty((_COUNTER_BYTES,), device=device, dtype=torch.uint8)
    compiled = flyc.compile[{"llvm_options": opts}](
        launch,
        _ptr(a_ex, fx.BFloat16),
        _ptr(b_ex, fx.BFloat16),
        _ptr(c_ex, fx.BFloat16),
        _ptr(w_ex, fx.Float32),
        _ptr(s_ex, fx.Float32),
        fx.Stream(torch.cuda.current_stream(device)),
    )
    return compiled, ws_numel


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("gemm_n6144_k16384 expects trans_b=True and no bias")
    compiled, ws_numel = _compiled(a.shape[0], a.device)
    if compiled is None:
        mm = _hipb(a.shape[0], a.device)
        if mm is None:
            torch.matmul(a, b.t(), out=out)
        else:
            mm(a, b.t(), result=out)
        return
    ws = torch.empty((ws_numel,), dtype=torch.float32, device=a.device)
    counters = torch.zeros((_COUNTER_BYTES,), dtype=torch.uint8, device=a.device)
    compiled(
        _ptr(a, fx.BFloat16),
        _ptr(b, fx.BFloat16),
        _ptr(out, fx.BFloat16),
        _ptr(ws, fx.Float32),
        _ptr(counters, fx.Float32),
        fx.Stream(torch.cuda.current_stream(a.device)),
    )
