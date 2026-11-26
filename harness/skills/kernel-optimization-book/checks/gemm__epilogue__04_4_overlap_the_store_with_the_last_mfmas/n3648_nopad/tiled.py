"""Large-m bf16 GEMM out = a @ b.T on BM x BN tiles of four waves.

Each wave owns a (BM / 2) x (BN / 2) block of 16x16 fp32 accumulator fragments: the first 64 live in AGPRs, the rest
(tiles past 256x256 outputs) in arch VGPRs through inline-asm MFMAs. A and B stream into a two-stage XOR-swizzled LDS
ring through buffer_load ... lds DMA; one barrier per 64-wide K step, between its two 32-wide halves, so the next
stage's first fragments load under this step's MFMAs. Tiles run in an XCD-major order, GROUP_N column (or row) blocks
at a time. When the tiles fill whole rounds of the CUs the grid is persistent and a tile's last K step loads the next
tile's first stage under the epilogue. With SPLIT 2 a grid of at most half a round splits K two ways: each
split stores its fp32 partial, and the split that arrives last on a launch-tagged per-tile counter adds the other
split's partial to its own and rounds once to bf16 (no workgroup waits on another).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_XCDS = 8
_CUS = 256
_BK = 64
_RD_GAP = 2  # MFMAs between fragment reads of a half K step
_RD_OFF = 32  # MFMA of the first read in a half that also issues DMAs
_VMCNT_MAX = 63  # an s_waitcnt vmcnt that waits on no load
_OOB = 0x7FFFFFF0  # byte offset past every buffer: the access is dropped
_C_AUX = 2  # nt C stores: written tiles do not evict A and B panels still in use
_AGPR_FRAGS = 64  # accumulator fragments the AGPR file holds; the rest live in arch VGPRs
_JIT_BARRIER_GAP = 4  # JIT_A loop: MFMAs between a half's last A read and its barrier
_SC01 = 17  # sc0 | sc1: system scope, past the non-coherent caches
_CNT_LINE = 128  # bytes per tile counter: one cache line each
_TAG_MUL = 0x9E3779B97F4A7C15  # odd: mixes the queue address into the dispatch id
_TAG_MASK = (1 << 55) - 1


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


def _rsrc(tensor, num_records_bytes):
    buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=num_records_bytes)
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _bstore(data, rsrc, byte_off, aux=0):
    rocdl_d.RawPtrBufferStoreOp(
        fx.arith.unwrap(data), rsrc, _as_i32(byte_off), fx.arith.constant(0), aux=ir.IntegerAttr.get(T.i32, aux)
    )


def _bload(res_ty, rsrc, byte_off, aux=0):
    return rocdl_d.RawPtrBufferLoadOp(
        res_ty, rsrc, _as_i32(byte_off), fx.arith.constant(0), aux=ir.IntegerAttr.get(T.i32, aux)
    ).result


def _i64c(v):
    return std_arith.ConstantOp(T.i64, ir.IntegerAttr.get(T.i64, v)).result


def _lds_ptr(addr_i64):
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), fx.arith.unwrap(addr_i64)).result


def _gep(base_ptr, byte_offset):
    base_ptr = fx.arith.unwrap(base_ptr)
    i8 = ir.IntegerType.get_signless(8)
    return llvm.GEPOp(base_ptr.type, base_ptr, [fx.arith.unwrap(byte_offset)], [-(2**31)], i8, None).result


def _build(m, n, k, BM, BN, GROUP_N, SPLIT, ROW_GROUPS, LATE_READS, ONE_TILE, JIT_A):
    WM = WN = 2
    THREADS = WM * WN * 64
    WARP_M = BM // WM
    WARP_N = BN // WN
    MS = WARP_M // 16
    NS = WARP_N // 16
    NF = MS * NS
    assert MS * 16 * WM == BM and NS * 16 * WN == BN
    N_BLOCKS = (n + BN - 1) // BN
    # B rows past n read zeros and C columns past n are dropped
    N_TAIL = N_BLOCKS * BN != n
    M_BLOCKS = (m + BM - 1) // BM
    assert (M_BLOCKS if ROW_GROUPS else N_BLOCKS) % GROUP_N == 0
    TILES = M_BLOCKS * N_BLOCKS
    LOOPS = k // _BK
    assert LOOPS * _BK == k and LOOPS % 2 == 0 and LOOPS >= 4
    if SPLIT == 1:
        # whole rounds walk persistently: workgroup b takes tiles b, b + 256, ...; otherwise (or with ONE_TILE: the
        # walk's next-tile state spills a tile past 64 fragments) one tile per workgroup
        HEAD = _CUS if TILES % _CUS == 0 and not ONE_TILE else TILES
        ROUNDS = (TILES + HEAD - 1) // HEAD
        TAIL = 0
    else:
        # every tile splits K two ways; each split is one work item on a workgroup of its own
        assert SPLIT == 2 and TILES * SPLIT <= _CUS
        HEAD, ROUNDS, TAIL = _CUS, 0, TILES
    PROD = TAIL * SPLIT
    assert PROD <= _CUS
    GRID = HEAD if ROUNDS else PROD
    KB_S = LOOPS // SPLIT
    assert KB_S * SPLIT == LOOPS and KB_S % 2 == 0 and KB_S >= 4
    PART = BM * BN * 4  # bytes of one split's fp32 partial tile
    plane_bytes = PROD * PART
    ws_bytes = plane_bytes + TAIL * _CNT_LINE if SPLIT > 1 else 0
    KV = _BK // 8
    A_CH = BM * KV
    B_CH = BN * KV
    assert A_CH % THREADS == 0 and B_CH % THREADS == 0
    A_DMA = A_CH // THREADS
    B_DMA = B_CH // THREADS
    AS_ELEMS = 2 * BM * _BK
    BS_ELEMS = 2 * BN * _BK
    CP = WARP_N + 8  # staging pitch: 16-byte aligned rows, banks shifted per row
    # fragment rows per epilogue pass: as many as fit in a wave's half of the second ring stage
    EP_F = max(f for f in (1, 2, 3, 4) if f <= MS and f * 16 * CP <= min(BM, BN) * _BK // 2)
    C_XV = WARP_N // 8  # 16-byte chunks per staged row

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.BFloat16, AS_ELEMS + BS_ELEMS + 64, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_family_tiled(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor):
        # an AGPR use keeps LLVM from inferring the kernel needs none, so the accumulators may live in AGPRs
        llvm.InlineAsmOp(None, [], "v_accvgpr_write_b32 a255, 0", "~{a255}", has_side_effects=True)
        bf16x8 = fx.Vector.make_type(8, fx.BFloat16)
        lds = fx.SharedAllocator().allocate(SharedStorage)
        a_lds_ptr = lds.buf.peek().ptr
        b_lds_ptr = a_lds_ptr + fx.Int64(AS_ELEMS)
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = fx.Int64(fx.ptrtoint(b_lds_ptr))
        c_rsrc = _rsrc(C, m * n * 2)
        flag_lds = _gep(_lds_ptr(a_lds_i64), fx.Int64((AS_ELEMS + BS_ELEMS) * 2))

        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        bid = fx.block_idx.x
        x_q, x_r = TILES // _XCDS, TILES % _XCDS

        def tile_of(vb):
            """(m_off, n_off) of virtual block vb: XCD-major, then groups of GROUP_N column blocks walked row by
            row (with ROW_GROUPS: groups of GROUP_N row blocks walked column by column)."""
            xcd = vb % _XCDS
            logical = xcd * x_q + (xcd < x_r).select(xcd, x_r) + vb // _XCDS
            if const_expr(ROW_GROUPS):
                g_id = logical // (GROUP_N * N_BLOCKS)
                g_in = logical % (GROUP_N * N_BLOCKS)
                return (g_id * GROUP_N + g_in % GROUP_N) * BM, g_in // GROUP_N * BN
            g_id = logical // (GROUP_N * M_BLOCKS)
            g_in = logical % (GROUP_N * M_BLOCKS)
            block_n = g_id * GROUP_N + g_in % GROUP_N
            block_m = g_in // GROUP_N
            return block_m * BM, block_n * BN

        a_rsrc = _rsrc(A, m * k * 2)
        b_rsrc = _rsrc(B, n * k * 2)

        warp_m = wid // WN * WARP_M
        warp_n = wid % WN * WARP_N
        frag_r = lane % 16
        frag_k = lane // 16 * 8

        warp_offset = rocdl.readfirstlane(T.i64, fx.Int64(wid) * (64 * 16))

        def barrier(vmcnt):
            rocdl.sched_barrier(0)
            llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({vmcnt}) lgkmcnt(0)\n\ts_barrier", "", has_side_effects=True)
            rocdl.sched_barrier(0)

        def dma(rsrc, lds_ptr, goff, soff):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, goff, rsrc, soff],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen sc0 lds",
                "s,v,s,s",
                has_side_effects=True,
            )

        def dma_ops(rsrc, lds_i64, rows, row_off, row_lim, count, kstep, stage, valid, kb0):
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
                    # the per-lane offset stays the same over K; the K step rides the wave-uniform soffset, so the K loop
                    # computes no DMA address in VGPRs
                    goff = row * (k * 2) + col_bytes
                    soff = rocdl.readfirstlane(T.i32, _as_i32((fx.Int32(kstep) + kb0) * (_BK * 2)))
                    if const_expr(valid is not None):
                        # an invalid tile's loads fall past the descriptor and drop
                        goff = valid.select(goff, _OOB)
                    base = lds_i64 + fx.Int64(stage * rows * _BK * 2 + ii * THREADS * 16)
                    dma(rsrc, _gep(_lds_ptr(base), warp_offset), _as_i32(goff), soff)

                ops.append(op)
            return ops

        def dma_stage(kstep, stage, tile):
            """The DMAs of K block `kstep` of a work item (m_off, n_off, valid, first K block) into `stage`."""
            m_off, n_off, valid, kb0 = tile
            a_lim = m if M_BLOCKS * BM > m else None
            return dma_ops(b_rsrc, b_lds_i64, BN, n_off, None, B_DMA, kstep, stage, valid, kb0) + dma_ops(
                a_rsrc, a_lds_i64, BM, m_off, a_lim, A_DMA, kstep, stage, valid, kb0
            )

        def lds_frag(base_ptr, rows, stage, row, kcol):
            col_bytes = (kcol * 2) ^ (row % KV * 16)
            off = fx.Int64(stage * rows * _BK) + fx.Int64(row) * _BK + fx.Int64(col_bytes // 2)
            return fx.ptr_load(base_ptr + off, result_type=bf16x8)

        def read_ops(stage, kk):
            """Fragment reads of one 32-wide half: B columns, then A rows in the order the MFMAs consume them."""
            kcol = kk * 32 + frag_k
            ops = []
            for j in range_constexpr(NS):
                ops.append(lambda j=j: lds_frag(b_lds_ptr, BN, stage, warp_n + j * 16 + frag_r, kcol))
            for i in range_constexpr(MS):
                ops.append(lambda i=i: lds_frag(a_lds_ptr, BM, stage, warp_m + i * 16 + frag_r, kcol))
            return ops

        def mma(acc_f, f, b, a):
            if const_expr(f < _AGPR_FRAGS):
                return rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [b, a, acc_f, 0, 0, 0])
            # LLVM keeps every MFMA of one form in one register file: past the AGPR file's 64 fragments the MFMA is
            # inline asm whose accumulator, tied to its output, stays in arch VGPRs. Its VALU zero fill is in the
            # loop preheader, 64 MFMAs ahead of the first read (two wait states needed)
            return llvm.InlineAsmOp(
                T.vec(4, T.f32),
                [fx.arith.unwrap(b), fx.arith.unwrap(a), fx.arith.unwrap(acc_f)],
                "v_mfma_f32_16x16x32_bf16 $0, $1, $2, $3",
                "=v,v,v,0",
            ).result

        def mfma_half(acc, frags, reads, dmas):
            """MS*NS MFMAs on one half's fragments (B then A), with the next reads and the DMAs spread evenly
            between them in emission order."""
            b_fr = frags[:NS]
            a_fr = frags[NS:]
            out = list(acc)
            res = []
            total = MS * NS
            slots = {}
            rd0 = min(_RD_OFF, total // 2) if dmas else 0
            gap = _RD_GAP
            if const_expr(LATE_READS):
                # the next half's fragments load back to back, ending LATE_READS MFMAs before this half ends: fewer of
                # both halves' fragments are live at once, which a tile past 64 fragments needs to fit its VGPRs
                gap = 1
                rd0 = max(0, total - LATE_READS - len(reads))
            for q in range_constexpr(len(reads)):
                slots.setdefault(min(rd0 + q * gap, total - 1), []).append((reads[q], True))
            for q in range_constexpr(len(dmas)):
                slots.setdefault(q * total // len(dmas), []).append((dmas[q], False))
            for t in range_constexpr(total):
                i = t // NS
                j = t % NS
                out[i * NS + j] = mma(out[i * NS + j], i * NS + j, b_fr[j], a_fr[i])
                for op, keep in slots.get(t, []):
                    r = op()
                    if const_expr(keep):
                        res.append(r)
                # a fence every two MFMAs keeps each read and DMA beside its slot
                if const_expr(t % 2 == 1):
                    rocdl.sched_barrier(0)
            return out, res

        def step(acc, f0, stage, dmas_of, read_next):
            """One K step from LDS stage `stage`, entered with its first half's fragments f0. Returns the
            accumulators and the next step's f0."""
            acc, f1 = mfma_half(acc, f0, read_ops(stage, 1), [])
            # every wave's reads of this stage are done and the other stage has landed
            barrier(0)
            dmas = dmas_of() if dmas_of is not None else []
            reads = read_ops(1 - stage, 0) if read_next else []
            acc, nf0 = mfma_half(acc, f1, reads, dmas)
            return acc, nf0

        def jit_reads(stage, kk):
            """The reads a JIT_A half starts from: its B columns, then its first JIT_A A rows."""
            kcol = kk * 32 + frag_k
            ops = [lambda j=j: lds_frag(b_lds_ptr, BN, stage, warp_n + j * 16 + frag_r, kcol) for j in range_constexpr(NS)]
            return ops + [lambda i=i: lds_frag(a_lds_ptr, BM, stage, warp_m + i * 16 + frag_r, kcol) for i in range_constexpr(JIT_A)]

        def jit_half(acc, stage, kk, f, nxt, dmas, with_barrier):
            """MS*NS MFMAs of one 32-wide half of `stage`, entered with its B columns and first JIT_A A rows f: A row
            r loads JIT_A rows ahead of its MFMAs; `dmas` (the other stage's refills) spread over the half; with_barrier:
            after this half's last A read, wait for the other stage and for every wave's reads of this one, then load
            `nxt` (the next half's first reads) in the last slots."""
            total = MS * NS
            out = list(acc)
            b_fr = f[:NS]
            a_fr = list(f[NS:]) + [None] * (MS - JIT_A)
            slots = {}
            for r in range_constexpr(JIT_A, MS):
                slots.setdefault((r - JIT_A) * NS, []).append(("a", r))
            first_free = 0
            if const_expr(with_barrier):
                bslot = min(total - 1, (MS - 1 - JIT_A) * NS + _JIT_BARRIER_GAP)
                slots.setdefault(bslot, []).append(("bar", 0))
                first_free = bslot + 1
            for q in range_constexpr(len(dmas)):
                slots.setdefault(q * total // len(dmas), []).append(("dma", q))
            nn = len(nxt)
            r0 = max(first_free, total - LATE_READS - nn)
            # B column 0 and A row 0 first: the next half's first MFMA needs them
            order = [0, NS] + list(range(1, NS)) + list(range(NS + 1, nn)) if nn else []
            for p_ in range_constexpr(nn):
                slots.setdefault(min(r0 + p_, total - 1), []).append(("nxt", order[p_]))
            res = [None] * nn
            kcol = kk * 32 + frag_k
            for t in range_constexpr(total):
                i = t // NS
                j = t % NS
                out[i * NS + j] = mma(out[i * NS + j], i * NS + j, b_fr[j], a_fr[i])
                for kind, q in slots.get(t, []):
                    if const_expr(kind == "a"):
                        a_fr[q] = lds_frag(a_lds_ptr, BM, stage, warp_m + q * 16 + frag_r, kcol)
                    elif const_expr(kind == "bar"):
                        barrier(0)
                    elif const_expr(kind == "dma"):
                        dmas[q]()
                    else:
                        res[q] = nxt[q]()
                if const_expr(t % 2 == 1):
                    rocdl.sched_barrier(0)
            return out, res

        def jit_step(acc, f0, stage, dmas_of, read_next):
            """One K step of the JIT_A loop: the first half refills the other stage (free since the previous step's
            barrier); the second half's barrier waits for those loads and for every wave's reads of this stage."""
            dmas = dmas_of() if dmas_of is not None else []
            acc, f1 = jit_half(acc, stage, 0, f0, jit_reads(stage, 1), dmas, False)
            reads = jit_reads(1 - stage, 0) if read_next else []
            return jit_half(acc, stage, 1, f1, reads, [], True)

        # this wave's private C staging: its half of the second stage of A or B
        stage_base = (wid < WM).select(
            wid * (BM * _BK // 2) + BM * _BK,
            (wid - WM) * (BN * _BK // 2) + AS_ELEMS + BN * _BK,
        )
        c_lds_ptr = a_lds_ptr + fx.Int64(stage_base)

        def k_loop(cur, nk, last_dmas):
            """The nk K blocks of work item `cur`, whose first two stages are in flight; `last_dmas` loads the next
            item's first stage once both stages are free."""
            # JIT_A: only the first stage is in flight; the first step's first half loads the second
            barrier(0 if JIT_A else A_DMA + B_DMA)
            f0 = [op() for op in (jit_reads(0, 0) if JIT_A else read_ops(0, 0))]
            acc = [arith.constant_vector(0.0, T.vec(4, T.f32))] * NF
            nfr = len(f0)
            stp = jit_step if JIT_A else step
            # K block whose stage a step's refill loads: the next one into the other stage (JIT_A), else two ahead
            ahead = 1 if JIT_A else 2
            init_state = [fx.Int32(0)] + acc + f0
            for _it, state in range(0, nk // 2 - 1, 1, init=init_state):
                kb = state[0]
                acc = state[1 : 1 + NF]
                f0 = state[1 + NF :]
                acc, f0 = stp(acc, f0, 0, lambda kb=kb: dma_stage(kb + fx.Int32(ahead), ahead % 2, cur), True)
                acc, f0 = stp(acc, f0, 1, lambda kb=kb: dma_stage(kb + fx.Int32(ahead + 1), 1 - ahead % 2, cur), True)
                results = yield [kb + fx.Int32(2)] + acc + f0
            kb = results[0]
            acc = results[1 : 1 + NF]
            f0 = results[1 + NF : 1 + NF + nfr]
            acc, f0 = stp(acc, f0, 0, (lambda: dma_stage(kb + fx.Int32(1), 1, cur)) if JIT_A else None, True)
            # both stages are free past this barrier: the next item's first stage loads
            acc, _ = stp(acc, f0, 1, last_dmas, False)
            if const_expr(NF > _AGPR_FRAGS):
                # the hazard recognizer cannot see an MFMA inside inline asm: wait out its 4-pass result (8 wait
                # states) before a VALU reads or rewrites the VGPR accumulators
                rocdl.sched_barrier(0)
                # kbcheck order 04_4: the post-loop s_nop 7, s_nop 7 pad removed (hazard test arm)
                rocdl.sched_barrier(0)
            return acc

        def store_c(m_off, n_off, frag):
            """Round frag(f) to bf16 and store the tile, a few fragment rows at a time through this wave's staging."""
            c_r = lane % 16
            c_c = lane // 16 * 4
            for p in range_constexpr((MS + EP_F - 1) // EP_F):
                i0 = p * EP_F
                i1 = min(MS, i0 + EP_F)
                for i in range_constexpr(i0, i1):
                    for j in range_constexpr(NS):
                        cast = Vector(frag(i * NS + j)).to(fx.BFloat16)
                        lrow = (i - i0) * 16 + c_r
                        lcol = j * 16 + c_c
                        fx.ptr_store(cast, c_lds_ptr + fx.Int64(lrow * CP + lcol))
                chunks = (i1 - i0) * 16 * C_XV
                for q in range_constexpr((chunks + 63) // 64):
                    g = q * 64 + lane
                    r = g // C_XV
                    cc = g % C_XV * 8
                    ragged = chunks % 64 != 0 and q == chunks // 64
                    if const_expr(ragged):
                        r = (g < fx.Int32(chunks)).select(r, 0)
                    v = fx.ptr_load(c_lds_ptr + fx.Int64(r * CP + cc), result_type=bf16x8)
                    row = m_off + warp_m + i0 * 16 + r
                    off = (row * n + n_off + warp_n + cc) * 2
                    live = row < fx.Int32(m)
                    if const_expr(N_TAIL):
                        live = live & (n_off + warp_n + cc < fx.Int32(n))
                    if const_expr(ragged):
                        live = live & (g < fx.Int32(chunks))
                    _bstore(v, c_rsrc, live.select(off, _OOB), _C_AUX)

        # this workgroup's split item: the splits of a tile are adjacent in an XCD-major order, so they share an
        # XCD's L2
        if const_expr(TAIL):
            p_q, p_r = PROD // _XCDS, PROD % _XCDS
            p_x = bid % _XCDS
            item = p_x * p_q + (p_x < p_r).select(p_x, p_r) + bid // _XCDS
            t_split = item % SPLIT
            t_tile = item // SPLIT
            t_m, t_n = tile_of(ROUNDS * HEAD + t_tile)
            tail_item = (t_m, t_n, None, t_split * KB_S)

        if const_expr(ROUNDS):
            m0_off, n0_off = tile_of(bid)
            first = (m0_off, n0_off, None, 0)
        else:
            first = tail_item
        for op in dma_stage(0, 0, first):
            op()
        if const_expr(not JIT_A):
            for op in dma_stage(1, 1, first):
                op()
        if const_expr(ROUNDS):
            for t in range(0, ROUNDS, 1):
                vb = bid + t * HEAD
                m_off, n_off = tile_of(vb)
                cur = (m_off, n_off, None, 0)
                nxt = None
                if const_expr(HEAD == _CUS and not ONE_TILE):
                    vn = vb + HEAD
                    nm_off, nn_off = tile_of(vn)
                    in_head = vn < fx.Int32(TILES)
                    nxt = (nm_off, nn_off, in_head, 0)
                acc = k_loop(cur, LOOPS, None if nxt is None else functools.partial(dma_stage, 0, 0, nxt))
                store_c(m_off, n_off, lambda f, acc=acc: acc[f])
                if const_expr(nxt is not None and not JIT_A):
                    # every wave has read its staged C back before the second stage refills
                    barrier(_VMCNT_MAX)
                    for op in dma_stage(1, 1, nxt):
                        op()

        def tail():
            acc = k_loop(tail_item, KB_S, None)
            w_rsrc = _rsrc(W, ws_bytes)

            # fragment-major planes: (tile, split, wave, fragment, lane) x f32x4
            def plane_off(sp, f):
                return (((t_tile * SPLIT + sp) * 4 + wid) * NF + f) * 1024 + lane * 16

            for f in range_constexpr(NF):
                _bstore(Vector(acc[f]), w_rsrc, plane_off(t_split, f), _SC01)
            rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            if tid == fx.Int32(0):
                # launch tag: dispatch id plus queue address bits (ids restart on another queue)
                did = llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
                qp = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], [])
                qpi = llvm.PtrToIntOp(T.i64, qp).result
                tag = std_arith.AndIOp(
                    std_arith.AddIOp(did, std_arith.MulIOp(qpi, _i64c(_TAG_MUL - (1 << 64))).result).result,
                    _i64c(_TAG_MASK),
                ).result
                tag_base = std_arith.ShLIOp(tag, _i64c(8)).result
                cnt_off = std_arith.ExtSIOp(T.i64, _as_i32(t_tile * _CNT_LINE + plane_bytes)).result
                cptr = _gep(fx.to_llvm_ptr(fx.get_iter(W)), cnt_off)
                cnt = llvm.LoadOp(T.i64, cptr, alignment=8, ordering=llvm.AtomicOrdering.monotonic, syncscope="agent")
                stale = std_arith.CmpIOp(
                    std_arith.CmpIPredicate.ne, std_arith.ShRUIOp(cnt.result, _i64c(8)).result, tag
                ).result
                # a word from another launch is reset to this launch's tag with count 0; a word that already holds
                # the tag is left alone (its expected value is one no tagged word can hold)
                expect = std_arith.SelectOp(stale, cnt.result, _i64c(-1)).result
                llvm.cmpxchg(
                    cptr,
                    expect,
                    tag_base,
                    llvm.AtomicOrdering.monotonic,
                    llvm.AtomicOrdering.monotonic,
                    syncscope="agent",
                    alignment=8,
                )
                old = llvm.atomicrmw(
                    llvm.AtomicBinOp.add, cptr, _i64c(1), llvm.AtomicOrdering.monotonic, syncscope="agent", alignment=8
                )
                last = std_arith.CmpIOp(
                    std_arith.CmpIPredicate.eq, old, std_arith.OrIOp(tag_base, _i64c(SPLIT - 1)).result
                ).result
                llvm.StoreOp(std_arith.ExtUIOp(T.i32, last).result, flag_lds, alignment=4)
            gpu.barrier()
            is_last = fx.Int32(llvm.LoadOp(T.i32, flag_lds, alignment=4).result)
            if is_last == fx.Int32(1):

                def folded(f):
                    # one add commutes: own + other gives the same bits whichever split folds
                    other = Vector(_bload(T.f32x4, w_rsrc, plane_off(1 - t_split, f), _SC01))
                    return Vector(acc[f]) + other

                store_c(t_m, t_n, folded)

        if const_expr(TAIL):
            tail()

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, stream: fx.Stream):
        gemm_family_tiled(A, B, C, W).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch, ws_bytes // 4


@functools.cache
def compiled(m, n, k, BM, BN, GROUP_N, SPLIT=1, ROW_GROUPS=False, LATE_READS=0, ONE_TILE=False, JIT_A=0):
    """The kernel for one shape and tile, compiled with its leading kernel arguments preloaded into user SGPRs and its
    first 64 accumulator fragments in AGPRs; and the fp32 workspace it needs (0: none)."""
    launch, ws_numel = _build(m, n, k, BM, BN, GROUP_N, SPLIT, ROW_GROUPS, LATE_READS, ONE_TILE, JIT_A)
    dev = torch.cuda.current_device()
    a = torch.empty((m, k), dtype=torch.bfloat16, device=dev)
    b = torch.empty((n, k), dtype=torch.bfloat16, device=dev)
    c = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    w = torch.empty((max(ws_numel, 1),), dtype=torch.float32, device=dev)
    opts = {"amdgpu-kernarg-preload-count": 16, "amdgpu-mfma-vgpr-form": False}
    fn = flyc.compile[{"llvm_options": opts}](launch, a, b, c, w, fx.Stream(torch.cuda.current_stream(dev)))
    return fn, ws_numel
