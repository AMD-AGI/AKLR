"""Large-m bf16 GEMM out = a @ b.T on BM x BN tiles of four waves.

Each wave owns a (BM / 2) x (BN / 2) block of 16x16 fp32 accumulator fragments: the first 64 live in AGPRs, the rest
(tiles past 256x256 outputs) in arch VGPRs through inline-asm MFMAs. A and B stream into a two-stage XOR-swizzled LDS
ring through buffer_load ... lds DMA; one barrier per 64-wide K step, between its two 32-wide halves, so the next
stage's first fragments load under this step's MFMAs. With A3, A alone streams through a three-stage ring: A block
kb + 3 loads into the stage block kb frees, two K steps ahead of its MFMAs, and each mid-step wait leaves that block's
A_DMA loads in flight (a cold A panel's HBM latency outlasts one K step); B3 is the same for B (A's refill issues
first, so the wait leaves B's B_DMA loads in flight). With PF, each refill also issues one 4-byte LDS-DMA probe per
row of K block kb + PF into a dummy LDS slot, so that block's lines are in L2 when its refill comes; vmcnt is in
issue order, so the mid-step wait leaves those P probes in flight. With KROT, the XCDs start their K walk at KROT
points spread over K and wrap, so they miss on one B block at different times and the later ones hit the MALL. Tiles
run in an XCD-major order, GROUP_N column (or row) blocks at a time. When the tiles fill whole rounds of the CUs the grid is persistent and a tile's last K step loads the next
tile's first stage under the epilogue. With SPLIT 2 a grid of at most half a round splits K two ways: each
split stores its fp32 partial, and the split that arrives last on a launch-tagged per-tile counter adds the other
split's partial to its own and rounds once to bf16 (no workgroup waits on another). With EARLY, the epilogue passes
of the fragment rows the last half K step finishes first stage, read back and store between that half's remaining
MFMAs; EPF sets the fragment rows per pass (past a wave's half of the second stage, a grid with no next tile under the
epilogue stages in its quarter of the whole ring). DMA_FRONT=2: in a walk's last half step under EARLY, the next tile's
first-stage loads issue before the first early pass's stores rather than spread over the whole half.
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
_C_AUX = 2  # default C store policy, nt: written tiles do not evict A and B panels still in use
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


def _build(m, n, k, BM, BN, GROUP_N, SPLIT, ROW_GROUPS, LATE_READS, ONE_TILE, JIT_A, PF, PF_SPLIT, XFER, C_AUX, A3, B3, KROT, EPF=0, EARLY=0, E_RG=2, E_SG=2, DMA_FRONT=0, STAGGER=0, STAG_MODE=0, STAG_N=1, RT=False, REM_LAST=0, TAIL_LIN=0):
    # RT: m is the class cap; the kernel reads the row count M at run time (rows past M masked) and runs one work
    # item per workgroup on a grid the host sizes from M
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
        if RT:
            ONE_TILE = True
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
    AS_ELEMS = (3 if A3 else 2) * BM * _BK
    BS_ELEMS = (3 if B3 else 2) * BN * _BK
    CP = WARP_N + 8  # staging pitch: 16-byte aligned rows, banks shifted per row
    # fragment rows per epilogue pass: as many as fit in a wave's half of the second ring stage
    EP_F = max(f for f in (1, 2, 3, 4) if f <= MS and f * 16 * CP <= min(BM, BN) * _BK // 2)
    WALK0 = SPLIT == 1 and TILES % _CUS == 0 and not ONE_TILE and TILES > _CUS
    # EPF: a grid that loads no next tile under the epilogue has its whole ring free there: a wave stages in its
    # quarter of it, EPF fragment rows per pass
    WIDE_EP = False
    if EPF:
        EP_F = min(EPF, MS)
        WIDE_EP = EP_F * 16 * CP > min(BM, BN) * _BK // 2
        assert not WIDE_EP or (not WALK0 and SPLIT == 1 and EP_F * 16 * CP <= (AS_ELEMS + BS_ELEMS) // 4)
    # EARLY: (pass, MFMA slot of its staging writes) of the epilogue passes that go out under the last half step
    EARLY_SLOTS = []
    for p_ in range((MS + EP_F - 1) // EP_F - 1) if EARLY else []:
        t0_ = min(MS, p_ * EP_F + EP_F) * NS - 1 + EARLY
        # a pass with arch-VGPR fragments waits for the post-loop s_nop: the hazard recognizer cannot see an
        # inline-asm MFMA's result
        if t0_ + E_RG + E_SG > MS * NS - 2 or min(MS, p_ * EP_F + EP_F) * NS > _AGPR_FRAGS:
            break
        EARLY_SLOTS.append((p_, t0_))
    C_XV = WARP_N // 8  # 16-byte chunks per staged row
    assert PF == 0 or (PF >= 3 and SPLIT == 1 and not JIT_A)
    # L2 prefetch probes per K block: one 4-byte LDS-DMA load per row (PF_SPLIT per 128-byte row block)
    PF_A = (BM * PF_SPLIT + THREADS - 1) // THREADS if PF else 0
    PF_B = (BN * PF_SPLIT + THREADS - 1) // THREADS if PF else 0
    P = PF_A + PF_B
    PF_BYTES = 256 if PF else 0
    # C stores one wave issues per tile: each epilogue pass stores its staged chunks 64 lanes at a time
    N_ST = sum(
        ((min(MS, p_ * EP_F + EP_F) - p_ * EP_F) * 16 * C_XV + 63) // 64 for p_ in range((MS + EP_F - 1) // EP_F)
    )
    WALK = SPLIT == 1 and TILES % _CUS == 0 and not ONE_TILE and TILES > _CUS
    # XFER: the persistent walk's entry wait counts the previous tile's C stores (issued between the next tile's
    # two stages; the first tile issues as many dropped stores there), so it waits for stage 0 only, not their acks
    assert not XFER or (WALK and not JIT_A and not EARLY and A_DMA + B_DMA + P + N_ST <= _VMCNT_MAX)
    ENTRY_WAIT = 0 if JIT_A else A_DMA + B_DMA + P + (N_ST if XFER else 0) + (A_DMA if A3 else 0) + (B_DMA if B3 else 0)
    # A3: A streams through a three-stage ring (B keeps two), so A block kb + 3 loads while block kb computes: two K
    # steps of lookahead on A; only for a grid that loads no next tile under the epilogue
    assert not A3 or (not JIT_A and not PF and not XFER and (SPLIT > 1 or ONE_TILE or TILES % _CUS != 0))
    # B3: B streams through a three-stage ring (A keeps two): A's refill issues first, so the mid-step wait leaves
    # only B's in flight; with A3, both operands share one three-stage ring and block kb + 3 refills stage kb % 3
    assert not B3 or (not JIT_A and not PF and not XFER and (SPLIT > 1 or ONE_TILE or TILES % _CUS != 0))
    # KROT: KROT start points over the XCDs; a workgroup on XCD x walks K from block (x % KROT) * LOOPS // KROT and
    # wraps, so the XCDs miss on a B block one after another rather than together and the later ones find it in the MALL
    assert not KROT or (SPLIT == 1 and not PF and _XCDS % KROT == 0)
    assert TAIL_LIN == 0 or SPLIT > 1

    @fx.struct
    class SharedStorage:
        # the split fold's flag and the L2 probes' dummy slot follow the ring, only when used
        buf: fx.Array[fx.BFloat16, AS_ELEMS + BS_ELEMS + (64 + PF_BYTES // 2 if SPLIT > 1 or PF else 0), 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_family_tiled(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, M: fx.Int32):
        if const_expr(RT):
            # row count, row blocks and tiles of this launch; the rest of the kernel reads them as values
            Mv = fx.Int32(M)
            MBv = (Mv + fx.Int32(BM - 1)) // fx.Int32(BM)
            TLv = MBv * fx.Int32(N_BLOCKS)
        else:
            Mv, MBv, TLv = m, M_BLOCKS, TILES
        A_LIM = Mv if (RT or M_BLOCKS * BM > m) else None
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
        x_q, x_r = TLv // _XCDS, TLv % _XCDS

        def tile_of(vb):
            """(m_off, n_off) of virtual block vb: XCD-major, then groups of GROUP_N column blocks walked row by
            row (with ROW_GROUPS: groups of GROUP_N row blocks walked column by column)."""
            if const_expr(REM_LAST):
                # each XCD takes x_q consecutive logical tiles; the x_r remainder tiles go last, one per XCD, so
                # every XCD's run starts on the same row boundary as when x_r = 0
                logical = (vb < fx.Int32(_XCDS) * x_q).select((vb % _XCDS) * x_q + vb // _XCDS, vb)
            else:
                xcd = vb % _XCDS
                logical = xcd * x_q + (xcd < x_r).select(xcd, x_r) + vb // _XCDS
            return tile_at(logical)

        def tile_at(logical):
            """(m_off, n_off) of logical tile `logical`: groups of GROUP_N column blocks walked row by row (with
            ROW_GROUPS: groups of GROUP_N row blocks walked column by column)."""
            if const_expr(ROW_GROUPS):
                g_id = logical // (GROUP_N * N_BLOCKS)
                g_in = logical % (GROUP_N * N_BLOCKS)
                return (g_id * GROUP_N + g_in % GROUP_N) * BM, g_in // GROUP_N * BN
            g_id = logical // (MBv * GROUP_N)
            g_in = logical % (MBv * GROUP_N)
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
                    if const_expr(row_lim is not None and not RT):
                        row = (row < row_lim).select(row, 0)
                    # the per-lane offset stays the same over K; the K step rides the wave-uniform soffset, so the K loop
                    # computes no DMA address in VGPRs
                    goff = row * (k * 2) + col_bytes
                    if const_expr(row_lim is not None and RT):
                        # a row past the run-time m feeds only masked outputs: its load drops instead of rereading row 0
                        goff = (row < row_lim).select(goff, _OOB)
                    if const_expr(KROT):
                        kabs = fx.Int32(kstep) + kb0
                        kabs = (kabs >= fx.Int32(LOOPS)).select(kabs - fx.Int32(LOOPS), kabs)
                        soff = rocdl.readfirstlane(T.i32, _as_i32(kabs * (_BK * 2)))
                    else:
                        soff = rocdl.readfirstlane(T.i32, _as_i32((fx.Int32(kstep) + kb0) * (_BK * 2)))
                    if const_expr(valid is not None):
                        # an invalid tile's loads fall past the descriptor and drop
                        goff = valid.select(goff, _OOB)
                    if const_expr(isinstance(stage, int)):
                        base = lds_i64 + fx.Int64(stage * rows * _BK * 2 + ii * THREADS * 16)
                    else:
                        base = lds_i64 + fx.Int64(stage) * (rows * _BK * 2) + fx.Int64(ii * THREADS * 16)
                    dma(rsrc, _gep(_lds_ptr(base), warp_offset), _as_i32(goff), soff)

                ops.append(op)
            return ops

        pf_lds = _gep(_lds_ptr(a_lds_i64), fx.Int64((AS_ELEMS + BS_ELEMS) * 2 + 128))

        def pf_ops(kblk, tile):
            """P L2 prefetch probes of K block `kblk` of a work item into a dummy LDS region nothing reads: the
            line is in L2 when its DMA comes. Past the item's last block they drop."""
            m_off, n_off, valid, kb0 = tile
            a_lim = A_LIM
            ops = []
            for rsrc, rows, row_off, row_lim, cnt in (
                (b_rsrc, BN, n_off, None, PF_B),
                (a_rsrc, BM, m_off, a_lim, PF_A),
            ):
                for ii in range_constexpr(cnt):

                    def op(ii=ii, rsrc=rsrc, rows=rows, row_off=row_off, row_lim=row_lim):
                        g = THREADS * ii + tid
                        r = g // PF_SPLIT
                        cb = g % PF_SPLIT * (128 // PF_SPLIT)
                        row = row_off + r
                        if const_expr(row_lim is not None and not RT):
                            row = (row < row_lim).select(row, 0)
                        goff = row * (k * 2) + cb
                        if const_expr(row_lim is not None and RT):
                            goff = (row < row_lim).select(goff, _OOB)
                        if const_expr((rows * PF_SPLIT) % THREADS != 0):
                            goff = (r < fx.Int32(rows)).select(goff, _OOB)
                        if const_expr(not isinstance(kblk, int)):
                            goff = (kblk < fx.Int32(LOOPS)).select(goff, _OOB)
                        if const_expr(valid is not None):
                            goff = valid.select(goff, _OOB)
                        soff = rocdl.readfirstlane(T.i32, _as_i32((fx.Int32(kblk) + kb0) * (_BK * 2)))
                        llvm.InlineAsmOp(
                            None,
                            [pf_lds, _as_i32(goff), rsrc, soff],
                            "s_mov_b32 m0, $0\n\tbuffer_load_dword $1, $2, $3 offen lds",
                            "s,v,s,s",
                            has_side_effects=True,
                        )

                    ops.append(op)
            return ops

        def dma_a(kstep, stage, tile):
            m_off, n_off, valid, kb0 = tile
            a_lim = A_LIM
            return dma_ops(a_rsrc, a_lds_i64, BM, m_off, a_lim, A_DMA, kstep, stage, valid, kb0)

        def dma_stage(kstep, stage, tile, akstep=None, astage=None):
            """The DMAs of K block `kstep` of a work item (m_off, n_off, valid, first K block) into `stage` (with A3:
            B's; A's K block `akstep` into A stage `astage`)."""
            m_off, n_off, valid, kb0 = tile
            return dma_ops(b_rsrc, b_lds_i64, BN, n_off, None, B_DMA, kstep, stage, valid, kb0) + dma_a(
                kstep if akstep is None else akstep, stage if astage is None else astage, tile
            )

        def dma_b3(akstep, astage, bkstep, bstage, tile):
            """B3 refill: A's K block `akstep` into A stage `astage`, then B's `bkstep` into B stage `bstage`."""
            m_off, n_off, valid, kb0 = tile
            return dma_a(akstep, astage, tile) + dma_ops(b_rsrc, b_lds_i64, BN, n_off, None, B_DMA, bkstep, bstage, valid, kb0)

        def lds_frag(base_ptr, rows, stage, row, kcol):
            col_bytes = (kcol * 2) ^ (row % KV * 16)
            if const_expr(isinstance(stage, int)):
                s_off = fx.Int64(stage * rows * _BK)
            else:
                s_off = fx.Int64(stage) * (rows * _BK)
            off = s_off + fx.Int64(row) * _BK + fx.Int64(col_bytes // 2)
            return fx.ptr_load(base_ptr + off, result_type=bf16x8)

        def read_ops(stage, kk, ast=None):
            """Fragment reads of one 32-wide half: B columns, then A rows in the order the MFMAs consume them (A from
            stage `ast` when given)."""
            kcol = kk * 32 + frag_k
            ast = stage if ast is None else ast
            ops = []
            for j in range_constexpr(NS):
                ops.append(lambda j=j: lds_frag(b_lds_ptr, BN, stage, warp_n + j * 16 + frag_r, kcol))
            for i in range_constexpr(MS):
                ops.append(lambda i=i: lds_frag(a_lds_ptr, BM, ast, warp_m + i * 16 + frag_r, kcol))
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
                "=&v,v,v,0",
            ).result

        def mfma_half(acc, frags, reads, dmas, post=None):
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
            d_span = total
            if const_expr(DMA_FRONT and post is not None and EARLY_SLOTS):
                # DMA_FRONT: the next item's first-stage DMAs go out before the early passes' staging writes (1) or
                # stores (2), not queued behind the stores
                d_span = EARLY_SLOTS[0][1] + (E_RG + E_SG if DMA_FRONT == 2 else 0)
            for q in range_constexpr(len(dmas)):
                slots.setdefault(q * d_span // len(dmas), []).append((dmas[q], False))
            for t in range_constexpr(total):
                i = t // NS
                j = t % NS
                out[i * NS + j] = mma(out[i * NS + j], i * NS + j, b_fr[j], a_fr[i])
                for op, keep in slots.get(t, []):
                    r = op()
                    if const_expr(keep):
                        res.append(r)
                if const_expr(post is not None):
                    for op in post.get(t, []):
                        op(out)
                # a fence every two MFMAs keeps each read and DMA beside its slot
                if const_expr(t % 2 == 1):
                    rocdl.sched_barrier(0)
            return out, res

        def step(acc, f0, stage, dmas_of, read_next, bar=0, ast=None, ast_next=None, bst_next=None, post=None):
            """One K step from LDS stage `stage` (A3: A from stage `ast`, the next step's from `ast_next`), entered
            with its first half's fragments f0. Returns the accumulators and the next step's f0."""
            acc, f1 = mfma_half(acc, f0, read_ops(stage, 1, ast), [])
            # every wave's reads of this stage are done and the other stage has landed
            barrier(bar)
            dmas = dmas_of() if dmas_of is not None else []
            reads = read_ops(1 - stage if bst_next is None else bst_next, 0, ast_next) if read_next else []
            acc, nf0 = mfma_half(acc, f1, reads, dmas, post)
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

        # this wave's private C staging: its half of the second stage of A or B (WIDE_EP: its quarter of the ring)
        if const_expr(WIDE_EP):
            stage_base = wid * ((AS_ELEMS + BS_ELEMS) // 4)
        else:
            stage_base = (wid < WM).select(
                wid * (BM * _BK // 2) + BM * _BK,
                (wid - WM) * (BN * _BK // 2) + AS_ELEMS + BN * _BK,
            )
        c_lds_ptr = a_lds_ptr + fx.Int64(stage_base)

        def k_loop(cur, nk, last_dmas, post=None):
            """The nk K blocks of work item `cur`, whose first two stages are in flight; `last_dmas` loads the next
            item's first stage once both stages are free."""
            # JIT_A: only the first stage is in flight; the first step's first half loads the second
            barrier(ENTRY_WAIT)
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
                if const_expr(A3 and B3):
                    # A and B block kb + 3 refill stage kb % 3, freed by this step's barrier; the barrier leaves
                    # the previous step's refill (block kb + 2) in flight
                    s0 = kb % 3
                    s1 = (kb + 1) % 3
                    s2 = (kb + 2) % 3
                    acc, f0 = step(
                        acc, f0, s0, lambda kb=kb, s0=s0: dma_stage(kb + fx.Int32(3), s0, cur, kb + fx.Int32(3), s0), True, A_DMA + B_DMA, s0, s1, s1
                    )
                    acc, f0 = step(
                        acc, f0, s1, lambda kb=kb, s1=s1: dma_stage(kb + fx.Int32(4), s1, cur, kb + fx.Int32(4), s1), True, A_DMA + B_DMA, s1, s2, s2
                    )
                elif const_expr(A3):
                    # A block kb + 3 refills A stage kb % 3, freed by this step's barrier
                    a0 = kb % 3
                    a1 = (kb + 1) % 3
                    a2 = (kb + 2) % 3
                    acc, f0 = step(
                        acc, f0, 0, lambda kb=kb, a0=a0: dma_stage(kb + fx.Int32(2), 0, cur, kb + fx.Int32(3), a0), True, A_DMA, a0, a1
                    )
                    acc, f0 = step(
                        acc, f0, 1, lambda kb=kb, a1=a1: dma_stage(kb + fx.Int32(3), 1, cur, kb + fx.Int32(4), a1), True, A_DMA, a1, a2
                    )
                elif const_expr(B3):
                    # B block kb + 3 refills B stage kb % 3 after A block kb + 2, both freed by this step's barrier
                    b0 = kb % 3
                    b1 = (kb + 1) % 3
                    b2 = (kb + 2) % 3
                    acc, f0 = step(
                        acc, f0, b0, lambda kb=kb, b0=b0: dma_b3(kb + fx.Int32(2), 0, kb + fx.Int32(3), b0, cur), True, B_DMA, 0, 1, b1
                    )
                    acc, f0 = step(
                        acc, f0, b1, lambda kb=kb, b1=b1: dma_b3(kb + fx.Int32(3), 1, kb + fx.Int32(4), b1, cur), True, B_DMA, 1, 0, b2
                    )
                elif const_expr(PF):
                    acc, f0 = step(
                        acc, f0, 0, lambda kb=kb: dma_stage(kb + fx.Int32(2), 0, cur) + pf_ops(kb + fx.Int32(PF), cur), True, P
                    )
                    acc, f0 = step(
                        acc, f0, 1, lambda kb=kb: dma_stage(kb + fx.Int32(3), 1, cur) + pf_ops(kb + fx.Int32(PF + 1), cur), True, P
                    )
                else:
                    acc, f0 = stp(acc, f0, 0, lambda kb=kb: dma_stage(kb + fx.Int32(ahead), ahead % 2, cur), True)
                    acc, f0 = stp(acc, f0, 1, lambda kb=kb: dma_stage(kb + fx.Int32(ahead + 1), 1 - ahead % 2, cur), True)
                results = yield [kb + fx.Int32(2)] + acc + f0
            kb = results[0]
            acc = results[1 : 1 + NF]
            f0 = results[1 + NF : 1 + NF + nfr]
            if const_expr(A3 and B3):
                acc, f0 = step(acc, f0, (nk - 2) % 3, None, True, A_DMA + B_DMA, (nk - 2) % 3, (nk - 1) % 3, (nk - 1) % 3)
            elif const_expr(A3):
                acc, f0 = step(acc, f0, 0, None, True, A_DMA, (nk - 2) % 3, (nk - 1) % 3)
            elif const_expr(B3):
                acc, f0 = step(acc, f0, (nk - 2) % 3, None, True, B_DMA, 0, 1, (nk - 1) % 3)
            elif const_expr(PF):
                acc, f0 = step(acc, f0, 0, None, True, P)
            else:
                acc, f0 = stp(acc, f0, 0, (lambda: dma_stage(kb + fx.Int32(1), 1, cur)) if JIT_A else None, True)
            # both stages are free past this barrier: the next item's first stage loads
            if const_expr(A3 and B3):
                acc, _ = step(acc, f0, (nk - 1) % 3, last_dmas, False, 0, (nk - 1) % 3, post=post)
            elif const_expr(A3):
                acc, _ = step(acc, f0, 1, last_dmas, False, 0, (nk - 1) % 3, post=post)
            elif const_expr(B3):
                acc, _ = step(acc, f0, (nk - 1) % 3, last_dmas, False, 0, 1, post=post)
            elif const_expr(post is not None):
                acc, _ = step(acc, f0, 1, last_dmas, False, post=post)
            else:
                acc, _ = stp(acc, f0, 1, last_dmas, False)
            if const_expr(NF > _AGPR_FRAGS):
                # the hazard recognizer cannot see an MFMA inside inline asm: wait out its 4-pass result (8 wait
                # states) before a VALU reads or rewrites the VGPR accumulators
                rocdl.sched_barrier(0)
                llvm.InlineAsmOp(None, [], "s_nop 7\n\ts_nop 7", "", has_side_effects=True)
                rocdl.sched_barrier(0)
            return acc

        N_PASS = (MS + EP_F - 1) // EP_F

        def store_pass(p, m_off, n_off):
            """Epilogue pass p as three phases: round its fragment rows to bf16 into this wave's staging, read the
            staged chunks back, store them."""
            c_r = lane % 16
            c_c = lane // 16 * 4
            i0 = p * EP_F
            i1 = min(MS, i0 + EP_F)
            chunks = (i1 - i0) * 16 * C_XV
            vals = []

            def w(frag):
                for i in range_constexpr(i0, i1):
                    for j in range_constexpr(NS):
                        cast = Vector(frag(i * NS + j)).to(fx.BFloat16)
                        lrow = (i - i0) * 16 + c_r
                        lcol = j * 16 + c_c
                        fx.ptr_store(cast, c_lds_ptr + fx.Int64(lrow * CP + lcol))

            def r():
                for q in range_constexpr((chunks + 63) // 64):
                    g = q * 64 + lane
                    rr = g // C_XV
                    cc = g % C_XV * 8
                    ragged = chunks % 64 != 0 and q == chunks // 64
                    if const_expr(ragged):
                        rr = (g < fx.Int32(chunks)).select(rr, 0)
                    vals.append((fx.ptr_load(c_lds_ptr + fx.Int64(rr * CP + cc), result_type=bf16x8), g, rr, cc, ragged))

            def s_():
                for v, g, rr, cc, ragged in vals:
                    row = m_off + warp_m + i0 * 16 + rr
                    off = (row * n + n_off + warp_n + cc) * 2
                    live = row < fx.Int32(Mv)
                    if const_expr(N_TAIL):
                        live = live & (n_off + warp_n + cc < fx.Int32(n))
                    if const_expr(ragged):
                        live = live & (g < fx.Int32(chunks))
                    _bstore(v, c_rsrc, live.select(off, _OOB), C_AUX)

            return w, r, s_

        def store_c(m_off, n_off, frag, p0=0):
            """Round frag(f) to bf16 and store the tile, a few fragment rows at a time through this wave's staging
            (from pass p0: the earlier ones went out under the last MFMAs)."""
            for p in range_constexpr(p0, N_PASS):
                w, r, s_ = store_pass(p, m_off, n_off)
                w(frag)
                r()
                s_()

        def early_post(m_off, n_off):
            """EARLY: the epilogue passes whose fragment rows finish early in the last half step, placed EARLY MFMAs
            after their rows' last MFMA (staging writes), E_RG later (reads), E_SG later still (stores); returns the
            slots and the first pass left for after the loop."""
            post = {}
            for p, t0 in EARLY_SLOTS:
                w, r, s_ = store_pass(p, m_off, n_off)
                post.setdefault(t0, []).append(lambda out, w=w: w(lambda f: out[f]))
                post.setdefault(t0 + E_RG, []).append(lambda out, r=r: r())
                post.setdefault(t0 + E_RG + E_SG, []).append(lambda out, s_=s_: s_())
            return post, len(EARLY_SLOTS)

        # this workgroup's split item: the splits of a tile are adjacent in an XCD-major order, so they share an
        # XCD's L2
        if const_expr(TAIL):
            PRv = TLv * SPLIT if RT else PROD
            p_q, p_r = PRv // _XCDS, PRv % _XCDS
            p_x = bid % _XCDS
            item = p_x * p_q + (p_x < p_r).select(p_x, p_r) + bid // _XCDS
            if const_expr(TAIL_LIN == 1):
                # each XCD takes a contiguous run of logical tiles, both splits of a tile adjacent
                t_split = item % SPLIT
                t_tile = item // SPLIT
                t_m, t_n = tile_at(t_tile)
            elif const_expr(TAIL_LIN == 2):
                # each XCD takes a contiguous run of one split's logical tiles
                t_split = item // TLv
                t_tile = item % TLv
                t_m, t_n = tile_at(t_tile)
            else:
                t_split = item % SPLIT
                t_tile = item // SPLIT
                t_m, t_n = tile_of(ROUNDS * HEAD + t_tile)
            tail_item = (t_m, t_n, None, t_split * KB_S)

        # first K block of this workgroup's items
        rot = 0
        if const_expr(KROT):
            rot = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32((bid % _XCDS % KROT) * LOOPS // KROT)))
        if const_expr(ROUNDS):
            m0_off, n0_off = tile_of(bid)
            first = (m0_off, n0_off, None, rot)
        else:
            first = tail_item
        if const_expr(STAGGER):
            # STAGGER: some of the first round's workgroups start STAGGER x STAG_N s_sleep units late, so their C
            # store bursts fall outside the others' (mode 0: every other one per XCD; modes 1, 2, 3: one in 8, 16 or 4
            # per XCD). One inline-asm block: the branch adds no basic block around the loop
            xb = bid // _XCDS
            if const_expr(STAG_MODE == 0):
                sel = xb % 2 == 1
                if const_expr(GRID > _CUS):
                    sel = sel & (bid < fx.Int32(_CUS))
            else:
                per = {1: 8, 2: 16, 3: 4}[STAG_MODE]
                sel = (bid < fx.Int32(_CUS)) & (xb % per == per - 1)
            sflag = rocdl.readfirstlane(T.i32, _as_i32(sel.select(fx.Int32(1), fx.Int32(0))))
            tot = STAGGER * STAG_N
            sleeps = "\n\t".join(f"s_sleep {min(127, tot - q)}" for q in range(0, tot, 127))
            rocdl.sched_barrier(0)
            llvm.InlineAsmOp(
                None, [sflag], f"s_cmp_eq_u32 $0, 0\n\ts_cbranch_scc1 1f\n\t{sleeps}\n1:", "s,~{scc}", has_side_effects=True
            )
            rocdl.sched_barrier(0)
        for op in dma_stage(0, 0, first):
            op()
        if const_expr(XFER):
            # the stores a later tile's entry finds between its two stages, here dropped
            rocdl.sched_barrier(0)
            zero = arith.constant_vector(0.0, T.vec(4, T.f32))
            for q in range_constexpr(N_ST):
                # distinct offsets, all past the buffer: LLVM would fold repeated stores to one address into one
                _bstore(zero, c_rsrc, _OOB - 16 * q, C_AUX)
            rocdl.sched_barrier(0)
        if const_expr(not JIT_A):
            b3_pre = dma_ops(b_rsrc, b_lds_i64, BN, first[1], None, B_DMA, 2, 2, first[2], first[3]) if B3 else []
            for op in dma_stage(1, 1, first) + pf_ops(PF - 1, first) + (dma_a(2, 2, first) if A3 else []) + b3_pre:
                op()
        if const_expr(ROUNDS):
            for t in range(0, ROUNDS, 1):
                vb = bid + t * HEAD
                m_off, n_off = tile_of(vb)
                cur = (m_off, n_off, None, rot)
                nxt = None
                if const_expr(HEAD == _CUS and not ONE_TILE):
                    vn = vb + HEAD
                    nm_off, nn_off = tile_of(vn)
                    in_head = vn < fx.Int32(TILES)
                    nxt = (nm_off, nn_off, in_head, rot)
                post, p_late = early_post(m_off, n_off) if EARLY else (None, 0)
                acc = k_loop(cur, LOOPS, None if nxt is None else functools.partial(dma_stage, 0, 0, nxt), post)
                store_c(m_off, n_off, lambda f, acc=acc: acc[f], p_late)
                if const_expr(nxt is not None and not JIT_A):
                    # every wave has read its staged C back before the second stage refills
                    barrier(_VMCNT_MAX)
                    for op in dma_stage(1, 1, nxt) + pf_ops(PF - 1, nxt):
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
                # two splits exchange instead of count: each swaps this launch's tag into the tile's word, and the
                # split that gets the tag back arrived second and folds (a leftover word carries another launch's tag)
                assert SPLIT == 2
                old = llvm.atomicrmw(
                    llvm.AtomicBinOp.xchg, cptr, tag_base, llvm.AtomicOrdering.monotonic, syncscope="agent", alignment=8
                )
                last = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, old, tag_base).result
                llvm.StoreOp(std_arith.ExtUIOp(T.i32, last).result, flag_lds, alignment=4)
            gpu.barrier()
            is_last = fx.Int32(llvm.LoadOp(T.i32, flag_lds, alignment=4).result)
            if is_last == fx.Int32(1):

                # every partner load issued before the first C store: one vmcnt counts loads and stores, so a load
                # issued after a pass's stores would wait for them to drain
                others = [Vector(_bload(T.f32x4, w_rsrc, plane_off(1 - t_split, f), _SC01)) for f in range(NF)]
                rocdl.sched_barrier(0)

                # one add commutes: own + other gives the same bits whichever split folds
                store_c(t_m, t_n, lambda f: Vector(acc[f]) + others[f])

        if const_expr(TAIL):
            tail()

    if RT:

        @flyc.jit
        def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, M: fx.Int32, G: fx.Int32, stream: fx.Stream):
            gemm_family_tiled(A, B, C, W, M).launch(grid=(G, 1, 1), block=(THREADS, 1, 1), stream=stream)

    else:

        @flyc.jit
        def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, stream: fx.Stream):
            gemm_family_tiled(A, B, C, W, fx.Int32(m)).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch, ws_bytes // 4


@functools.cache
def compiled(
    m, n, k, BM, BN, GROUP_N, SPLIT=1, ROW_GROUPS=False, LATE_READS=0, ONE_TILE=False, JIT_A=0, PF=0, PF_SPLIT=1, XFER=0, C_AUX=_C_AUX,
    A3=0, B3=0, KROT=0, EPF=0, EARLY=0, E_RG=2, E_SG=2, DMA_FRONT=0, STAGGER=0, STAG_MODE=0, STAG_N=1, RT=False, REM_LAST=0, TAIL_LIN=0,
):
    """The kernel for one shape and tile, compiled with its leading kernel arguments preloaded into user SGPRs and its
    first 64 accumulator fragments in AGPRs; and the fp32 workspace it needs (0: none)."""
    launch, ws_numel = _build(m, n, k, BM, BN, GROUP_N, SPLIT, ROW_GROUPS, LATE_READS, ONE_TILE, JIT_A, PF, PF_SPLIT, XFER, C_AUX, A3, B3, KROT, EPF, EARLY, E_RG, E_SG, DMA_FRONT, STAGGER, STAG_MODE, STAG_N, RT, REM_LAST, TAIL_LIN)
    dev = torch.cuda.current_device()
    a = torch.empty((m, k), dtype=torch.bfloat16, device=dev)
    b = torch.empty((n, k), dtype=torch.bfloat16, device=dev)
    c = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    w = torch.empty((max(ws_numel, 1),), dtype=torch.float32, device=dev)
    opts = {"amdgpu-kernarg-preload-count": 16, "amdgpu-mfma-vgpr-form": False}
    extra = (m, 1) if RT else ()
    fn = flyc.compile[{"llvm_options": opts}](launch, a, b, c, w, *extra, fx.Stream(torch.cuda.current_stream(dev)))
    return fn, ws_numel
