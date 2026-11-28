"""bf16 GEMM out = a @ b.T for n = 3072, k = 1024, every m on a FlyDSL four-wave tile.

Each workgroup of four waves computes one BM x BN output tile over the whole K. Each wave owns a (BM / WM) x (BN / WN)
block (WM x WN waves: 2 x 2, or 4 x 1 at m = 1024) of 16x16 fp32 accumulator fragments (MFMA 16x16x32 bf16), the first 64 in AGPRs. A and B stream into an
XOR-swizzled LDS ring through buffer_load ... lds DMA (A3 / B3: a three-stage ring for A / B, with UNR the A3 K loop unrolled on static stages; RING: an
S-stage ring for both, the K loop unrolled so each refill loads exactly the block S - 1 steps ahead), one barrier per 64-wide K step. With
RING_CUT / DMA_SPLIT a step's refill is split over two half steps: part of it (RING_CUT: past its first RING_CUT DMAs; DMA_SPLIT: A's)
goes out under the next step's first half, the blocks still issuing in order. Tiles run in an XCD-major grouped order, GROUP_N column blocks at a time, and each m uses a tile whose count
is a whole number of 256-CU rounds, one tile per workgroup. With KROT the XCDs start their K walk at spread points
(KROT_MODE: also stepping across an XCD's workgroups; the order is fixed per tile, so the result is bitwise stable). With EARLY / EPF the epilogue stores fragment rows
under the last half K step's MFMAs. With ZACC the zero accumulators come from MFMAs issued under the entry wait, not
a VALU fill after it. With RDC the B rows load in a permuted order so each lane holds 8 adjacent output columns of a
fragment pair, and C is stored straight from the accumulators (RDC 2: row i under row i + 1's MFMAs). With LATE_READS the next half's fragment reads go back to back, done a few MFMAs before the half ends (small
tiles, whose half K steps are short). With NPF (more than one round) a workgroup's last steps probe the first NPF K blocks of
the tile the next round's workgroup on its XCD starts from, so that workgroup's entry loads hit L2. The sum over K is in one fixed order per output, rounded once to bf16.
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
_C_AUX = 2  # default C store policy, nt: written tiles do not evict A and B panels still in use (19: sc0 | nt | sc1)
_AGPR_FRAGS = 64  # accumulator fragments the AGPR file holds; the rest live in arch VGPRs
_JIT_BARRIER_GAP = 4  # JIT_A loop: MFMAs between a half's last A read and its barrier
_SC01 = 17  # sc0 | sc1: system scope, past the non-coherent caches
# cache policy of the A / B LDS-DMA loads: default (no sc0), which keeps both in the L1/L2 hierarchy
_DMA_A = ""
_DMA_B = ""
_CNT_LINE = 128  # bytes per tile counter: one cache line each
_TAG_MUL = 0x9E3779B97F4A7C15  # odd: mixes the queue address into the dispatch id
_TAG_MASK = (1 << 55) - 1
_NR_OFF = 8192  # byte offset in A stage 1 of the next-round probes' landing slots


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


def _build(m, n, k, BM, BN, GROUP_N, SPLIT, ROW_GROUPS, LATE_READS, ONE_TILE, JIT_A, PF, PF_SPLIT, XFER, C_AUX, A3, B3, KROT, EPF=0, EARLY=0, E_RG=2, E_SG=2, DMA_FRONT=0, STAGGER=0, STAG_MODE=0, STAG_N=1, WALK_RT=False, DERIVE=False, WM=2, WN=2, RING=0, ZACC=0, RDC=0, KROT_MODE=0, UNR=0, NPF=0, DMA_SPLIT=0, RING_CUT=None, HALF=0):
    # m None: m is a kernel argument (rows past it masked) and the grid a launch argument; WALK_RT picks the
    # persistent walk over whole rounds of tiles, else one tile per workgroup
    MRT = m is None
    WAVES = WM * WN
    THREADS = WAVES * 64
    WARP_M = BM // WM
    WARP_N = BN // WN
    MS = WARP_M // 16
    NS = WARP_N // 16
    NF = MS * NS
    assert MS * 16 * WM == BM and NS * 16 * WN == BN
    N_BLOCKS = (n + BN - 1) // BN
    # B rows past n read zeros and C columns past n are dropped
    N_TAIL = N_BLOCKS * BN != n
    # HALF (added for the book's check): the last N block's live columns TAILN; the waves of its last N wave
    # column skip the MFMAs and LDS reads of their fragment columns past n (VLIVE of NS stay); every DMA, barrier,
    # wait count and store is that of the full body. The variant is picked by a scalar branch per wave.
    TAILN = n - (N_BLOCKS - 1) * BN
    VLIVE = (TAILN - (WN - 1) * WARP_N) // 16
    if HALF:
        assert N_TAIL and TAILN >= (WN - 1) * WARP_N and (TAILN - (WN - 1) * WARP_N) % 16 == 0 and VLIVE < NS
        assert RING and ONE_TILE and not RDC
    LIVE = [NS]
    if MRT:
        assert not ROW_GROUPS and SPLIT == 1 and not XFER and not STAGGER and not PF and not JIT_A
        assert N_BLOCKS % GROUP_N == 0
        # stand-ins for the compile-time checks below: a walk's tile count is a multiple of 256 past one round
        M_BLOCKS = 2 * _CUS if WALK_RT else 1
    else:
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
    # HALF 2: the variant body also issues none of B's DMAs whose 16-byte rows all lie past n (they read past the
    # descriptor: zeros, no memory traffic) and every wait count of a block it refills is lowered by their count;
    # the prologue's stages (issued before the branch) keep the full count
    # HALF 3 (a negative control): the same DMAs deleted, the waits left at the full body's counts, so each wait
    # of the variant allows one more load in flight than were issued after the block it waits for (under-drained)
    B_DEAD = [ii for ii in range(B_DMA) if ii * THREADS // KV >= TAILN] if HALF in (2, 3) else []
    DEL = [0]
    if HALF in (2, 3):
        assert B_DEAD
    # RING: both operands stream through one RING-stage ring, the K loop unrolled, each refill RING - 1 steps ahead
    assert not RING or (RING >= 3 and ONE_TILE and SPLIT == 1 and not (PF or JIT_A or XFER or A3 or B3 or MRT))
    AS_ELEMS = (RING if RING else 3 if A3 else 2) * BM * _BK
    BS_ELEMS = (RING if RING else 3 if B3 else 2) * BN * _BK
    CP = WARP_N + 8  # staging pitch: 16-byte aligned rows, banks shifted per row
    # fragment rows per epilogue pass: as many as fit in a wave's half of the second ring stage
    EP_F = max(f for f in (1, 2, 3, 4) if f <= MS and f * 16 * CP <= min(BM, BN) * _BK // (WAVES // 2))
    WALK0 = WALK_RT if MRT else (SPLIT == 1 and TILES % _CUS == 0 and not ONE_TILE and TILES > _CUS)
    # EPF: a grid that loads no next tile under the epilogue has its whole ring free there: a wave stages in its
    # quarter of it, EPF fragment rows per pass
    WIDE_EP = False
    if EPF:
        EP_F = min(EPF, MS)
        WIDE_EP = EP_F * 16 * CP > min(BM, BN) * _BK // (WAVES // 2)
        assert not WIDE_EP or (not WALK0 and SPLIT == 1 and EP_F * 16 * CP <= (AS_ELEMS + BS_ELEMS) // WAVES)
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
    WALK = WALK0
    # XFER: the persistent walk's entry wait counts the previous tile's C stores (issued between the next tile's
    # two stages; the first tile issues as many dropped stores there), so it waits for stage 0 only, not their acks
    assert not XFER or (WALK and not JIT_A and not EARLY and A_DMA + B_DMA + P + N_ST <= _VMCNT_MAX)
    ENTRY_WAIT = 0 if JIT_A else A_DMA + B_DMA + P + (N_ST if XFER else 0) + (A_DMA if A3 else 0) + (B_DMA if B3 else 0)
    if RING:
        ENTRY_WAIT = (RING - 1) * (A_DMA + B_DMA)
        assert ENTRY_WAIT <= _VMCNT_MAX
    # A3: A streams through a three-stage ring (B keeps two), so A block kb + 3 loads while block kb computes: two K
    # steps of lookahead on A; only for a grid that loads no next tile under the epilogue
    assert not A3 or (SPLIT == 1 and not JIT_A and not PF and not XFER and (ONE_TILE or TILES % _CUS != 0))
    # B3: B streams through a three-stage ring (A keeps two): A's refill issues first, so the mid-step wait leaves
    # only B's in flight
    # A3 and B3 together: both operands stream through three-stage rings, each refill two K steps ahead
    assert not B3 or (SPLIT == 1 and not JIT_A and not PF and not XFER and (ONE_TILE or TILES % _CUS != 0))
    # the rings, the fold flag and the probe slot fit the CU's 160 KiB of LDS
    assert 2 * (AS_ELEMS + BS_ELEMS) + (384 if SPLIT > 1 or PF else 0) <= 160 * 1024
    # KROT: KROT start points over the XCDs; a workgroup on XCD x walks K from block (x % KROT) * LOOPS // KROT and
    # wraps, so the XCDs miss on a B block one after another rather than together and the later ones find it in the MALL
    assert not KROT or (SPLIT == 1 and not PF and (_XCDS % KROT == 0 or KROT_MODE) and LOOPS % KROT == 0)

    # two waves a SIMD (8 waves) share its 512 registers: touch only the AGPRs the accumulators need
    assert not RDC or (NS % 2 == 0 and WARP_N % 32 == 0 and not N_TAIL and ONE_TILE and SPLIT == 1 and EPF == 1)
    # RDC 2: row i's pairs go out at slots (i + 1) NS + 2p + 1, under row i + 1's MFMAs
    RDC2_ROWS = [i for i in range(MS - 1) if (i + 1) * NS + NS - 1 <= MS * NS - 1]
    # NPF: probes for the next round's tile (one tile per workgroup, more than one round, the unrolled A3 loop)
    NPF_ON = bool(NPF) and A3 and UNR and not B3 and ONE_TILE and not MRT and GRID > _CUS and SPLIT == 1
    N_PROBE = NPF * sum((r_ + THREADS - 1) // THREADS for r_ in (BM, BN)) if NPF_ON else 0
    assert N_PROBE <= _VMCNT_MAX
    # the probes' 256-byte landing slots (one per wave) lie in A stage 1 between wave 0's and wave 1's C staging
    assert not NPF_ON or (WAVES == 4 and EP_F * 16 * CP * 2 <= _NR_OFF and _NR_OFF + WAVES * 1024 <= BM * _BK)
    AREG = 255 if WAVES == 4 else 4 * min(NF, _AGPR_FRAGS) - 1
    # RING_CUT / DMA_SPLIT: the refill split across a step's halves, for the RING / unrolled A3 loop only
    assert RING_CUT is None or (RING and 0 <= RING_CUT <= A_DMA + B_DMA)
    assert not DMA_SPLIT or (A3 and UNR and not B3)

    if DERIVE:
        return dict(locals())

    @fx.struct
    class SharedStorage:
        # the split fold's flag and the L2 probes' dummy slot follow the ring, only when used
        buf: fx.Array[fx.BFloat16, AS_ELEMS + BS_ELEMS + (64 + PF_BYTES // 2 if SPLIT > 1 or PF else 0), 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_family_tiled(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, m_rt: fx.Int32):
        # an AGPR use keeps LLVM from inferring the kernel needs none, so the accumulators may live in AGPRs
        llvm.InlineAsmOp(None, [], f"v_accvgpr_write_b32 a{AREG}, 0", f"~{{a{AREG}}}", has_side_effects=True)
        bf16x8 = fx.Vector.make_type(8, fx.BFloat16)
        lds = fx.SharedAllocator().allocate(SharedStorage)
        a_lds_ptr = lds.buf.peek().ptr
        b_lds_ptr = a_lds_ptr + fx.Int64(AS_ELEMS)
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = fx.Int64(fx.ptrtoint(b_lds_ptr))
        m_i = m_rt if MRT else fx.Int32(m)
        mb_i = (m_rt + (BM - 1)) // BM if MRT else M_BLOCKS
        tiles_i = mb_i * N_BLOCKS if MRT else TILES
        # rows of A past m: their DMAs drop (MRT) or read row 0 (a static m)
        a_lim_i = m_rt if MRT else (m if M_BLOCKS * BM > m else None)
        c_rsrc = _rsrc(C, fx.Int64(m_rt) * (n * 2) if MRT else m * n * 2)
        flag_lds = _gep(_lds_ptr(a_lds_i64), fx.Int64((AS_ELEMS + BS_ELEMS) * 2))

        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        bid = fx.block_idx.x
        x_q, x_r = tiles_i // _XCDS, tiles_i % _XCDS

        def tile_of(vb):
            """(m_off, n_off) of virtual block vb: XCD-major, then groups of GROUP_N column blocks walked row by
            row (with ROW_GROUPS: groups of GROUP_N row blocks walked column by column)."""
            xcd = vb % _XCDS
            logical = xcd * x_q + (xcd < x_r).select(xcd, x_r) + vb // _XCDS
            if const_expr(ROW_GROUPS):
                g_id = logical // (GROUP_N * N_BLOCKS)
                g_in = logical % (GROUP_N * N_BLOCKS)
                return (g_id * GROUP_N + g_in % GROUP_N) * BM, g_in // GROUP_N * BN
            g_id = logical // (GROUP_N * mb_i)
            g_in = logical % (GROUP_N * mb_i)
            block_n = g_id * GROUP_N + g_in % GROUP_N
            block_m = g_in // GROUP_N
            return block_m * BM, block_n * BN

        a_rsrc = _rsrc(A, fx.Int64(m_rt) * (k * 2) if MRT else m * k * 2)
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
            pol = _DMA_A if rsrc is a_rsrc else _DMA_B
            llvm.InlineAsmOp(
                None,
                [lds_ptr, goff, rsrc, soff],
                f"s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen {pol}lds",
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
                    if const_expr(RDC and rsrc is b_rsrc):
                        # RDC: LDS row r of a 32-row group holds B row 8q + 4jj + v (r = 16jj + 4q + v), so MFMA lane
                        # group q of fragments 2p, 2p + 1 holds 8 adjacent output columns
                        x = r % 32
                        row = row_off + (r - x) + (x // 4 % 4) * 8 + (x // 16) * 4 + x % 4
                    else:
                        row = row_off + r
                    if const_expr(row_lim is not None and not MRT):
                        row = (row < row_lim).select(row, 0)
                    # the per-lane offset stays the same over K; the K step rides the wave-uniform soffset, so the K loop
                    # computes no DMA address in VGPRs
                    goff = row * (k * 2) + col_bytes
                    if const_expr(KROT):
                        kabs = fx.Int32(kstep) + kb0
                        kabs = (kabs >= fx.Int32(LOOPS)).select(kabs - fx.Int32(LOOPS), kabs)
                        soff = rocdl.readfirstlane(T.i32, _as_i32(kabs * (_BK * 2)))
                    else:
                        soff = rocdl.readfirstlane(T.i32, _as_i32((fx.Int32(kstep) + kb0) * (_BK * 2)))
                    if const_expr(valid is not None):
                        # an invalid tile's loads fall past the descriptor and drop
                        goff = valid.select(goff, _OOB)
                    if const_expr(row_lim is not None and MRT):
                        goff = (row < row_lim).select(goff, _OOB)
                    if const_expr(isinstance(stage, int)):
                        base = lds_i64 + fx.Int64(stage * rows * _BK * 2 + ii * THREADS * 16)
                    else:
                        base = lds_i64 + fx.Int64(stage) * (rows * _BK * 2) + fx.Int64(ii * THREADS * 16)
                    dma(rsrc, _gep(_lds_ptr(base), warp_offset), _as_i32(goff), soff)

                ops.append(op)
            if const_expr(DEL[0] and rsrc is b_rsrc):
                ops = [o for q, o in enumerate(ops) if q not in B_DEAD]
            return ops

        pf_lds = _gep(_lds_ptr(a_lds_i64), fx.Int64((AS_ELEMS + BS_ELEMS) * 2 + 128))

        def pf_ops(kblk, tile):
            """P L2 prefetch probes of K block `kblk` of a work item into a dummy LDS region nothing reads: the
            line is in L2 when its DMA comes. Past the item's last block they drop."""
            m_off, n_off, valid, kb0 = tile
            a_lim = a_lim_i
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
                        if const_expr(row_lim is not None):
                            row = (row < row_lim).select(row, 0)
                        goff = row * (k * 2) + cb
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
            a_lim = a_lim_i
            return dma_ops(a_rsrc, a_lds_i64, BM, m_off, a_lim, A_DMA, kstep, stage, valid, kb0)

        def dma_stage(kstep, stage, tile, akstep=None, astage=None, a_first=False):
            """The DMAs of K block `kstep` of a work item (m_off, n_off, valid, first K block) into `stage` (with A3:
            B's; A's K block `akstep` into A stage `astage`), B's first (a_first: A's)."""
            m_off, n_off, valid, kb0 = tile
            b_ops = dma_ops(b_rsrc, b_lds_i64, BN, n_off, None, B_DMA, kstep, stage, valid, kb0)
            a_ops = dma_a(kstep if akstep is None else akstep, stage if astage is None else astage, tile)
            return a_ops + b_ops if a_first else b_ops + a_ops

        def dma_b3(akstep, astage, bkstep, bstage, tile):
            """B3 refill: A's K block `akstep` into A stage `astage`, then B's `bkstep` into B stage `bstage`."""
            m_off, n_off, valid, kb0 = tile
            return dma_a(akstep, astage, tile) + dma_ops(b_rsrc, b_lds_i64, BN, n_off, None, B_DMA, bkstep, bstage, valid, kb0)

        def nr_probe_ops():
            """NPF: one 4-byte LDS-DMA probe per 128-byte line of the first NPF K blocks of A and B of the tile the
            next round's workgroup on this XCD starts from, so its entry loads find them in L2. They land in A stage 1
            past the first wave's C staging, which nothing reads or writes after step nk - 3's barrier; past the last
            round they drop."""
            nm, nn, nvalid, nkb0 = nr_tile_of()
            nr_lds = _gep(_lds_ptr(a_lds_i64 + fx.Int64(BM * _BK * 2 + _NR_OFF)), warp_offset)
            ops = []
            for rsrc, rows, row_off in ((a_rsrc, BM, nm), (b_rsrc, BN, nn)):
                for blk in range_constexpr(NPF):
                    for c in range_constexpr((rows + THREADS - 1) // THREADS):

                        def op(blk=blk, c=c, rsrc=rsrc, rows=rows, row_off=row_off):
                            # the lane picks the row, the wave-uniform soffset the tile's row base and K block
                            r = fx.Int32(c * THREADS) + tid
                            voff = r * (k * 2)
                            if const_expr((c + 1) * THREADS > rows):
                                voff = (r < fx.Int32(rows)).select(voff, _OOB)
                            kabs = nkb0 + fx.Int32(blk)
                            kabs = (kabs >= fx.Int32(LOOPS)).select(kabs - fx.Int32(LOOPS), kabs)
                            so = nvalid.select(row_off * (k * 2) + kabs * (_BK * 2), _OOB)
                            soff = rocdl.readfirstlane(T.i32, _as_i32(so))
                            llvm.InlineAsmOp(
                                None,
                                [nr_lds, _as_i32(voff), rsrc, soff],
                                "s_mov_b32 m0, $0\n\tbuffer_load_dword $1, $2, $3 offen lds",
                                "s,v,s,s",
                                has_side_effects=True,
                            )

                        ops.append(op)
            return ops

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
                if const_expr(j < LIVE[0]):
                    ops.append(lambda j=j: lds_frag(b_lds_ptr, BN, stage, warp_n + j * 16 + frag_r, kcol))
                else:
                    ops.append(lambda: None)
            for i in range_constexpr(MS):
                if const_expr(LIVE[0] > 0):
                    ops.append(lambda i=i: lds_frag(a_lds_ptr, BM, ast, warp_m + i * 16 + frag_r, kcol))
                else:
                    ops.append(lambda: None)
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

        def mfma_half(acc, frags, reads, dmas, post=None, keep_rd=False):
            """MS*NS MFMAs on one half's fragments (B then A), with the next reads and the DMAs spread evenly
            between them in emission order."""
            b_fr = frags[:NS]
            a_fr = frags[NS:]
            out = list(acc)
            res = []
            total = MS * NS
            slots = {}
            rd0 = min(_RD_OFF, total // 2) if dmas and not keep_rd else 0
            gap = _RD_GAP
            if const_expr(LATE_READS):
                # the next half's fragments load back to back, ending LATE_READS MFMAs before this half ends: fewer of
                # both halves' fragments are live at once (a tile past 64 fragments needs it to fit its VGPRs), and on a
                # short half (small tiles) the last read lands before the barrier's lgkmcnt(0) and the next half's MFMAs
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
                if const_expr(j < LIVE[0]):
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

        def step(acc, f0, stage, dmas_of, read_next, bar=0, ast=None, ast_next=None, bst_next=None, post=None, first_of=None):
            """One K step from LDS stage `stage` (A3: A from stage `ast`, the next step's from `ast_next`), entered
            with its first half's fragments f0 (first_of: DMAs spread over the first half, its reads kept in front).
            Returns the accumulators and the next step's f0."""
            acc, f1 = mfma_half(acc, f0, read_ops(stage, 1, ast), first_of() if first_of is not None else [], keep_rd=True)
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
            stage_base = wid * ((AS_ELEMS + BS_ELEMS) // WAVES)
        else:
            stage_base = (wid < WAVES // 2).select(
                wid * (BM * _BK // (WAVES // 2)) + BM * _BK,
                (wid - WAVES // 2) * (BN * _BK // (WAVES // 2)) + AS_ELEMS + BN * _BK,
            )
        c_lds_ptr = a_lds_ptr + fx.Int64(stage_base)

        def k_loop(cur, nk, last_dmas, post=None):
            """The nk K blocks of work item `cur`, whose first two stages are in flight; `last_dmas` loads the next
            item's first stage once both stages are free."""
            # JIT_A: only the first stage is in flight; the first step's first half loads the second
            acc = [arith.constant_vector(0.0, T.vec(4, T.f32))] * NF
            if const_expr(ZACC):
                # ZACC: the zero accumulators come out of MFMAs on zero operands issued while the entry wait is still
                # pending, so no VALU zero fill sits between the entry barrier and the first MFMA
                zb = arith.constant_vector(0.0, bf16x8)
                # chained (each takes the previous zero as srcC) so LLVM cannot merge them into one and copy it
                z = acc[0]
                acc = []
                for _ in range_constexpr(NF):
                    z = rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [zb, zb, z, 0, 0, 0])
                    acc.append(z)
            barrier(ENTRY_WAIT)
            f0 = [op() for op in (jit_reads(0, 0) if JIT_A else read_ops(0, 0))]
            nfr = len(f0)
            stp = jit_step if JIT_A else step
            # K block whose stage a step's refill loads: the next one into the other stage (JIT_A), else two ahead
            ahead = 1 if JIT_A else 2
            if const_expr(RING):
                G = A_DMA + B_DMA
                for kb in range_constexpr(nk - 1):
                    s_ = kb % RING
                    nx = (kb + 1) % RING
                    if const_expr(RING_CUT is not None):
                        # RING_CUT: the first RING_CUT DMAs of block kb + RING (A's, then B's) go out after step kb's
                        # barrier, the rest under step kb + 1's first half (into the stage step kb freed): the blocks
                        # still issue in order, so every wait is unchanged
                        pv = (kb - 1) % RING
                        refill = (lambda kb=kb, s_=s_: dma_stage(kb + RING, s_, cur, None, None, True)[:RING_CUT]) if kb + RING < nk else None
                        first_of = (lambda kb=kb, pv=pv: dma_stage(kb + RING - 1, pv, cur, None, None, True)[RING_CUT:]) if kb >= 1 and kb + RING - 1 < nk else None
                    else:
                        refill = (lambda kb=kb, s_=s_: dma_stage(kb + RING, s_, cur)) if kb + RING < nk else None
                        first_of = None
                    bar = sum(G - (DEL[0] * len(B_DEAD) if j >= RING and HALF == 2 else 0)
                              for j in range(kb + 2, min(kb + RING - 1, nk - 1) + 1))
                    acc, f0 = step(acc, f0, s_, refill, True, bar, s_, nx, nx, first_of=first_of)
                sl = (nk - 1) % RING
                acc, _ = step(acc, f0, sl, last_dmas, False, 0, sl, post=post)
                assert NF <= _AGPR_FRAGS
                return acc
            if const_expr(A3 and UNR and not B3):
                # unrolled A3: B in stage kb % 2, A in stage kb % 3, both static; block kb + 2 of B and kb + 3 of A
                # refill the stages this step frees
                for kb in range_constexpr(nk - 1):
                    bs, as_ = kb % 2, kb % 3

                    def refill(kb=kb, bs=bs, as_=as_):
                        ops = dma_ops(b_rsrc, b_lds_i64, BN, cur[1], None, B_DMA, kb + 2, bs, cur[2], cur[3]) if kb + 2 < nk else []
                        ops = ops + (dma_a(kb + 3, as_, cur) if kb + 3 < nk and not DMA_SPLIT else [])
                        return ops + (nr_probe_ops() if NPF_ON and kb == nk - 3 else [])

                    # DMA_SPLIT: A block kb + 2 goes out under step kb's first half into A stage (kb + 2) % 3, freed at
                    # step kb - 1's barrier (block 2 is in the prologue); B and the probes keep the second half. A still
                    # issues ahead of the B block it pairs with, so every wait is unchanged
                    first_of = (lambda kb=kb: dma_a(kb + 2, (kb + 2) % 3, cur)) if DMA_SPLIT and 1 <= kb and kb + 2 < nk else None

                    bar = A_DMA if kb + 2 < nk else 0
                    if const_expr(NPF_ON and kb == nk - 2):
                        # NPF: the probes were issued after B's last block and loads count down in order, so
                        # vmcnt(N_PROBE) has A's and B's last blocks landed while the probes stay in flight
                        bar = N_PROBE
                    acc, f0 = step(acc, f0, bs, refill, True, bar, as_, (kb + 1) % 3, (kb + 1) % 2, first_of=first_of)
                kl = nk - 1
                acc, _ = step(acc, f0, kl % 2, last_dmas, False, 0, kl % 3, post=post)
                assert NF <= _AGPR_FRAGS
                return acc
            init_state = [fx.Int32(0)] + acc + f0
            for _it, state in range(0, nk // 2 - 1, 1, init=init_state):
                kb = state[0]
                acc = state[1 : 1 + NF]
                f0 = state[1 + NF :]
                if const_expr(A3 and B3):
                    # block kb + 3 refills stage kb % 3 of both rings, freed by this step's barrier
                    s0 = kb % 3
                    s1 = (kb + 1) % 3
                    s2 = (kb + 2) % 3
                    acc, f0 = step(
                        acc, f0, s0, lambda kb=kb, s0=s0: dma_stage(kb + fx.Int32(3), s0, cur), True, A_DMA + B_DMA, s0, s1, s1
                    )
                    acc, f0 = step(
                        acc, f0, s1, lambda kb=kb, s1=s1: dma_stage(kb + fx.Int32(4), s1, cur), True, A_DMA + B_DMA, s1, s2, s2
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
                    live = row < m_i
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

        def rdc_store(i, p, frag, m_off, n_off):
            """RDC: fragments 2p, 2p + 1 of fragment row i rounded to bf16 and stored from registers: 16 rows x 64 B."""
            c0 = Vector(frag(i * NS + 2 * p)).to(fx.BFloat16)
            c1 = Vector(frag(i * NS + 2 * p + 1)).to(fx.BFloat16)
            v = c0.shuffle(c1, list(range(8)))
            row = m_off + warp_m + i * 16 + lane % 16
            off = (row * n + n_off + warp_n + 32 * p + lane // 16 * 8) * 2
            if const_expr(M_BLOCKS * BM != m):
                off = (row < m_i).select(off, _OOB)
            _bstore(v, c_rsrc, off, C_AUX)

        def rdc_post(m_off, n_off):
            """RDC: the (row, pair) stores that go out under the last half step's MFMAs, and the first row left."""
            post = {}
            if const_expr(RDC == 1):
                rows = [(p_, t0_) for p_, t0_ in EARLY_SLOTS]
                for i, t0 in rows:
                    for p in range_constexpr(NS // 2):
                        post.setdefault(min(t0 + p, MS * NS - 1), []).append(
                            lambda out, i=i, p=p: rdc_store(i, p, lambda f: out[f], m_off, n_off)
                        )
                return post, len(rows)
            for i in RDC2_ROWS:
                for p in range_constexpr(NS // 2):
                    post.setdefault((i + 1) * NS + 2 * p + 1, []).append(
                        lambda out, i=i, p=p: rdc_store(i, p, lambda f: out[f], m_off, n_off)
                    )
            return post, len(RDC2_ROWS)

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

        # first K block of this workgroup's items
        rot = 0
        if const_expr(KROT):
            if const_expr(KROT_MODE):
                # KROT_MODE S: the start point also steps every S workgroups of an XCD, so the workgroups sharing
                # an XCD's L2 do not all request the same K block at once
                kq = (bid % _XCDS + bid // (_XCDS * KROT_MODE)) % KROT
            else:
                kq = bid % _XCDS % KROT
            rot = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(kq * LOOPS // KROT)))
        def nr_tile_of():
            nbid = bid + _CUS
            if const_expr(KROT and KROT_MODE):
                nkq = (nbid % _XCDS + nbid // (_XCDS * KROT_MODE)) % KROT
                nrot = fx.Int32(nkq * LOOPS // KROT)
            elif const_expr(KROT):
                nrot = fx.Int32(nbid % _XCDS % KROT * LOOPS // KROT)
            else:
                nrot = fx.Int32(0)
            nr_m, nr_n = tile_of(nbid)
            return (nr_m, nr_n, nbid < fx.Int32(GRID), nrot)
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
        if const_expr(RING):
            for j in range_constexpr(1, RING):
                for op in dma_stage(j, j, first):
                    op()
        elif const_expr(not JIT_A):
            b3_pre = dma_ops(b_rsrc, b_lds_i64, BN, first[1], None, B_DMA, 2, 2, first[2], first[3]) if B3 else []
            for op in dma_stage(1, 1, first) + pf_ops(PF - 1, first) + (dma_a(2, 2, first) if A3 else []) + b3_pre:
                op()
        if const_expr(ROUNDS):
            n_rounds = arith.index_cast(T.index, _as_i32(tiles_i // _CUS)) if MRT and WALK_RT else ROUNDS
            for t in range(0, n_rounds, 1):
                vb = bid + t * HEAD
                m_off, n_off = tile_of(vb)
                cur = (m_off, n_off, None, rot)
                nxt = None
                if const_expr(HEAD == _CUS and not ONE_TILE):
                    vn = vb + HEAD
                    nm_off, nn_off = tile_of(vn)
                    in_head = vn < (tiles_i if MRT else fx.Int32(TILES))
                    nxt = (nm_off, nn_off, in_head, rot)
                def body(live, cur=cur, nxt=nxt, m_off=m_off, n_off=n_off):
                    LIVE[0] = live
                    DEL[0] = int(HALF in (2, 3) and live < NS)
                    if const_expr(RDC):
                        post, p_late = rdc_post(m_off, n_off)
                    else:
                        post, p_late = early_post(m_off, n_off) if EARLY else (None, 0)
                    acc = k_loop(cur, LOOPS, None if nxt is None else functools.partial(dma_stage, 0, 0, nxt), post)
                    if const_expr(RDC):
                        for i in range_constexpr(p_late, MS):
                            for p in range_constexpr(NS // 2):
                                rdc_store(i, p, lambda f, acc=acc: acc[f], m_off, n_off)
                    else:
                        store_c(m_off, n_off, lambda f, acc=acc: acc[f], p_late)
                    LIVE[0] = NS
                    DEL[0] = 0

                if const_expr(HALF):
                    dead = (n_off == fx.Int32((N_BLOCKS - 1) * BN)) & (wid % WN == fx.Int32(WN - 1))
                    flag = fx.Int32(rocdl.readfirstlane(T.i32, _as_i32(dead.select(fx.Int32(1), fx.Int32(0)))))
                    if flag == fx.Int32(1):
                        body(VLIVE)
                    else:
                        body(NS)
                else:
                    body(NS)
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

    if MRT:

        @flyc.jit
        def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, m: fx.Int32, grid: fx.Int32, stream: fx.Stream):
            gemm_family_tiled(A, B, C, W, m).launch(grid=(fx.Int64(grid), 1, 1), block=(THREADS, 1, 1), stream=stream)

        return launch, 0

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, stream: fx.Stream):
        gemm_family_tiled(A, B, C, W, fx.Int32(m)).launch(grid=(GRID, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch, ws_bytes // 4


@functools.cache
def compiled(
    m, n, k, BM, BN, GROUP_N, SPLIT=1, ROW_GROUPS=False, LATE_READS=0, ONE_TILE=False, JIT_A=0, PF=0, PF_SPLIT=1, XFER=0, C_AUX=_C_AUX,
    A3=0, B3=0, KROT=0, EPF=0, EARLY=0, E_RG=2, E_SG=2, DMA_FRONT=0, STAGGER=0, STAG_MODE=0, STAG_N=1, RING=0, ZACC=0, RDC=0, WM=2, WN=2, KROT_MODE=0, UNR=0, NPF=0, DMA_SPLIT=0, RING_CUT=None, HALF=0,
):
    """The kernel for one shape and tile, compiled with its leading kernel arguments preloaded into user SGPRs and its
    first 64 accumulator fragments in AGPRs; and the fp32 workspace it needs (0: none)."""
    launch, ws_numel = _build(m, n, k, BM, BN, GROUP_N, SPLIT, ROW_GROUPS, LATE_READS, ONE_TILE, JIT_A, PF, PF_SPLIT, XFER, C_AUX, A3, B3, KROT, EPF, EARLY, E_RG, E_SG, DMA_FRONT, STAGGER, STAG_MODE, STAG_N, RING=RING, ZACC=ZACC, RDC=RDC, WM=WM, WN=WN, KROT_MODE=KROT_MODE, UNR=UNR, NPF=NPF, DMA_SPLIT=DMA_SPLIT, RING_CUT=RING_CUT, HALF=HALF)
    dev = torch.cuda.current_device()
    a = torch.empty((m, k), dtype=torch.bfloat16, device=dev)
    b = torch.empty((n, k), dtype=torch.bfloat16, device=dev)
    c = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    w = torch.empty((max(ws_numel, 1),), dtype=torch.float32, device=dev)
    opts = {"amdgpu-kernarg-preload-count": 16, "amdgpu-mfma-vgpr-form": False}
    fn = flyc.compile[{"llvm_options": opts}](launch, a, b, c, w, fx.Stream(torch.cuda.current_stream(dev)))
    return fn, ws_numel


# The two layouts of the book's check (from p3A's m=1024 and m=2048 entries, GROUP_N 1 so any N block count
# walks): "cols" ("cols256": 256 rows, 64 a wave), every wave spans the tile's 96 columns (the dead half is fragment columns 3-5 of every wave);
# "waves", the tile's two 96-column halves sit on different waves (the dead half is two whole waves)
_CFG = {
    "cols": dict(BM=128, BN=96, GROUP_N=1, WM=4, WN=1, ONE_TILE=True, RING=3, KROT=4, KROT_MODE=4, EARLY=2, E_RG=1, E_SG=1, EPF=1, LATE_READS=2, C_AUX=19, RING_CUT=3),
    "cols256": dict(BM=256, BN=96, GROUP_N=1, WM=4, WN=1, ONE_TILE=True, RING=3, KROT=4, KROT_MODE=4, EARLY=2, E_RG=1, E_SG=1, EPF=1, LATE_READS=2, C_AUX=19, RING_CUT=3),
    "waves": dict(BM=128, BN=192, GROUP_N=1, ONE_TILE=True, RING=3, KROT=2, KROT_MODE=2, EARLY=2, E_RG=1, E_SG=1, EPF=1, LATE_READS=2, C_AUX=19, RING_CUT=7),
}


def run(*, a, b, trans_b, bias, out_dtype, out, layout="cols", half=0):
    if not (trans_b and bias is None and a.dtype == b.dtype == out.dtype == torch.bfloat16
            and a.is_contiguous() and b.is_contiguous() and out.is_contiguous()):
        raise NotImplementedError("bf16 contiguous a (m, k), b (n, k), no bias")
    fn, ws_numel = compiled(a.shape[0], b.shape[0], a.shape[1], HALF=half, **_CFG[layout])
    ws = torch.empty((ws_numel,), dtype=torch.float32, device=a.device) if ws_numel else out
    fn(a, b, out, ws, fx.Stream(torch.cuda.current_stream(a.device)))
