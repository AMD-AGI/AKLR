"""FP8 blockscale GEMM out = (a * a_scale) @ (b * b_scale).T in FlyDSL, N=3072, K=5120, b in aiter's 16x16 shuffle.

Two FlyDSL kernels serve the m range:
- a register-direct weight-streaming kernel for small and mid m: each workgroup owns a BM x BN output tile, its
  waves split K, B goes global->VGPR in MFMA operand order (the 16x16 shuffle makes each 16-row slab's K64
  block one contiguous KiB), A either the same way or, from m=17 on, by full-cache-line DMA into a per-wave
  XOR-swizzled LDS ring read back with ds_read_b128 into the same registers, each K128 partial is dequantized with its a/b scales into an fp32 accumulator, and the
  waves' partials are reduced in a fixed order through LDS before one bf16 store;
- an eight-wave 256x256x128 (or 128x256x128, or 256x192x128 with B halves of 128 and 64 columns on a permuted
  column map) LDS-pipelined kernel (half-M single FIFO, raw DMA, permlane epilogue) for large m.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Float8E4M3FN, Float32, T
from flydsl.expr.typing import Vector as Vec

_N = 3072
_K = 5120
_KB = _K // 128


def ceildiv(numer, denom):
    return (numer + denom - 1) // denom


def _rsrc(byte_iter, num_bytes):
    return rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(byte_iter, num_records_bytes=num_bytes))


def _load(vec_type, rsrc, byte_off):
    return rocdl.raw_ptr_buffer_load(
        vec_type, rsrc, fx.Int32(byte_off).ir_value(), fx.Int32(0).ir_value(), aux=ir.IntegerAttr.get(T.i32, 0)
    )


@functools.cache
def _compile_skinny(MF, NF, KW, S, sb_smem=False, sa_batch=False, sb_pernj=False, xcd_remap=False, a_lds=False):
    """Weight-streaming kernel: BM=16*MF, BN=16*NF, KW waves split the 40 K128 blocks, S blocks of loads in flight.

    sb_smem loads the wave-uniform b scales with scalar loads up front; sa_batch (MF=1) loads the a scales of four
    K blocks per vector load and hands each lane its row's value with ds_bpermute.
    a_lds loads A by LDS DMA, each load 8 rows x 128 B (whole cache lines, where the MFMA layout touches half of
    16 lines), into a ring of S + 1 slots aliased with the reduction buffer; ds_read_b128 rebuilds the MFMA operand.
    """
    assert not sa_batch or MF == 1
    N, K, KB = _N, _K, _KB
    BM, BN = 16 * MF, 16 * NF
    assert KB % KW == 0
    G = N // BN
    assert not xcd_remap or G % 8 == 0
    # A BN that does not divide 128 lets one tile straddle two b-scale blocks (BN <= 128): the tile then
    # reads the b scales of both, and each 16-column sub-tile selects its block's.
    # sb_pernj instead gives each sub-tile its own b-scale load.
    assert BN <= 128
    SBN = 1 if 128 % BN == 0 else (NF if sb_pernj else 2)
    PERNJ = SBN == NF and SBN > 1
    KPW = KB // KW
    NT = 64 * KW
    RED = KW * MF * NF * 256
    SLOTS = MF * NF * 64
    # a_lds: each wave's A ring, (S + 1) slots of MF 16-row x 128 B tiles, aliased with red.
    RING_W = (S + 1) * MF * 2048
    LDS_F32 = max(RED, KW * RING_W // 4) if a_lds else RED
    assert LDS_F32 * 4 <= 160 * 1024

    @fx.struct
    class SkLds:
        red: fx.Array[Float32, LDS_F32, 16]

    @flyc.kernel(known_block_size=[NT, 1, 1])
    def skinny_kernel(
        argA: fx.Tensor,
        argB: fx.Tensor,
        argC: fx.Tensor,
        argScaleA: fx.Tensor,
        argScaleB: fx.Tensor,
        M: fx.Int32,
    ):
        v4i32 = T.vec(4, T.i32)
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = fx.Int32(rocdl.readfirstlane(T.i32, (tid // 64).ir_value()))
        ln = lane % 16
        lg = lane // 16
        pid_n = fx.block_idx.x
        if const_expr(xcd_remap):
            # N // BN is a multiple of 8, so a WG's XCD is block_idx.x % 8: each XCD owns a contiguous
            # run of N tiles.
            pid_n = (pid_n % 8) * (G // 8) + pid_n // 8
        pid_m = fx.block_idx.y

        rows_left = M - pid_m * BM
        rows = (rows_left < BM).select(rows_left, BM)
        a_base = fx.add_offset(fx.recast_iter(fx.Uint8, fx.get_iter(argA)), fx.Int64(pid_m) * (BM * K))
        a_rsrc = _rsrc(a_base, rows * K)
        b_base = fx.add_offset(fx.recast_iter(fx.Uint8, fx.get_iter(argB)), fx.Int64(pid_n) * (BN * K))
        b_rsrc = _rsrc(b_base, BN * K)
        sa_rsrc = _rsrc(fx.recast_iter(fx.Uint8, fx.get_iter(argScaleA)), M * (KB * 4))
        sb_rsrc = _rsrc(fx.recast_iter(fx.Uint8, fx.get_iter(argScaleB)), (N // 128) * KB * 4)
        c_base = fx.add_offset(fx.get_iter(argC), fx.Int64(pid_m) * (BM * N))
        c_rsrc = _rsrc(fx.recast_iter(fx.Uint8, c_base), rows * (N * 2))

        kb0 = wave * KPW
        a_lane = ln * K + lg * 16
        b_lane = lg * 256 + ln * 16
        sa_lane = pid_m * BM + ln
        if const_expr(PERNJ):
            nblks = [(pid_n * BN + nj * 16) // 128 for nj in range(NF)]
        else:
            nblks = [(pid_n * BN) // 128, (pid_n * BN + BN - 1) // 128][:SBN]
        first_blk = [((pid_n * BN + nj * 16) // 128) == nblks[0] for nj in range(NF)] if const_expr(SBN > 1) else []

        def kb_of(j):
            return kb0 + j

        def sb_scalar(j, q):
            addr = (nblks[q] * KB + kb_of(j)) * 4
            r = _llvm.inline_asm(
                T.f32,
                [sb_rsrc, fx.Int32(addr).ir_value()],
                "s_buffer_load_dword $0, $1, $2",
                "=&s,s,s,~{memory}",
                has_side_effects=True,
            )
            return r

        NSB = KPW * SBN
        sb_pre = [None] * NSB
        sb_waited = [None] * NSB
        if const_expr(sb_smem):
            for j in range_constexpr(KPW):
                for q in range_constexpr(SBN):
                    sb_pre[j * SBN + q] = sb_scalar(j, q)

        sa_pre = []
        if const_expr(sa_batch):
            for i in range_constexpr(ceildiv(KPW, 4)):
                sa_pre.append(_load(T.i32, sa_rsrc, ((kb0 + 4 * i + lg) * M + pid_m * BM + ln) * 4))

        def sa_get(j):
            src = sa_pre[j // 4]
            idx = ((j % 4) * 16 + ln) * 4
            v = rocdl.ds_bpermute(T.i32, fx.Int32(idx).ir_value(), src)
            return _llvm.bitcast(T.f32, v)

        lds = fx.SharedAllocator().allocate(SkLds).peek()
        red_ptr = lds.red.ptr
        if const_expr(a_lds):
            # Full-line A: lane r*8+s loads row r (+8 for the second load), chunk s ^ r, into LDS slot lane.
            fl_r = lane // 8
            fl_src = fl_r * K + ((lane % 8) ^ fl_r) * 16
            ring_base = fx.add_offset(
                fx.recast_iter(fx.Uint8, red_ptr), fx.make_int_tuple((wave * RING_W).ir_value())
            )
            rd_r = ln % 8
            rd_u = (ln // 8) * 64 + rd_r * 8 + (lg ^ rd_r)

        def issue_a_lds(j):
            kb = kb_of(j)
            slot = j % (S + 1)
            for mi in range_constexpr(MF):
                for h in range_constexpr(2):
                    dst = _lds_byte_ptr(ring_base, ((slot * MF + mi) * 2 + h) * 1024)
                    rocdl.raw_ptr_buffer_load_lds(
                        a_rsrc,
                        dst,
                        fx.Int32(16),
                        fl_src + (mi * 16 + h * 8) * K + kb * 128,
                        fx.Int32(0),
                        fx.Int32(0),
                        fx.Int32(0),
                    )

        def read_a_lds(j):
            slot = j % (S + 1)
            res = []
            for mi in range_constexpr(MF):
                base = wave * (RING_W // 4) + (slot * MF + mi) * 512
                x0 = fx.ptr_load(red_ptr + fx.Int64(base + rd_u * 4), result_type=fx.Vector.make_type(4, fx.Float32))
                x1 = fx.ptr_load(
                    red_ptr + fx.Int64(base + (rd_u ^ 4) * 4), result_type=fx.Vector.make_type(4, fx.Float32)
                )
                res.append((Vec(x0).bitcast(fx.Int32), Vec(x1).bitcast(fx.Int32)))
            return res

        def issue(j):
            kb = kb_of(j)
            if const_expr(a_lds):
                issue_a_lds(j)
            bs = []
            for nj in range_constexpr(NF):
                off = b_lane + nj * 16 * K + kb * 2048
                bs.append((_load(v4i32, b_rsrc, off), _load(v4i32, b_rsrc, off + 1024)))
            as_ = []
            sas = []
            for mi in range_constexpr(MF):
                if const_expr(not a_lds):
                    off = a_lane + mi * 16 * K + kb * 128
                    as_.append((_load(v4i32, a_rsrc, off), _load(v4i32, a_rsrc, off + 64)))
                if const_expr(not sa_batch):
                    sas.append(_load(T.f32, sa_rsrc, (kb * M + sa_lane + mi * 16) * 4))
            sb = None if const_expr(sb_smem) else [_load(T.f32, sb_rsrc, (nblks[q] * KB + kb) * 4) for q in range(SBN)]
            return bs, as_, sas, sb

        def cat8(pair):
            x0 = Vec(pair[0])
            x1 = Vec(pair[1])
            return Vec.from_elements([x0[i] for i in range(4)] + [x1[i] for i in range(4)], fx.Int32)

        accs = [[Vec.filled(4, 0.0, fx.Float32) for _ in range(NF)] for _ in range(MF)]
        pending = [None] * KPW
        for j in range_constexpr(min(S, KPW)):
            pending[j] = issue(j)
        OPS = NF * 2 + MF * 2 + (0 if sa_batch else MF) + (0 if sb_smem else SBN)
        for j in range_constexpr(KPW):
            bs, as_, sas, sb = pending[j]
            if const_expr(a_lds):
                # A(j)'s DMA is the first op of its stage: everything issued after it may stay in flight.
                rocdl.sched_barrier(0)
                rocdl.s_waitcnt(vmcnt=OPS - MF * 2 + min(S - 1, KPW - 1 - j) * OPS)
                rocdl.sched_barrier(0)
                as_ = read_a_lds(j)
                rocdl.sched_barrier(0)
            if const_expr(j + S < KPW):
                pending[j + S] = issue(j + S)
            if const_expr(sb_smem and j == 0):
                # LLVM does not track the inline-asm scalar loads: every use reads the b scales through
                # this wait, whose outputs are tied to them.
                st = ir.Type.parse("!llvm.struct<(" + ", ".join(["f32"] * NSB) + ")>")
                w = _llvm.inline_asm(
                    st,
                    list(sb_pre),
                    "s_waitcnt lgkmcnt(0)",
                    ",".join(["=s"] * NSB + [str(i) for i in range(NSB)]),
                    has_side_effects=True,
                )
                for i in range_constexpr(NSB):
                    sb_waited[i] = _llvm.extractvalue(T.f32, w, [i])
            if const_expr(sa_batch):
                sas = [sa_get(j)]
            b8 = [cat8(p) for p in bs]
            a8 = [cat8(p) for p in as_]
            sbf = [fx.Float32(sb_waited[j * SBN + q] if const_expr(sb_smem) else sb[q]) for q in range(SBN)]
            if const_expr(SBN > 1):
                sb_nj = sbf if const_expr(PERNJ) else [first_blk[nj].select(sbf[0], sbf[1]) for nj in range(NF)]
            for mi in range_constexpr(MF):
                if const_expr(SBN > 1):
                    svs = [Vec.filled(4, fx.Float32(sas[mi]) * sb_nj[nj], fx.Float32) for nj in range(NF)]
                else:
                    svs = [Vec.filled(4, fx.Float32(sas[mi]) * sbf[0], fx.Float32)]
                for nj in range_constexpr(NF):
                    sv = svs[nj if const_expr(SBN > 1) else 0]
                    p = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                        T.vec(4, T.f32),
                        [b8[nj], a8[mi], Vec.filled(4, 0.0, fx.Float32), 0, 0, 0, fx.Int32(0), 0, fx.Int32(0)],
                    )
                    accs[mi][nj] = fx.fma(Vec(p), sv, accs[mi][nj])

        if const_expr(a_lds):
            gpu.barrier()
        for mi in range_constexpr(MF):
            for nj in range_constexpr(NF):
                fx.ptr_store(
                    accs[mi][nj], red_ptr + fx.Int64(wave * (MF * NF * 256) + (mi * NF + nj) * 256 + lane * 4)
                )
        gpu.barrier()

        def reduce_store(sl):
            frag = sl // 64
            fl = sl % 64
            mi = frag // NF
            nj = frag % NF
            tot = None
            for w in range_constexpr(KW):
                v = fx.ptr_load(
                    red_ptr + fx.Int64(w * (MF * NF * 256) + frag * 256 + fl * 4),
                    result_type=fx.Vector.make_type(4, fx.Float32),
                )
                tot = v if const_expr(w == 0) else tot + v
            out_v = Vec(tot).to(fx.BFloat16)
            row = mi * 16 + fl % 16
            col = pid_n * BN + nj * 16 + (fl // 16) * 4
            rocdl.raw_ptr_buffer_store(
                Vec(out_v).ir_value(),
                c_rsrc,
                fx.Int32((row * N + col) * 2).ir_value(),
                fx.Int32(0).ir_value(),
                aux=ir.IntegerAttr.get(T.i32, 0),
            )

        for base in range_constexpr(0, SLOTS, NT):
            sl = tid + base
            if const_expr(base + NT <= SLOTS):
                reduce_store(sl)
            else:
                if sl < SLOTS:
                    reduce_store(sl)

    @flyc.jit
    def launch_skinny(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        scaleA: fx.Tensor,
        scaleB: fx.Tensor,
        M: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        skinny_kernel(A, B, C, scaleA, scaleB, M).launch(
            grid=(N // BN, ceildiv(M, BM), 1),
            block=(NT, 1, 1),
            stream=stream,
        )

    return launch_skinny


def _buffer_resource(tensor, num_records_bytes):
    buffer = rocdl.make_buffer_tensor(tensor, num_records_bytes=num_records_bytes)
    return rocdl.get_buffer_rsrc(fx.get_iter(buffer))


def _lds_byte_ptr(ptr, byte_offset):
    return fx.to_llvm_ptr(
        fx.add_offset(fx.recast_iter(fx.Uint8, ptr), fx.make_int_tuple(byte_offset))
    )


def compile_gemm_fp8_8wave(
    TILE_M,
    TILE_N,
    TILE_K,
    N,
    K,
    pid_swizzle=True,
    permlane_epilogue=True,
    preshuffle_b=False,
    merge=False,
):
    """Compile the half-M single-FIFO blockscale kernel with raw A/B DMA.

    Scalar B scales, one-phase-ahead B_l reads, and four scalar FMAs per new
    MFMA retain the validated split pipeline. There are no s_setprio changes.
    preshuffle_b uses the FP8 (16, 16) weight shuffle, without gate/up interleave.
    Its coalesced raw B DMA retains the plain path's load count and scheduling.
    B scales use scalar buffer loads directly, without LDS staging.
    merge drops barrier pairs between DOT phases, keeping the DMA issue order: bit 0 runs each
    slice's two A_t DOTs in one interval, bit 1 its two A_b DOTs, bit 2 all four DOTs of a slice
    (A_b then gets its own registers). Outputs are bitwise those of merge=0.
    """
    assert (TILE_M, TILE_N, TILE_K) in ((256, 256, 128), (128, 256, 128), (256, 192, 128), (128, 192, 128))
    # TILE_N 192: B_l holds the 128 columns of b-scale block j, B_r 64 columns of block 16 + j // 2
    # (columns 2048 + 64 j), so neither half straddles a b-scale block.
    SPLIT = TILE_N == 192
    if SPLIT:
        assert N == 3072 and preshuffle_b and permlane_epilogue
    if preshuffle_b:
        assert N % 16 == 0 and K % 256 == 0
    BLOCK_M = TILE_M // 2
    BLOCK_N = 128 if SPLIT else TILE_N // 2
    BLOCK_N_R = 64 if SPLIT else BLOCK_N
    B_R_CHUNKS = BLOCK_N_R // 64
    BLOCK_K = TILE_K
    # BLOCK_M is split into two halves to reduce A VGPRs.
    M_SLICES = 2
    PHASE_M_REP = BLOCK_M // 32 // M_SLICES
    assert N % 8 == 0
    # Only descriptor-relative WG spans, including speculative prefetches,
    # must fit signed i32. Whole matrices may extend past 4 GiB.
    assert TILE_M * K + 2 * TILE_K < 2**31
    assert TILE_N * K + 2 * TILE_K * (16 if preshuffle_b else 1) < 2**31
    assert TILE_M * N * 2 < 2**31
    element_type = fx.Float8E4M3FN
    elements_per_128b = 16  # 128bit / fp8(8bit)
    scaleA_stride = K // 128
    scaleB_rows = TILE_N // 128
    scaleB_elems = scaleB_rows * scaleA_stride

    @flyc.jit
    def get_pids_950(pid, M, GRID_MN, NUM_XCDS, GROUP_SIZE_M):
        num_pid_m = (M + TILE_M - 1) // TILE_M
        num_pid_n = ceildiv(N, TILE_N)
        if const_expr(NUM_XCDS != 1):
            pids_per_xcd = (GRID_MN + NUM_XCDS - 1) // NUM_XCDS
            tall_xcds = GRID_MN % NUM_XCDS
            tall_xcds = (tall_xcds == 0).select(NUM_XCDS, tall_xcds)
            xcd = pid % NUM_XCDS
            local_pid = pid // NUM_XCDS
            if xcd < tall_xcds:
                pid = xcd * pids_per_xcd + local_pid
            else:
                pid = (
                    tall_xcds * pids_per_xcd
                    + (xcd - tall_xcds) * (pids_per_xcd - 1)
                    + local_pid
                )
        if const_expr(GROUP_SIZE_M == 1):
            pid_m = pid // num_pid_n
            pid_n = pid % num_pid_n
        else:
            num_pid_in_group = GROUP_SIZE_M * num_pid_n
            group_id = pid // num_pid_in_group
            first_pid_m = group_id * GROUP_SIZE_M
            remaining_pid_m = num_pid_m - first_pid_m
            group_size_m = (remaining_pid_m < GROUP_SIZE_M).select(
                remaining_pid_m, GROUP_SIZE_M
            )
            pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
            pid_n = (pid % num_pid_in_group) // group_size_m
        return pid_m, pid_n

    # Pad each eight rows by 16 bytes and each sixteen rows by another 32.
    A_GROUP = 8 * BLOCK_K + 16
    a_lds_elems = (BLOCK_M // 16) * (2 * A_GROUP + 32)
    b_lds_elems = (BLOCK_N // 16) * (2 * A_GROUP + 32)

    # A/B ping-pong tiles use 132 KiB; ScaleA uses another 4 KiB.
    # ScaleB is wave-uniform and stays on the scalar global-memory path.
    @fx.struct
    class LDS:
        a_t0: fx.Array[Float8E4M3FN, a_lds_elems, 16]
        a_b0: fx.Array[Float8E4M3FN, a_lds_elems, 16]
        a_t1: fx.Array[Float8E4M3FN, a_lds_elems, 16]
        a_b1: fx.Array[Float8E4M3FN, a_lds_elems, 16]
        b_l0: fx.Array[Float8E4M3FN, b_lds_elems, 16]
        b_l1: fx.Array[Float8E4M3FN, b_lds_elems, 16]
        b_r0: fx.Array[Float8E4M3FN, b_lds_elems, 16]
        b_r1: fx.Array[Float8E4M3FN, b_lds_elems, 16]
        # scale a ping-pong LDS
        scale_a0: fx.Array[Float32, 512, 4]
        scale_a1: fx.Array[Float32, 512, 4]

    @flyc.kernel(known_block_size=[512, 1, 1])
    def gemm_kernel(
        argA: fx.Tensor,
        argB: fx.Tensor,
        argC: fx.Tensor,
        argScaleA: fx.Tensor,
        argScaleB: fx.Tensor,
        M: fx.Int32,
    ):
        tid = fx.thread_idx.x
        wave_id = tid // 64
        num_pid_n = ceildiv(N, TILE_N)
        if const_expr(pid_swizzle):
            # Match launch grid; the restricted target prevents OCKL inlining.
            grid_mn = ceildiv(M, TILE_M) * num_pid_n
            bid_x, bid_y = get_pids_950(fx.block_idx.x, M, grid_mn, 8, 4)
        else:
            bid_x = fx.block_idx.x // num_pid_n
            bid_y = fx.block_idx.x % num_pid_n

        # Rebase global pointers in i64 before building buffer descriptors.
        # All DMA/store offsets below are local to this WG; physical row
        # strides and the ScaleA/ScaleB descriptors remain unchanged.
        a_iter = fx.add_offset(
            fx.recast_iter(element_type, fx.get_iter(argA)),
            fx.Int64(bid_x) * TILE_M * K,
        )
        b_iter = fx.add_offset(
            fx.recast_iter(element_type, fx.get_iter(argB)),
            fx.Int64(bid_y) * TILE_N * K,
        )
        c_iter = fx.add_offset(
            fx.get_iter(argC),
            fx.Int64(bid_x) * TILE_M * N + fx.Int64(bid_y) * TILE_N,
        )
        a_rows_left = M - bid_x * TILE_M
        b_rows_left = N - bid_y * TILE_N
        a_rows = (a_rows_left < TILE_M).select(a_rows_left, TILE_M)
        b_rows = (b_rows_left < TILE_N).select(b_rows_left, TILE_N)
        C_2d = fx.make_view(c_iter, fx.make_layout((TILE_M, 256 if SPLIT else TILE_N), (N, 1)))

        a_num_bytes = a_rows * K
        b_num_bytes = b_rows * K

        def dma_resource(src_iter, num_bytes, byte_offset):
            base = fx.add_offset(
                fx.recast_iter(fx.Uint8, src_iter), fx.Int64(byte_offset)
            )
            # Keep the original end address, including empty tail halves.
            remaining = num_bytes - byte_offset
            remaining = (remaining > 0).select(remaining, fx.Int32(0))
            return rocdl.get_buffer_rsrc(
                rocdl.make_buffer_ptr(base, num_records_bytes=remaining)
            )

        # Include row-stride gaps, but stop at the last valid row/column.
        C = rocdl.make_buffer_tensor(
            C_2d, num_records_bytes=((a_rows - 1) * N + b_rows) * 2
        )

        ### all needed copy atom
        buffer_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), element_type)
        lds_copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), element_type)

        ### Allocate LDS.
        lds = fx.SharedAllocator().allocate(LDS).peek()

        # ScaleB still needs a global descriptor for the two scalar K-tile loads.
        scaleB_rsrc = _buffer_resource(
            argScaleB,
            num_records_bytes=ceildiv(N, 128) * scaleA_stride * 4,
        )

        ### read LDS layout and write LDS layout. AC copy tile
        ### LDS using dual padding to avoid swizzle. each 8 rows padded 16 elements and each 16 rows padded another 32 elements.
        _wr = fx.make_layout(
            ((8, 2, BLOCK_M // 16), BLOCK_K),
            ((BLOCK_K, 8 * BLOCK_K + 16, 2 * (8 * BLOCK_K + 16) + 32), 1),
        )
        _rd = fx.make_layout(
            ((2, BLOCK_M // 16, 8), (32, BLOCK_K // 32)),
            ((8 * BLOCK_K + 16, 2 * (8 * BLOCK_K + 16) + 32, BLOCK_K), (1, 32)),
        )
        ### LDS A write layout and read layout.
        ldsA_t_wr = [fx.make_view(lds.a_t0.ptr, _wr), fx.make_view(lds.a_t1.ptr, _wr)]
        ldsA_b_wr = [fx.make_view(lds.a_b0.ptr, _wr), fx.make_view(lds.a_b1.ptr, _wr)]
        ldsA_t_rd = [fx.make_view(lds.a_t0.ptr, _rd), fx.make_view(lds.a_t1.ptr, _rd)]
        ldsA_b_rd = [fx.make_view(lds.a_b0.ptr, _rd), fx.make_view(lds.a_b1.ptr, _rd)]
        ### LDS B would have different read layout when preshuffled.
        ### LDS B write layout is not useless when preshuffled.
        if const_expr(preshuffle_b):
            # [N, K] weight is preshuffled to [N//16, K//128, 4k2, 2k1, 16n0, 16k0] layout
            # in LDS[128n, 128k] is preshuffled to [8n1, 4k2, 2k1, 16n0, 16k0] layout
            # k_perm still assigns each MFMA lane the same contiguous 32 K values.
            _b_rd = fx.make_layout(
                ((16, BLOCK_N // 16), (16, BLOCK_K // 16)),
                ((16, BLOCK_K * 16), (1, 256)),
            )
            _b_rd_r = fx.make_layout(
                ((16, BLOCK_N_R // 16), (16, BLOCK_K // 16)),
                ((16, BLOCK_K * 16), (1, 256)),
            )
        else:
            _b_rd = _rd
            _b_rd_r = _rd
        ldsB_l_wr = [fx.make_view(lds.b_l0.ptr, _wr), fx.make_view(lds.b_l1.ptr, _wr)]
        ldsB_r_wr = [fx.make_view(lds.b_r0.ptr, _wr), fx.make_view(lds.b_r1.ptr, _wr)]
        ldsB_l_rd = [
            fx.make_view(lds.b_l0.ptr, _b_rd),
            fx.make_view(lds.b_l1.ptr, _b_rd),
        ]
        ldsB_r_rd = [
            fx.make_view(lds.b_r0.ptr, _b_rd_r),
            fx.make_view(lds.b_r1.ptr, _b_rd_r),
        ]

        # MMA computes transposed C: B is operand A, A is operand B.
        # The (4,2) MMA wave grid therefore partitions four N and two M groups.
        mma_atom = fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, element_type)
        )
        mma_atom = fx.atom_set_value(mma_atom, "scale_a", fx.Int32(0))
        mma_atom = fx.atom_set_value(mma_atom, "scale_b", fx.Int32(0))
        ### Scaled-MFMA specification: k_perm = fx.make_layout(((16, 2), 4), ((1, 64), 16)).
        ### Each lane processes 32 K elements in two contiguous 16-element segments.
        ### Here each lane instead processes 32 consecutive K elements. Applying the
        ### same permutation to A and B preserves the result despite the different mapping.
        ### The specification decomposes A as: A [16m, 128k] -> [16m, [2k2, 4k1, 16k0]].
        ### The current mapping is equivalent to decomposing and then permuting A:
        ### A.view(16, 2, 4, 16).permute(0, 2, 1, 3).contineous().view(16,128)
        ### A*B = A.view(16, 2, 4, 16).permute(0, 2, 1, 3).contineous().view(16,128) * B.view(16, 2, 4, 16).permute(0, 2, 1, 3).contineous().view(16,128)
        k_perm = fx.make_layout((32, 4), (1, 32))
        # 8waves: 4 waves on MMA 'logical M' dimension(operand A) and 2 waves  on MMA 'logical N' dimension(operand B)
        tiled_mma = fx.make_tiled_mma(
            mma_atom, fx.make_layout((4, 2, 1), (1, 4, 0)), (None, None, k_perm)
        )
        # 8waves: tensor A is the MFMA operand B, tensor B is the MFMA operand A.
        # physical A is operand B and physical B is operand A.
        # In physical world, 2 waves on real M(logical N) dimension and 4 waves on real N(logical M) dimension.
        copy_a = fx.make_tiled_copy_B(lds_copy_atom, tiled_mma).get_slice(tid)
        copy_b = fx.make_tiled_copy_A(lds_copy_atom, tiled_mma).get_slice(tid)
        s2r_src0_B_l = copy_b.partition_S(ldsB_l_rd[0])
        s2r_src0_B_r = copy_b.partition_S(ldsB_r_rd[0])
        s2r_src1_B_l = copy_b.partition_S(ldsB_l_rd[1])
        s2r_src1_B_r = copy_b.partition_S(ldsB_r_rd[1])

        thr_mma = tiled_mma.thr_slice(tid)

        def _a_m_slice_view(src, m_slice):
            return fx.flat_divide(src, (BLOCK_M // M_SLICES, BLOCK_K))[
                None, None, m_slice, 0
            ]

        # Both M slices reuse 16 A dwords per lane. The WG and full C
        # fragments stay 256x256.
        frag_A_t = thr_mma.make_fragment_B(_a_m_slice_view(ldsA_t_rd[0], 0))
        frag_B_l = thr_mma.make_fragment_A(ldsB_l_rd[0])
        frag_B_r = thr_mma.make_fragment_A(ldsB_r_rd[0])

        dest_frag_A_t = copy_a.retile(frag_A_t)
        # merge & 4 runs a whole M slice in one barrier interval: A_b then needs its own registers.
        frag_A_b = thr_mma.make_fragment_B(_a_m_slice_view(ldsA_t_rd[0], 0)) if const_expr(merge & 4) else frag_A_t
        dest_frag_A_b = copy_a.retile(frag_A_b) if const_expr(merge & 4) else dest_frag_A_t
        dest_frag_B_l = copy_b.retile(frag_B_l)
        dest_frag_B_r = copy_b.retile(frag_B_r)

        # Four full accumulators survive both M slices; only the partial FIFO shrinks.
        bC_tl = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, 0, 0]
        bC_tl = fx.composition(
            bC_tl, fx.make_ordered_layout((BLOCK_N, BLOCK_M), (1, 0))
        )

        bC_r = fx.flat_divide(C, (BLOCK_M, BLOCK_N_R))[None, None, 0, 0]
        bC_r = fx.composition(
            bC_r, fx.make_ordered_layout((BLOCK_N_R, BLOCK_M), (1, 0))
        )
        frag_C_tl = thr_mma.make_fragment_C(bC_tl)
        frag_C_tr = thr_mma.make_fragment_C(bC_r)
        frag_C_bl = thr_mma.make_fragment_C(bC_tl)
        frag_C_br = thr_mma.make_fragment_C(bC_r)
        # frag_P VGPRs is half of frag_C_tl VGPRs.
        c_slice = fx.flat_divide(bC_tl, (BLOCK_N, BLOCK_M // M_SLICES))[
            None, None, 0, 0
        ]
        frag_P = thr_mma.make_fragment_C(c_slice)  # One 16-f32 FIFO.

        N_REP = BLOCK_N // 64
        NL = N_REP
        NR = BLOCK_N_R // 64
        ### Ascale layout: groups = K //128, [groups, M//256, 256m]
        ### Each K iteration needs 256 scales for its 256 rows (A top + A bottom).
        ### Each lane loads one dword. The 512 lanes load two copies of the same
        ### 256 A scales, so there are only 256 distinct scale values.
        scaleA_iter = fx.get_iter(argScaleA)
        scaleA_num_bytes = M * scaleA_stride * 4
        lane_id = tid % 64
        wave_m = wave_id // 4
        scale_a_lds = [
            fx.make_view(lds.scale_a0.ptr, fx.make_layout(512, 1)),
            fx.make_view(lds.scale_a1.ptr, fx.make_layout(512, 1)),
        ]
        scale_lds_copy_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        scale_wave_dst_offset = rocdl.readfirstlane(T.i32, (tid * 4).ir_value())

        def _scale_dst_ptr(root_view, byte_offset):
            return _lds_byte_ptr(fx.get_iter(root_view), byte_offset)

        scale_row = tid % TILE_M
        scale_lane_src_offset = scale_row * 4
        scale_src_tile_base = bid_x * TILE_M * 4

        def async_copy_scale_a(lds_idx, ki):
            scale_dst = _scale_dst_ptr(scale_a_lds[lds_idx], scale_wave_dst_offset)
            rsrc = dma_resource(
                scaleA_iter, scaleA_num_bytes, scale_src_tile_base + ki * M * 4
            )
            rocdl.raw_ptr_buffer_load_lds(
                rsrc,
                scale_dst,
                fx.Int32(4),
                scale_lane_src_offset,
                fx.Int32(0),
                fx.Int32(0),
                fx.Int32(0),
            )

        def load_scale_b_inline(ki):
            addr = (bid_y * scaleB_elems + ki) * 4
            addr_r = addr + scaleA_stride * 4
            if const_expr(SPLIT):
                addr = (bid_y * scaleA_stride + ki) * 4
                addr_r = ((16 + bid_y // 2) * scaleA_stride + ki) * 4
            result_type = ir.Type.parse("!llvm.struct<(f32, f32)>")
            result = _llvm.inline_asm(
                result_type,
                [
                    scaleB_rsrc,
                    addr.ir_value(),
                    addr_r.ir_value(),
                ],
                "s_buffer_load_dword $0, $2, $3\n" "s_buffer_load_dword $1, $2, $4",
                "=&s,=&s,s,s,s,~{memory}",
                has_side_effects=True,
            )
            return Vec.from_elements(
                [
                    fx.Float32(_llvm.extractvalue(T.f32, result, [0])),
                    fx.Float32(_llvm.extractvalue(T.f32, result, [1])),
                ],
                fx.Float32,
            )

        # Default use the s_buffer_load_dword inline version because of current LLVM version bug.
        # scalar buffer lowering pass: SITargetLowering::lowerSBuffer()  can't accept MachineMemOperand argument
        # LLVM can't know the buffer source location. So extra waitcnt would be added by LLVM later and perf drop greatly.
        # LLVM upstreaming version llvm.amdgcn.ptr.s.buffer.load can handle this.
        # WA: use the inline for now and avoid the performance drop caused by the current LLVM bug.

        load_scale_b = load_scale_b_inline

        def lds_rd_scale_a(buf, bottom, m_slice=0):
            half_offset = bottom * BLOCK_M
            wave_copy_offset = wave_m * TILE_M
            scales = []
            for m0 in range_constexpr(PHASE_M_REP):
                scale_offset = (
                    wave_copy_offset
                    + half_offset
                    + wave_m * 16
                    + lane_id % 16
                    + (m_slice * PHASE_M_REP + m0) * 32
                )
                scale_src = fx.make_view(
                    fx.add_offset(
                        lds.scale_a0.ptr if buf == 0 else lds.scale_a1.ptr,
                        scale_offset,
                    ),
                    fx.make_layout(1, 1),
                )
                scale_frag = fx.make_fragment_like(scale_src)
                fx.copy(scale_lds_copy_atom, scale_src, scale_frag)
                scales.append(Vec(scale_frag.load())[0])
            return Vec.from_elements(scales, fx.Float32)

        def do_gemm(
            frag_C,
            frag_B,
            frag_A,
            dq_scale_a,
            dq_scale_b,
            dq_m_slice,
            n_prev=N_REP,
            n_cur=N_REP,
        ):
            # Half-M pipeline: M_SLICES=2, PHASE_M_REP=2, N_REP=2.
            # Per-lane fragment shapes for the 256x256x128 WG:
            #   frag_A [Kval, Mrep, Krep]: (32,2,1) fp8 -> 16 dwords
            #   frag_B [Kval, Nrep, Krep]: (32,2,1) fp8 -> 16 dwords
            #   frag_C [Cval, Nrep, Mrep]: (4,2,4) f32  -> 32 dwords/quadrant
            #   frag_P [Cval, Nrep, Mrep]: (4,2,2) f32  -> 16 dwords
            # These are logical register equivalents per fragment, not
            # additive physical VGPR allocations. A storage is reused across
            # M slices; both B fragments and all four C quadrants stay live.
            # One P FIFO is reused across slices/quadrants. dq_scale_a has
            # two f32 values; dq_scale_b is one wave-uniform scalar.

            # frag_P holds the previous phase's unscaled K128 dot product.
            # dq_scale_a/b and dq_m_slice describe that partial, not the current A/B.
            # Retire it into frag_C with FP32 FMA before reusing frag_P for the
            # current phase's MFMA, which starts from a zero accumulator.

            # Compiler-only sched_barrier fences preserve 4 scalar FMAs ->
            # 1 MFMA; the launch's -packed-fp32-ops disables FP32 packing.
            # This compute block uses fx.fma and the MFMA intrinsic, not
            # inline asm/early-clobber constraints. WG sync stays in the caller.

            # Hide the v_fmac_f32_e32 with mfma
            # v_mul_f32_e32 v18, s49, v18
            # v_fmac_f32_e32 v28, v14, v18
            # v_fmac_f32_e32 v29, v15, v18
            # v_fmac_f32_e32 v30, v16, v18
            # v_fmac_f32_e32 v31, v17, v18
            # v_mfma_f32_16x16x128_f8f6f4 v[14:17], v[168:175], v[194:201], 0....
            for m0 in range_constexpr(PHASE_M_REP):
                dq_scale = Vec(dq_scale_a)[m0] * dq_scale_b
                rocdl.sched_barrier(0)
                for n0 in range_constexpr(max(n_prev, n_cur)):
                    sub_frag_P = frag_P[None, n0, m0]
                    if const_expr(n0 < n_prev):
                        sub_frag_C = frag_C[None, n0, dq_m_slice * PHASE_M_REP + m0]
                        partial = Vec(sub_frag_P.load())
                        accum = Vec(sub_frag_C.load())
                        values = []
                        for elem in range_constexpr(4):
                            values.append(fx.fma(partial[elem], dq_scale, accum[elem]))
                        sub_frag_C.store(Vec.from_elements(values, fx.Float32))
                    rocdl.sched_barrier(0)
                    if const_expr(n0 < n_cur):
                        sub_frag_P.store(
                            rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                                T.vec(4, T.f32),
                                [
                                    Vec(frag_B[None, n0, 0].load()).bitcast(fx.Int32),
                                    Vec(frag_A[None, m0, 0].load()).bitcast(fx.Int32),
                                    Vec.filled(4, 0.0, fx.Float32),
                                    0,
                                    0,
                                    0,
                                    fx.Int32(0),
                                    0,
                                    fx.Int32(0),
                                ],
                            )
                        )
                    rocdl.sched_barrier(0)

        num_tiles = K // BLOCK_K
        assert num_tiles % 2 == 0

        def begin_compute_phase():
            rocdl.sched_barrier(0)
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        def end_compute_phase():
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        _s2r_Bl = [s2r_src0_B_l, s2r_src1_B_l]
        _s2r_Br = [s2r_src0_B_r, s2r_src1_B_r]

        def lds_rd_At(lds_idx, m_slice=0):
            src = copy_a.partition_S(_a_m_slice_view(ldsA_t_rd[lds_idx], m_slice))
            fx.copy(lds_copy_atom, src, dest_frag_A_t)

        def lds_rd_Ab(lds_idx, m_slice=0):
            src = copy_a.partition_S(_a_m_slice_view(ldsA_b_rd[lds_idx], m_slice))
            fx.copy(lds_copy_atom, src, dest_frag_A_b)

        def lds_rd_Bl(lds_idx):
            fx.copy(lds_copy_atom, _s2r_Bl[lds_idx], dest_frag_B_l, pred=None)

        def lds_rd_Br(lds_idx):
            fx.copy(lds_copy_atom, _s2r_Br[lds_idx], dest_frag_B_r, pred=None)

        # Scalar LDS bases plus static chunk offsets avoid per-load address
        # VGPRs. A and unshuffled B share the grouped-row / dual-padding map.
        _elem_bytes = element_type.width // 8  # fp8 = 1

        def dma_dst_ptr(root_view, byte_offset):
            # Keep a typed byte pointer until the final raw-DMA boundary,
            # so subsequent static chunk offsets stay byte-addressed.
            return fx.add_offset(
                fx.recast_iter(fx.Uint8, fx.get_iter(root_view)),
                fx.make_int_tuple(byte_offset),
            )

        # pyhip g2s TV layout: 512 threads = 64 rows x 8 K groups; 1x16 FP8 per thread.
        _g2s_tile, _g2s_tv = fx.make_layout_tv(
            fx.make_layout((8 * 8, 8), (8, 1)),
            fx.make_layout((1, elements_per_128b), (1, 1)),
        )
        _copy_g2s = fx.make_tiled_copy(buffer_copy_atom, _g2s_tv, _g2s_tile).get_slice(
            tid
        )
        _dst_stride = _copy_g2s.partition_D(ldsA_t_wr[0]).stride[1].to_py_value()

        # Per-wave LDS base in the dual-padding layout; readfirstlane is called once.
        _a_wave_off_elems = wave_id % 2 * (8 * BLOCK_K + 16) + wave_id // 2 * (
            2 * (8 * BLOCK_K + 16) + 32
        )
        _a_wave_off_bytes = rocdl.readfirstlane(
            T.i32, (_a_wave_off_elems * _elem_bytes).ir_value()
        )
        _b_wave_off_bytes = _a_wave_off_bytes  # Unshuffled B uses the same layout as A.

        dma_aT_dst = [
            dma_dst_ptr(ldsA_t_wr[0], _a_wave_off_bytes),
            dma_dst_ptr(ldsA_t_wr[1], _a_wave_off_bytes),
        ]
        dma_aB_dst = [
            dma_dst_ptr(ldsA_b_wr[0], _a_wave_off_bytes),
            dma_dst_ptr(ldsA_b_wr[1], _a_wave_off_bytes),
        ]
        dma_bL_dst = [
            dma_dst_ptr(ldsB_l_wr[0], _b_wave_off_bytes),
            dma_dst_ptr(ldsB_l_wr[1], _b_wave_off_bytes),
        ]
        dma_bR_dst = [
            dma_dst_ptr(ldsB_r_wr[0], _b_wave_off_bytes),
            dma_dst_ptr(ldsB_r_wr[1], _b_wave_off_bytes),
        ]

        # Per-thread (row, k) source mapping, matching pyhip a_lane_row = tid//8.
        a_lane_row = tid // 8
        a_lane_k = tid % 8 * elements_per_128b
        # Each group of 8 lanes copies one row per load (16 FP8 elements per lane).
        # 8 lane-rows per wave would divide BM/BN into 8 groups. each group is 16m/16n(16 contineous rows/columns).
        # 2 contineous lane-rows would have load A/B with stride of 16m/16n.
        a_local_row = a_lane_row % 8 * (BLOCK_M // 8) + a_lane_row // 8
        lane_src_offset = (a_local_row * K + a_lane_k) * _elem_bytes
        slice_chunk_src_offsets = [
            [
                lane_src_offset + (half * BLOCK_M + chunk * 8) * K * _elem_bytes
                for chunk in range_constexpr(BLOCK_M // 64)
            ]
            for half in range_constexpr(2)
        ]

        def raw_g2s(src_iter, num_bytes, dst_base, half, ki):
            byte_offset = fx.Int32(ki) * BLOCK_K * _elem_bytes
            rsrc = dma_resource(src_iter, num_bytes, byte_offset)
            for chunk in range_constexpr(BLOCK_M // 64):
                dest_lds_m0 = _lds_byte_ptr(
                    dst_base,
                    chunk * _dst_stride * _elem_bytes,
                )
                rocdl.raw_ptr_buffer_load_lds(
                    rsrc,
                    dest_lds_m0,
                    fx.Int32(16),
                    slice_chunk_src_offsets[half][chunk],
                    fx.Int32(0),
                    fx.Int32(0),
                    fx.Int32(0),
                )

        if const_expr(preshuffle_b):
            # Each wave copies a contiguous 16x64-byte block; two instructions
            # per quadrant retain the existing pipeline's vmcnt accounting.
            # [N//16, K//128, 4k2, 2k1, 16n0, 16k0] view as [N//16, K//128, 2k3, 2k2, 2k1, 16n0, 16k0]
            # [2k2, 2k1, 16n0, 16k0] is tile for one  DWORDx4 copy per wave.
            # Global offset(n,k) = (n//16)*16*K + (k//16)*256
            #                       + (n%16)*16 + k%16.
            src_voffset = (
                (wave_id // 2) * 16 * K + (wave_id % 2) * 1024 + (tid % 64) * 16
            )
            preshuffle_slice_chunk_src_offsets = [
                [
                    src_voffset + ((0 if SPLIT else quadrant * BLOCK_N) + chunk * 64) * K
                    for chunk in range_constexpr(2)
                ]
                for quadrant in range_constexpr(2)
            ]
            if const_expr(SPLIT):
                # Per-half descriptors: B_r's second chunk lies past its 64 rows and reads nothing, which
                # keeps the two-loads-per-half vmcnt accounting.
                b_src = [
                    (
                        fx.add_offset(
                            fx.recast_iter(element_type, fx.get_iter(argB)),
                            fx.Int64(bid_y) * (BLOCK_N * K),
                        ),
                        BLOCK_N * K,
                    ),
                    (
                        fx.add_offset(
                            fx.recast_iter(element_type, fx.get_iter(argB)),
                            fx.Int64(bid_y) * (BLOCK_N_R * K) + 2048 * K,
                        ),
                        BLOCK_N_R * K,
                    ),
                ]
            else:
                b_src = [(b_iter, b_num_bytes), (b_iter, b_num_bytes)]
            lds_wave_offset = rocdl.readfirstlane(T.i32, (wave_id * 1024).ir_value())

            def preshuffle_g2s(root_view, quadrant, ki):
                byte_offset = fx.Int32(ki) * BLOCK_K * 16
                rsrc = dma_resource(b_src[quadrant][0], b_src[quadrant][1], byte_offset)
                for chunk in range_constexpr(B_R_CHUNKS if quadrant == 1 else 2):
                    dest_lds_m0 = _lds_byte_ptr(
                        fx.get_iter(root_view), lds_wave_offset + chunk * 8192
                    )
                    rocdl.raw_ptr_buffer_load_lds(
                        rsrc,
                        dest_lds_m0,
                        fx.Int32(16),
                        preshuffle_slice_chunk_src_offsets[quadrant][chunk],
                        fx.Int32(0),
                        fx.Int32(0),
                        fx.Int32(0),
                    )

        def async_copy_At(lds_idx, ki):
            raw_g2s(a_iter, a_num_bytes, dma_aT_dst[lds_idx], 0, ki)

        def async_copy_Ab(lds_idx, ki):
            raw_g2s(
                a_iter,
                a_num_bytes,
                dma_aB_dst[lds_idx],
                1,
                ki,
            )

        def async_copy_Bl(lds_idx, ki):
            if const_expr(preshuffle_b):
                preshuffle_g2s(ldsB_l_rd[lds_idx], 0, ki)
            else:
                raw_g2s(b_iter, b_num_bytes, dma_bL_dst[lds_idx], 0, ki)

        def async_copy_Br(lds_idx, ki):
            if const_expr(preshuffle_b):
                preshuffle_g2s(ldsB_r_rd[lds_idx], 1, ki)
            else:
                raw_g2s(
                    b_iter,
                    b_num_bytes,
                    dma_bR_dst[lds_idx],
                    1,
                    ki,
                )

        rocdl.sched_barrier(0)
        async_copy_scale_a(lds_idx=0, ki=fx.Int32(0))
        rocdl.sched_barrier(0)
        async_copy_Bl(lds_idx=0, ki=0)
        rocdl.sched_barrier(0)
        async_copy_At(lds_idx=0, ki=0)
        rocdl.sched_barrier(0)
        async_copy_Br(lds_idx=0, ki=0)
        rocdl.sched_barrier(0)
        async_copy_Ab(lds_idx=0, ki=0)
        rocdl.sched_barrier(0)
        # Offset the two groups of four waves by one stage. The lower group
        # closes this unmatched barrier after the final FIFO drain.
        if wave_id >= 4:
            rocdl.s_barrier()
        frag_C_tl.fill(0)
        frag_C_tr.fill(0)
        frag_C_bl.fill(0)
        frag_C_br.fill(0)

        vm_load_cnt_a = BLOCK_M // 64
        vm_load_cnt_b = 2
        # B_r's 64 rows take one of the two preshuffle chunks.
        vm_load_cnt_br = B_R_CHUNKS
        vm_load_cnt_scale_a = 1

        # The merged schedule reads B_r(0) before the first loop barrier: the other group's B_r(0) must have
        # landed by the barrier that pairs with this one, so only A_b(0) stays in flight.
        vmcnt = vm_load_cnt_a + vm_load_cnt_br
        if const_expr(merge & 1):
            vmcnt = vm_load_cnt_a
        if const_expr(merge & 4):
            vmcnt = 0
        rocdl.s_waitcnt(vmcnt=vmcnt)
        rocdl.s_barrier()

        rocdl.sched_barrier(0)
        async_copy_scale_a(lds_idx=1, ki=fx.Int32(1))
        rocdl.sched_barrier(0)
        async_copy_At(lds_idx=1, ki=1)
        rocdl.sched_barrier(0)
        async_copy_Bl(lds_idx=1, ki=1)
        rocdl.sched_barrier(0)
        async_copy_Br(lds_idx=1, ki=1)
        rocdl.sched_barrier(0)

        vmcnt = vm_load_cnt_a + vm_load_cnt_b + vm_load_cnt_br + vm_load_cnt_scale_a
        rocdl.s_waitcnt(vmcnt=vmcnt)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        lds_rd_Bl(0)

        frag_P.fill(0)
        # Register fragments are promoted to loop-carried SSA automatically;
        # FP8 register storage uses the compiler's integer representation.
        # Initialize the pending P scales once, then let range carry updates.
        fifo_scale_a_1 = Vec.filled(PHASE_M_REP, 0.0, fx.Float32)
        fifo_scale_b_1 = fx.Float32(0)

        for kidx in range(0, num_tiles, 2):
            fifo_scale_a_0 = Vec.filled(PHASE_M_REP, 0.0, fx.Float32)
            fifo_scale_b_0 = fx.Float32(0)
            kiter = fx.Int32(kidx)

            # one K128 tile k (repeat for both unroll_idx values).
            # Ahs = A[half h, M-slice s]; B0/B1 = left/right; SA = ScaleA.
            # t = tick (k%2), u = tock; operands use tile k unless noted.
            # Each DOT phase: 4 MFMA + 16 FMA retiring the previous frag_P.
            # LDS reads / AC below precede that phase's begin barrier.
            # | MFMA Phase | MFMA/DOT | DQ phase(VALU)   | LDS read (slot) | AC (slot,tile) / wait |
            # |-------|----------|-------------|-----------------|----------------------|
            # | TL s0 | A00*B0   | BR s1 (k-1) | A00, SA00 (t)   | A1 (u,k+1)           |
            # | TR s0 | A00*B1   | TL s0       | B1 (t)          | -                    |
            # | BL s0 | A10*B0   | TR s0       | A10, SA10 (t)   | B0 (t,k+2)           |
            # | BR s0 | A10*B1   | BL s0       | -               | B1 (t,k+2)           |
            # | TL s1 | A01*B0   | BR s0       | A01, SA01 (t)   | -                    |
            # | TR s1 | A01*B1   | TL s1       | -               | A0 (t,k+2)           |
            # | BL s1 | A11*B0   | TR s1       | A11, SA11 (t)   | vmcnt(6)             |
            # | BR s1 | A11*B1   | BL s1       | B0 (u,k+1)      | SA (t,k+2), before LR|
            # Every phase: LR/AC/wait -> lgkmcnt(0) -> s_barrier -> DOT -> s_barrier.
            # TL s0 also loads two ScaleB SGPRs (SMEM, not LDS/AC).
            # B0(k=0) is read in the prologue; the first DQ retires zero.
            # BR s1's pending partial is retired by the next TL s0, or the epilogue.

            if const_expr(merge & 4):
                for unroll_idx in range_constexpr(2):
                    tick = unroll_idx
                    tock = 1 - unroll_idx
                    ki = kiter + unroll_idx
                    for m_slice in range_constexpr(2):
                        # One interval per M slice: all four DOTs between one barrier pair.
                        lds_rd_At(tick, m_slice)
                        scale_top = lds_rd_scale_a(tick, 0, m_slice)
                        if const_expr(m_slice == 0):
                            mfma_scaleB = load_scale_b(ki=ki)
                            async_copy_Ab(lds_idx=tock, ki=ki + 1)
                            lds_rd_Br(tick)
                        lds_rd_Ab(lds_idx=tick, m_slice=m_slice)
                        scale_bot = lds_rd_scale_a(tick, 1, m_slice)
                        if const_expr(m_slice == 1):
                            # Only B_l/B_r(k+2) may stay in flight: A_b(k+1) and all of tile k+1 have landed
                            # before the other group passes this slice's begin barrier.
                            rocdl.s_waitcnt(vmcnt=vm_load_cnt_b + vm_load_cnt_br)
                        rocdl.sched_barrier(0)

                        begin_compute_phase()
                        fifo_scale_a_0, fifo_scale_b_0 = scale_top, mfma_scaleB[0]
                        do_gemm(frag_C_br, frag_B_l, frag_A_t, fifo_scale_a_1, fifo_scale_b_1, 1 - m_slice, NR, NL)
                        fifo_scale_a_1, fifo_scale_b_1 = scale_top, mfma_scaleB[1]
                        do_gemm(frag_C_tl, frag_B_r, frag_A_t, fifo_scale_a_0, fifo_scale_b_0, m_slice, NL, NR)
                        fifo_scale_a_0, fifo_scale_b_0 = scale_bot, mfma_scaleB[0]
                        do_gemm(frag_C_tr, frag_B_l, frag_A_b, fifo_scale_a_1, fifo_scale_b_1, m_slice, NR, NL)
                        fifo_scale_a_1, fifo_scale_b_1 = scale_bot, mfma_scaleB[1]
                        do_gemm(frag_C_bl, frag_B_r, frag_A_b, fifo_scale_a_0, fifo_scale_b_0, m_slice, NL, NR)
                        end_compute_phase()

                        if const_expr(m_slice == 0):
                            async_copy_Bl(lds_idx=tick, ki=ki + 2)
                            async_copy_Br(lds_idx=tick, ki=ki + 2)
                        else:
                            async_copy_At(lds_idx=tick, ki=ki + 2)
                            async_copy_scale_a(lds_idx=tick, ki=ki + 2)
                            lds_rd_Bl(lds_idx=tock)
            else:
                for unroll_idx in range_constexpr(2):
                    tick = unroll_idx
                    tock = 1 - unroll_idx
                    ki = kiter + unroll_idx
                    for m_slice in range_constexpr(2):
                        mab = merge & 1
                        lds_rd_At(tick, m_slice)
                        mfma_scaleA = lds_rd_scale_a(tick, 0, m_slice)
                        if const_expr(m_slice == 0):
                            mfma_scaleB = load_scale_b(ki=ki)
                            async_copy_Ab(lds_idx=tock, ki=ki + 1)
                            if const_expr(mab):
                                lds_rd_Br(tick)
                        rocdl.sched_barrier(0)

                        begin_compute_phase()
                        fifo_scale_a_0, fifo_scale_b_0 = mfma_scaleA, mfma_scaleB[0]
                        do_gemm(
                            frag_C_br,
                            frag_B_l,
                            frag_A_t,
                            fifo_scale_a_1,
                            fifo_scale_b_1,
                            1 - m_slice,
                            NR,
                            NL,
                        )
                        if const_expr(not mab):
                            end_compute_phase()
                            if const_expr(m_slice == 0):
                                lds_rd_Br(tick)
                            else:
                                async_copy_At(lds_idx=tick, ki=ki + 2)

                        fifo_scale_a_1, fifo_scale_b_1 = mfma_scaleA, mfma_scaleB[1]
                        if const_expr(not mab):
                            begin_compute_phase()
                        do_gemm(
                            frag_C_tl,
                            frag_B_r,
                            frag_A_t,
                            fifo_scale_a_0,
                            fifo_scale_b_0,
                            m_slice,
                            NL,
                            NR,
                        )
                        end_compute_phase()

                        if const_expr(mab and m_slice == 1):
                            async_copy_At(lds_idx=tick, ki=ki + 2)
                        lds_rd_Ab(lds_idx=tick, m_slice=m_slice)
                        mfma_scaleA = lds_rd_scale_a(tick, 1, m_slice)
                        if const_expr(m_slice == 0):
                            # B survives in registers through slice1; its LDS
                            # slot is already free after slice0's reads.
                            async_copy_Bl(lds_idx=tick, ki=ki + 2)
                        else:
                            # Six k+2 A/B loads follow all k+1 loads; ScaleA(k+2)
                            # has not issued yet. W6 before BL[s1].begin lets
                            # L.BL[s1].end confirm every producer's completion.
                            rocdl.s_waitcnt(vmcnt=vm_load_cnt_a + vm_load_cnt_b + vm_load_cnt_br)

                        fifo_scale_a_0, fifo_scale_b_0 = mfma_scaleA, mfma_scaleB[0]
                        begin_compute_phase()
                        do_gemm(
                            frag_C_tr,
                            frag_B_l,
                            frag_A_t,
                            fifo_scale_a_1,
                            fifo_scale_b_1,
                            m_slice,
                            NR,
                            NL,
                        )
                        if const_expr(not (merge & 2)):
                            end_compute_phase()
                            if const_expr(m_slice == 0):
                                async_copy_Br(lds_idx=tick, ki=ki + 2)
                            else:
                                async_copy_scale_a(lds_idx=tick, ki=ki + 2)
                                lds_rd_Bl(lds_idx=tock)

                        fifo_scale_a_1, fifo_scale_b_1 = mfma_scaleA, mfma_scaleB[1]
                        if const_expr(not (merge & 2)):
                            begin_compute_phase()
                        do_gemm(
                            frag_C_bl,
                            frag_B_r,
                            frag_A_t,
                            fifo_scale_a_0,
                            fifo_scale_b_0,
                            m_slice,
                            NL,
                            NR,
                        )
                        end_compute_phase()
                        if const_expr(merge & 2):
                            # Same DMA issue order as the unmerged schedule, so the vmcnt constants hold.
                            if const_expr(m_slice == 0):
                                async_copy_Br(lds_idx=tick, ki=ki + 2)
                            else:
                                async_copy_scale_a(lds_idx=tick, ki=ki + 2)
                                lds_rd_Bl(lds_idx=tock)

        if const_expr(SPLIT):
            # Row-based C descriptor; the permuted column bases are added per store.
            c_store_rsrc = _rsrc(
                fx.recast_iter(fx.Uint8, fx.add_offset(fx.get_iter(argC), fx.Int64(bid_x) * TILE_M * N)),
                a_rows * (N * 2),
            )
        else:
            c_store_rsrc = rocdl.get_buffer_rsrc(fx.get_iter(C))
        bC_tr = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, 0, 1]
        bC_bl = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, 1, 0]
        bC_br = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, 1, 1]
        transposed_c_layout = fx.make_ordered_layout((BLOCK_N, BLOCK_M), (1, 0))
        bC_tr = fx.composition(bC_tr, transposed_c_layout)
        bC_bl = fx.composition(bC_bl, transposed_c_layout)
        bC_br = fx.composition(bC_br, transposed_c_layout)

        # Drain the final BR[s1] partial using the state retained by the loop.
        for m0 in range_constexpr(PHASE_M_REP):
            for n0 in range_constexpr(NR):
                cs = frag_C_br[None, n0, (M_SLICES - 1) * PHASE_M_REP + m0]
                scale = Vec(fifo_scale_a_1)[m0] * fifo_scale_b_1
                scale_vec = Vec.filled(4, scale, fx.Float32)
                cs.store(fx.fma(frag_P[None, n0, m0].load(), scale_vec, cs.load()))
        if wave_id < 4:
            rocdl.s_barrier()

        # ---- epilogue store ----
        out_dtype = argC.dtype
        assert out_dtype in (fx.BFloat16, fx.Float16)
        N_tail = N % TILE_N != 0
        if const_expr((permlane_epilogue or N_tail) and (TILE_N % 256 == 0 or SPLIT)):
            # In physical C, lane_id % 16 selects a row within the MFMA tile;
            # lane_group selects four consecutive columns in that row.
            pair_type = ir.Type.parse("!llvm.struct<(i32, i32)>")
            lane_id = tid % 64
            wave_m = wave_id // 4
            wave_n = wave_id % 4
            lane_group = lane_id // 16
            fragment_mode_0_repeat = 2 if SPLIT else TILE_N // 128
            fragment_mode_1_repeat = TILE_M // 64

            def store_c_half64(c_frag, quadrant_m, col_base):
                # One 16-column MFMA tile per wave: four bf16 per lane, one dwordx2 store.
                for row_repeat in range_constexpr(fragment_mode_1_repeat):
                    acc = Vec(c_frag[None, 0, row_repeat].load())
                    if const_expr(out_dtype == fx.BFloat16):
                        d0 = rocdl.cvt_pk_bf16_f32(acc[0], acc[1])
                        d1 = rocdl.cvt_pk_bf16_f32(acc[2], acc[3])
                    else:
                        packed = acc.to(fx.Float16).bitcast(fx.Int32)
                        d0, d1 = packed[0].ir_value(), packed[1].ir_value()
                    packed2 = Vec.from_elements([fx.Int32(d0), fx.Int32(d1)], fx.Int32)
                    row = quadrant_m * (TILE_M // 2) + row_repeat * 32 + wave_m * 16 + lane_id % 16
                    col = col_base + wave_n * 16 + lane_group * 4
                    rocdl.raw_ptr_buffer_store(
                        packed2.ir_value(),
                        c_store_rsrc,
                        ((row * N + col) * 2).ir_value(),
                        fx.Int32(0).ir_value(),
                        aux=ir.IntegerAttr.get(T.i32, 0),
                    )

            def store_c_quadrant(c_frag, quadrant_m, quadrant_n):
                for row_repeat in range_constexpr(fragment_mode_1_repeat):
                    for col_repeat in range_constexpr(0, fragment_mode_0_repeat, 2):
                        acc_a = Vec(c_frag[None, col_repeat, row_repeat].load())
                        acc_b = Vec(c_frag[None, col_repeat + 1, row_repeat].load())
                        # These 4-column slices share a row but are 64 columns apart.
                        # Round to the output dtype, then pack low/high 16-bit pairs.
                        if const_expr(out_dtype == fx.BFloat16):
                            d0_a = rocdl.cvt_pk_bf16_f32(acc_a[0], acc_a[1])
                            d1_a = rocdl.cvt_pk_bf16_f32(acc_a[2], acc_a[3])
                            d0_b = rocdl.cvt_pk_bf16_f32(acc_b[0], acc_b[1])
                            d1_b = rocdl.cvt_pk_bf16_f32(acc_b[2], acc_b[3])
                        else:
                            packed_a = acc_a.to(fx.Float16).bitcast(fx.Int32)
                            packed_b = acc_b.to(fx.Float16).bitcast(fx.Int32)
                            d0_a, d1_a = packed_a[0].ir_value(), packed_a[1].ir_value()
                            d0_b, d1_b = packed_b[0].ir_value(), packed_b[1].ir_value()

                        # | lane | d0_a      | d1_a      | d0_b      | d1_b      |
                        # |------|-----------|-----------|-----------|-----------|
                        # |    0 | [b0,b1]   | [b2,b3]   | [b64,b65] | [b66,b67] |
                        # |   16 | [b4,b5]   | [b6,b7]   | [b68,b69] | [b70,b71] |
                        # |   32 | [b8,b9]   | [b10,b11] | [b72,b73] | [b74,b75] |
                        # |   48 | [b12,b13] | [b14,b15] | [b76,b77] | [b78,b79] |
                        # Swap a's odd 16-lane groups with b's even groups
                        # (partner lane = lane_id ^ 16); keep the other values.

                        swap0 = rocdl.permlane16_swap(
                            pair_type,
                            d0_a,
                            d0_b,
                            False,
                            False,
                        )
                        # | lane | swap0[0]  | d1_a      | swap0[1]  | d1_b      |
                        # |------|-----------|-----------|-----------|-----------|
                        # |    0 | [b0,b1]   | [b2,b3]   | [b4,b5]   | [b66,b67] |
                        # |   16 | [b64,b65] | [b6,b7]   | [b68,b69] | [b70,b71] |
                        # |   32 | [b8,b9]   | [b10,b11] | [b12,b13] | [b74,b75] |
                        # |   48 | [b72,b73] | [b14,b15] | [b76,b77] | [b78,b79] |
                        swap1 = rocdl.permlane16_swap(
                            pair_type,
                            d1_a,
                            d1_b,
                            False,
                            False,
                        )
                        # | lane | swap0[0]  | swap1[0]  | swap0[1]  | swap1[1]  | columns |
                        # |------|-----------|-----------|-----------|-----------|---------|
                        # |    0 | [b0,b1]   | [b2,b3]   | [b4,b5]   | [b6,b7]   | N0-N7   |
                        # |   16 | [b64,b65] | [b66,b67] | [b68,b69] | [b70,b71] | N64-N71 |
                        # |   32 | [b8,b9]   | [b10,b11] | [b12,b13] | [b14,b15] | N8-N15  |
                        # |   48 | [b72,b73] | [b74,b75] | [b76,b77] | [b78,b79] | N72-N79 |
                        # repack swap0[0] , swap1[0] , swap0[1]  | swap1[1]
                        packed = Vec.from_elements(
                            [
                                fx.Int32(_llvm.extractvalue(T.i32, swap0, [0])),
                                fx.Int32(_llvm.extractvalue(T.i32, swap1, [0])),
                                fx.Int32(_llvm.extractvalue(T.i32, swap0, [1])),
                                fx.Int32(_llvm.extractvalue(T.i32, swap1, [1])),
                            ],
                            fx.Int32,
                        )
                        row = (
                            quadrant_m * (TILE_M // 2)
                            + row_repeat * 32
                            + wave_m * 16
                            + lane_id % 16
                        )
                        # Groups 0/1/2/3 now start at columns 0/64/8/72,
                        # relative to the quadrant/repeat/wave N base.
                        col = (
                            (bid_y * BLOCK_N if const_expr(SPLIT) else quadrant_n * (TILE_N // 2))
                            + col_repeat * 64
                            + lane_group % 2 * 64
                            + wave_n * 16
                            + lane_group // 2 * 8
                        )
                        byte_offset = (row * N + col) * 2
                        if const_expr(N_tail):
                            # N % 8 == 0: each eight-element store is fully in or out.
                            byte_offset = (col < b_rows_left).select(
                                byte_offset, fx.Int32(0x7FFFFFFF)
                            )
                        # vector<4xi32> -> buffer_store_dwordx4:
                        # one 16-byte store per lane to C[row, col:col+8].
                        rocdl.raw_ptr_buffer_store(
                            packed.ir_value(),
                            c_store_rsrc,
                            byte_offset.ir_value(),
                            fx.Int32(0).ir_value(),
                            aux=ir.IntegerAttr.get(T.i32, 0),
                        )

            if const_expr(SPLIT):
                store_c_quadrant(frag_C_tl, 0, 0)
                store_c_half64(frag_C_tr, 0, 2048 + bid_y * BLOCK_N_R)
                store_c_quadrant(frag_C_bl, 1, 0)
                store_c_half64(frag_C_br, 1, 2048 + bid_y * BLOCK_N_R)
            else:
                store_c_quadrant(frag_C_tl, 0, 0)
                store_c_quadrant(frag_C_tr, 0, 1)
                store_c_quadrant(frag_C_bl, 1, 0)
                store_c_quadrant(frag_C_br, 1, 1)
        else:
            assert (
                N % TILE_N == 0
            ), "N must be a multiple of TILE_N for permlane_epilogue=False, not supported for now"
            c_frag_out = fx.make_fragment_like(frag_C_tl, dtype=out_dtype)
            store_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), out_dtype)
            store_thr = fx.make_tiled_copy_C(store_atom, tiled_mma).get_slice(tid)

            def store_c_quadrant(c_frag, bC):
                c_frag_out.store(c_frag.load().to(out_dtype))
                fx.copy(
                    store_atom, store_thr.retile(c_frag_out), store_thr.partition_D(bC)
                )

            store_c_quadrant(frag_C_tl, bC_tl)
            store_c_quadrant(frag_C_tr, bC_tr)
            store_c_quadrant(frag_C_bl, bC_bl)
            store_c_quadrant(frag_C_br, bC_br)

    @flyc.jit
    def launch_gemm(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        scaleA: fx.Tensor,
        scaleB: fx.Tensor,
        M: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        value_attrs = {"llvm.passthrough": [["target-features", "-packed-fp32-ops"]]}
        gemm_kernel(A, B, C, scaleA, scaleB, M, value_attrs=value_attrs).launch(
            grid=(ceildiv(M, TILE_M) * ceildiv(N, TILE_N), 1, 1),
            block=(512, 1, 1),
            stream=stream,
        )

    return launch_gemm


@functools.cache
def _compile_big(tile_m=256, merge=0, tile_n=256):
    launch = compile_gemm_fp8_8wave(
        tile_m, tile_n, 128, _N, _K, pid_swizzle=True, permlane_epilogue=True, preshuffle_b=True, merge=merge
    )
    launch.compile_hints["opt_level"] = 2
    return launch


# m upper bound -> skinny (MF, NF, KW, S, flags); larger m use the eight-wave kernel.
# sb_smem: b scales by scalar loads; sa_batch: one a-scale load per 4 K-blocks, spread by ds_bpermute;
# sb_pernj: one b-scale load per 16-column sub-tile where BN does not divide 128.
# xcd_remap: each XCD owns a contiguous run of N tiles; a_lds: full-line A through an LDS ring.
_SB = {"sb_smem": True}
_SBX = {"sb_smem": True, "xcd_remap": True}
_SBL = {"sb_smem": True, "a_lds": True}
_SBXL = {"sb_smem": True, "xcd_remap": True, "a_lds": True}
_SKINNY_TABLE = (
    (4, (1, 1, 4, 10), {"sb_smem": True, "sa_batch": True, "xcd_remap": True}),
    (8, (1, 1, 4, 10), _SBX),
    (16, (1, 1, 5, 8), _SBX),
    (32, (1, 2, 5, 8), _SBL),
    (64, (1, 3, 8, 2), _SBXL),
    (128, (2, 3, 8, 1), _SBXL),
    (256, (4, 3, 8, 1), _SBXL),
    (512, (4, 6, 4, 1), _SBL),
    (1024, (4, 6, 2, 1), _SBL),
)


@functools.cache
def _plan(m):
    for bound, cfg, flags in _SKINNY_TABLE:
        if m <= bound:
            return _compile_skinny(*cfg, **flags)
    # 128x256 tiles double the workgroup count where 256x256 would leave most CUs idle. The merged
    # schedules (see compile_gemm_fp8_8wave) were raced per tile: two DOTs per barrier interval at 128x256,
    # a whole M slice per interval at 256x256.
    # 256x192 (B halves of 128 and 64 columns) makes m=8192 two full rounds of 256 workgroups.
    if m <= 2048:
        return _compile_big(128, 3)
    if 4096 < m <= 8192:
        return _compile_big(256, 7, 192)
    return _compile_big(256, 7)


def run(*, a, b, a_scale, b_scale, scale_major_mode, trans_b, operand_format, bias, out_dtype, out):
    # The kernels read a_scale as [K/128][m] fp32: the bytes of a column-major (m, K/128) scale.
    if getattr(a_scale, "is_row_major", False):
        sa = a_scale.T.contiguous().view(-1)
    elif a_scale.is_contiguous():
        sa = a_scale.view(-1)
    else:
        sa = a_scale.mT.contiguous().view(-1)
    m = a.shape[0]
    launch = _plan(m)
    sb = b_scale.reshape(-1)
    launch(
        a.view(torch.int8),
        b.view(torch.int8),
        out,
        sa,
        sb,
        m,
        fx.Stream(torch.cuda.current_stream(a.device)),
    )
