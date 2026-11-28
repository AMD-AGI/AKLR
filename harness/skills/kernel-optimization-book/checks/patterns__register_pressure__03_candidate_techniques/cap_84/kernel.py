"""BF16 GEMM with FP32 accumulation for A[M, K] @ B[N, K].T.

M=1 and M=2 use packed BF16 dot products and wave reductions; M=2 reuses
each weight across two interleaved FP32 accumulators. Selected shapes use
MFMA with a cached weight-only relayout: B loads directly into registers while
A passes through wave-private LDS rings. Each wave owns a contiguous K slice;
FP32 partials are folded in a fixed order before the final BF16 conversion.
The remaining shapes retain the register or cooperative/private LDS MFMA
paths. Dispatch tables select tiles, staging and XCD-local workgroup ordering.

Padded rows are bounded by buffer descriptors. Every invocation reads current
activations; the weight relayout is invalidated by tensor identity or version.
"""

import functools

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, scf, vector
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

# (BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N[, SPLIT_K[, S_INTER]]) per M
# regime, measured on MI355X for N = 1024, K = 4096. Small M is
# parallelism-bound (the grid is (M/BM) x (N/BN), so narrow tiles keep every CU
# busy); large M is traffic-bound and wants the widest tile that still fills the
# machine. S_INTER > 1 additionally splits K across workgroups (last-arriver
# reduction, see _build_splitk_launcher). Kernel us, S_INTER=1 -> chosen:
# M=1 5.80 -> 4.83, M=8 7.14 -> 5.22, M=16 8.41 -> 5.52, M=32 8.46 -> 6.71;
# M=64 got slower with every split tried (8.54 -> 8.7..10.8), so it stays at 1.
_CONFIG_TABLE = (
    (16, (16, 16, 128, 1, 1, 4, 4)),
    (32, (16, 16, 128, 1, 1, 4, 2)),
    (64, (16, 16, 128, 1, 1, 4)),
    (128, (16, 32, 128, 1, 1, 4)),
    (256, (32, 32, 128, 1, 1, 4)),
    (512, (64, 64, 64, 2, 2)),
    (1024, (64, 64, 64, 2, 2)),
    (2048, (128, 64, 64, 2, 2)),
)
_CONFIG_LARGE = (128, 128, 64, 2, 2)


def _select_config(m):
    for bound, cfg in _CONFIG_TABLE:
        if m <= bound:
            return cfg
    return _CONFIG_LARGE


@functools.lru_cache(maxsize=None)
def _build_launcher(m, n, k, cfg):
    s_inter = cfg[6] if len(cfg) > 6 else 1
    if s_inter > 1:
        return _build_splitk_launcher(m, n, k, cfg)
    block_m, block_n, block_k, warps_m, warps_n = cfg[:5]
    split_k = cfg[5] if len(cfg) > 5 else 1
    # Small M: put the N-tile index on block_idx.x so the M-tiles sharing one
    # B tile are dispatched next to each other (same XCD / L2) instead of every
    # XCD streaming most of B.
    swap = m <= 256
    threads = 64 * warps_m * warps_n
    m_pad = ((m + block_m - 1) // block_m) * block_m
    num_k_tiles = k // block_k
    k_steps = block_k // 32
    a_bytes = m * k * 2
    b_bytes = n * k * 2
    c_bytes = m * n * 2
    if swap:
        grid = (n // block_n, m_pad // block_m, 1)
    else:
        grid = (m_pad // block_m, n // block_n, 1)
    # Intra-workgroup split-K: `split_k` waves each own the whole BM x BN tile
    # and a contiguous 1/split_k slice of K; partials are folded through LDS.
    if split_k > 1:
        assert warps_m == 1 and warps_n == 1
        threads = 64 * split_k
    kq = num_k_tiles // split_k
    assert kq % 2 == 0 and kq >= 2
    smem_bytes = (split_k - 1) * block_m * block_n * 4
    acc_values = (block_m // (16 * warps_m)) * (block_n // (16 * warps_n)) * 4

    @flyc.kernel
    def gemm_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        if fx.const_expr(split_k > 1):
            lane = tid % 64
            wave = tid // 64
            k0 = wave * kq
        else:
            lane = tid
            k0 = 0
        if fx.const_expr(swap):
            bid_n, bid_m, _ = fx.block_idx
        else:
            bid_m, bid_n, _ = fx.block_idx

        # Padded views + exact descriptor sizes give free M-edge masking.
        A = fx.rocdl.make_buffer_tensor(
            fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((m_pad, k), (k, 1)))),
            num_records_bytes=a_bytes,
        )
        B = fx.rocdl.make_buffer_tensor(
            fx.Tensor(fx.make_view(fx.get_iter(B), fx.make_layout((n, k), (k, 1)))),
            num_records_bytes=b_bytes,
        )
        C = fx.rocdl.make_buffer_tensor(
            fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((m_pad, n), (n, 1)))),
            num_records_bytes=c_bytes,
        )

        gA_k = fx.flat_divide(A, (block_m, block_k))[None, None, bid_m, None]
        gB_k = fx.flat_divide(B, (block_n, block_k))[None, None, bid_n, None]
        gC = fx.flat_divide(C, (block_m, block_n))[None, None, bid_m, bid_n]

        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))
        tiled_mma = fx.make_tiled_mma(
            mma_atom, fx.make_layout((warps_m, warps_n, 1), (1, warps_m, 0))
        )
        thr_mma = tiled_mma.thr_slice(lane)

        copy_128b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
        copy_16b = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        thr_cA = fx.make_tiled_copy_A(copy_128b, tiled_mma).get_slice(lane)
        thr_cB = fx.make_tiled_copy_B(copy_128b, tiled_mma).get_slice(lane)
        thr_cC = fx.make_tiled_copy_C(copy_16b, tiled_mma).get_slice(lane)

        thr_gA = thr_cA.partition_S(gA_k)
        thr_gB = thr_cB.partition_S(gB_k)
        thr_gC = thr_cC.partition_S(gC)

        frag_A = thr_mma.make_fragment_A(gA_k, stages=2)
        frag_B = thr_mma.make_fragment_B(gB_k, stages=2)
        frag_C = thr_mma.make_fragment_C(gC)
        copy_A = thr_cA.retile(frag_A)
        copy_B = thr_cB.retile(frag_B)

        a_k_stride = fx.get_scalar(gA_k.stride[2])
        b_k_stride = fx.get_scalar(gB_k.stride[2])

        def pipeline_stage(read_stage, next_k, read_next=True):
            write_stage = read_stage ^ 1
            if fx.const_expr(read_next):
                step = fx.Int32(next_k)
                fx.copy(
                    copy_128b,
                    thr_gA[None, None, None, k0],
                    copy_A[None, None, None, write_stage],
                    soffset=step * a_k_stride,
                )
                fx.copy(
                    copy_128b,
                    thr_gB[None, None, None, k0],
                    copy_B[None, None, None, write_stage],
                    soffset=step * b_k_stride,
                )
            for k_step in fx.range_constexpr(k_steps):
                fx.gemm(
                    tiled_mma,
                    frag_C,
                    frag_A[None, None, k_step, read_stage],
                    frag_B[None, None, k_step, read_stage],
                    frag_C,
                )

        def _epilogue():
            frag_out = fx.make_fragment_like(frag_C, fx.BFloat16.ir_type)
            copy_C = thr_cC.retile(frag_out)
            frag_out.store(
                fx.arith.trunc_f(fx.T.vec(acc_values, fx.T.bf16), frag_C.load())
            )
            fx.copy(copy_16b, copy_C, thr_gC)

        fx.copy(copy_128b, thr_gA[None, None, None, k0], copy_A[None, None, None, 0])
        fx.copy(copy_128b, thr_gB[None, None, None, k0], copy_B[None, None, None, 0])
        frag_C.fill(0)

        for k_iter in range(0, kq - 2, 2):
            pipeline_stage(0, k_iter + 1)
            pipeline_stage(1, k_iter + 2)
        pipeline_stage(0, kq - 1)
        pipeline_stage(1, None, read_next=False)

        if fx.const_expr(split_k > 1):
            # Column-major (M fastest) so each lane's 4 MFMA rows are adjacent.
            sP = fx.make_view(
                fx.get_dyn_shared(fx.Float32),
                fx.make_layout(
                    (block_m, block_n, split_k - 1),
                    (1, block_m, block_m * block_n),
                ),
            )
            copy_f32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
            thr_cS = fx.make_tiled_copy_C(copy_f32, tiled_mma).get_slice(lane)
            thr_sP_w = thr_cS.partition_D(sP)
            thr_sP_r = thr_cS.partition_S(sP)
            copy_P = thr_cS.retile(frag_C)
            if wave > 0:
                fx.copy(copy_f32, copy_P, thr_sP_w[None, None, None, wave - 1])
            fx.gpu.barrier()
            frag_T = fx.make_fragment_like(frag_C)
            copy_T = thr_cS.retile(frag_T)
            if wave == 0:
                for s in fx.range_constexpr(split_k - 1):
                    fx.copy(copy_f32, thr_sP_r[None, None, None, s], copy_T)
                    frag_C.store(frag_C.load() + frag_T.load())
                _epilogue()
        else:
            _epilogue()


    @flyc.jit
    def launch(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),
    ):
        gemm_kernel(A, B, C, value_attrs={"llvm.passthrough": [["amdgpu-num-vgpr", "84"]]}).launch(
            grid=grid,
            block=(threads, 1, 1),
            smem=smem_bytes,
            stream=stream,
        )

    return launch


def _gptr(addr_i64):
    return llvm.IntToPtrOp(llvm.PointerType.get(address_space=1), _ir(addr_i64)).result


@functools.lru_cache(maxsize=None)
def _build_splitk_launcher(m, n, k, cfg):
    """Register-path kernel with K additionally split across ``s_inter`` WGs.

    Every WG computes an fp32 partial of its (BM, BN) tile over 1/s_inter of K,
    writes it to a per-lane slot of a persistent workspace, then arrives on a
    per-tile counter with an agent-scope atomic. The last arriver sums the
    s_inter partials in fixed order (deterministic), writes C and resets the
    counter, so no memset or second kernel is needed.
    """
    block_m, block_n, block_k, warps_m, warps_n, split_k, s_inter = cfg
    assert warps_m == 1 and warps_n == 1
    threads = 64 * split_k
    m_pad = ((m + block_m - 1) // block_m) * block_m
    num_k_tiles = k // block_k
    k_steps = block_k // 32
    a_bytes = m * k * 2
    b_bytes = n * k * 2
    c_bytes = m * n * 2
    nt = n // block_n
    mt = m_pad // block_m
    tiles = nt * mt
    grid = (nt * s_inter, mt, 1)
    kq = num_k_tiles // (split_k * s_inter)
    assert kq % 2 == 0 and kq >= 2 and kq * split_k * s_inter == num_k_tiles
    smem_bytes = (split_k - 1) * block_m * block_n * 4
    acc_values = (block_m // 16) * (block_n // 16) * 4
    lane_bytes = acc_values * 4

    @flyc.kernel
    def gemm_splitk_kernel(
        A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, CNT: fx.Tensor
    ):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        bid_x, bid_m, _ = fx.block_idx
        bid_n = bid_x % nt
        kg = bid_x // nt
        k0 = (kg * split_k + wave) * kq
        tile_id = bid_m * nt + bid_n
        w_base = fx.Int64(fx.ptrtoint(fx.get_iter(W)))
        cnt_base = fx.Int64(fx.ptrtoint(fx.get_iter(CNT)))

        A = fx.rocdl.make_buffer_tensor(
            fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((m_pad, k), (k, 1)))),
            num_records_bytes=a_bytes,
        )
        B = fx.rocdl.make_buffer_tensor(
            fx.Tensor(fx.make_view(fx.get_iter(B), fx.make_layout((n, k), (k, 1)))),
            num_records_bytes=b_bytes,
        )
        C = fx.rocdl.make_buffer_tensor(
            fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((m_pad, n), (n, 1)))),
            num_records_bytes=c_bytes,
        )

        gA_k = fx.flat_divide(A, (block_m, block_k))[None, None, bid_m, None]
        gB_k = fx.flat_divide(B, (block_n, block_k))[None, None, bid_n, None]
        gC = fx.flat_divide(C, (block_m, block_n))[None, None, bid_m, bid_n]

        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
        thr_mma = tiled_mma.thr_slice(lane)

        copy_128b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
        copy_16b = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        thr_cA = fx.make_tiled_copy_A(copy_128b, tiled_mma).get_slice(lane)
        thr_cB = fx.make_tiled_copy_B(copy_128b, tiled_mma).get_slice(lane)
        thr_cC = fx.make_tiled_copy_C(copy_16b, tiled_mma).get_slice(lane)

        thr_gA = thr_cA.partition_S(gA_k)
        thr_gB = thr_cB.partition_S(gB_k)
        thr_gC = thr_cC.partition_S(gC)

        frag_A = thr_mma.make_fragment_A(gA_k, stages=2)
        frag_B = thr_mma.make_fragment_B(gB_k, stages=2)
        frag_C = thr_mma.make_fragment_C(gC)
        copy_A = thr_cA.retile(frag_A)
        copy_B = thr_cB.retile(frag_B)

        a_k_stride = fx.get_scalar(gA_k.stride[2])
        b_k_stride = fx.get_scalar(gB_k.stride[2])

        def pipeline_stage(read_stage, next_k, read_next=True):
            write_stage = read_stage ^ 1
            if fx.const_expr(read_next):
                step = fx.Int32(next_k)
                fx.copy(
                    copy_128b,
                    thr_gA[None, None, None, k0],
                    copy_A[None, None, None, write_stage],
                    soffset=step * a_k_stride,
                )
                fx.copy(
                    copy_128b,
                    thr_gB[None, None, None, k0],
                    copy_B[None, None, None, write_stage],
                    soffset=step * b_k_stride,
                )
            for k_step in fx.range_constexpr(k_steps):
                fx.gemm(
                    tiled_mma,
                    frag_C,
                    frag_A[None, None, k_step, read_stage],
                    frag_B[None, None, k_step, read_stage],
                    frag_C,
                )

        def _epilogue():
            frag_out = fx.make_fragment_like(frag_C, fx.BFloat16.ir_type)
            copy_C = thr_cC.retile(frag_out)
            frag_out.store(
                fx.arith.trunc_f(fx.T.vec(acc_values, fx.T.bf16), frag_C.load())
            )
            fx.copy(copy_16b, copy_C, thr_gC)

        n64 = acc_values // 2
        i64_ty = ir.IntegerType.get_signless(64)

        def _slot_q(s, q):
            off = (
                ((fx.Int64(tile_id) * s_inter + fx.Int64(s)) * 64 + fx.Int64(lane)) * lane_bytes
                + q * 8
            )
            return _gptr(w_base + off)

        def _tail():
            # Partials move with agent-scope *atomic* (monotonic) 8-byte stores
            # and loads, which the backend lowers to sc1 (device-coherent)
            # global accesses. An agent-scope fence would instead emit a whole-L2
            # writeback (buffer_wbl2) / invalidate (buffer_inv) per workgroup,
            # which costs microseconds. Ordering of the partial stores before
            # the counter atomic comes from an explicit vmcnt(0) drain.
            part = vector.bitcast(T.vec(n64, i64_ty), _ir(frag_C.load()))
            for q in range_constexpr(n64):
                llvm.StoreOp(
                    vector.extract(part, static_position=[q], dynamic_position=[]),
                    _slot_q(kg, q),
                    alignment=8,
                    ordering=llvm.AtomicOrdering.monotonic,
                    syncscope="agent",
                )
            llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "", has_side_effects=True)
            cnt_ptr = _gptr(cnt_base + fx.Int64(tile_id) * 4)
            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, fx.Index(lane), fx.Index(0))
            arrive = scf.IfOp(is_l0, [T.i32], has_else=True)
            with ir.InsertionPoint(arrive.then_block):
                old = llvm.AtomicRMWOp(
                    llvm.AtomicBinOp.add,
                    cnt_ptr,
                    _ir(arith.constant(1, type=T.i32)),
                    llvm.AtomicOrdering.monotonic,
                    syncscope="agent",
                    alignment=4,
                ).result
                scf.YieldOp([old])
            with ir.InsertionPoint(arrive.else_block):
                scf.YieldOp([_ir(arith.constant(0, type=T.i32))])
            old0 = rocdl.readfirstlane(T.i32, arrive.results[0])
            is_last = arith.cmpi(
                arith.CmpIPredicate.eq, _ir(old0), _ir(arith.constant(s_inter - 1, type=T.i32))
            )
            last = scf.IfOp(is_last, [], has_else=False)
            with ir.InsertionPoint(last.then_block):
                vec_ty = T.vec(acc_values, T.f32)
                parts = []
                for s in range_constexpr(s_inter):
                    qs = [
                        llvm.LoadOp(
                            i64_ty,
                            _slot_q(s, q),
                            alignment=8,
                            ordering=llvm.AtomicOrdering.monotonic,
                            syncscope="agent",
                        ).result
                        for q in range_constexpr(n64)
                    ]
                    v = vector.from_elements(T.vec(n64, i64_ty), qs)
                    parts.append(vector.bitcast(vec_ty, v))
                acc = parts[0]
                for s in range_constexpr(1, s_inter):
                    acc = arith.addf(_ir(acc), _ir(parts[s]))
                frag_C.store(acc)
                _epilogue()
                reset = scf.IfOp(is_l0, [], has_else=False)
                with ir.InsertionPoint(reset.then_block):
                    llvm.AtomicRMWOp(
                        llvm.AtomicBinOp.xchg,
                        cnt_ptr,
                        _ir(arith.constant(0, type=T.i32)),
                        llvm.AtomicOrdering.monotonic,
                        syncscope="agent",
                        alignment=4,
                    )
                    scf.YieldOp([])
                scf.YieldOp([])

        fx.copy(copy_128b, thr_gA[None, None, None, k0], copy_A[None, None, None, 0])
        fx.copy(copy_128b, thr_gB[None, None, None, k0], copy_B[None, None, None, 0])
        frag_C.fill(0)

        for k_iter in range(0, kq - 2, 2):
            pipeline_stage(0, k_iter + 1)
            pipeline_stage(1, k_iter + 2)
        pipeline_stage(0, kq - 1)
        pipeline_stage(1, None, read_next=False)

        if fx.const_expr(split_k > 1):
            sP = fx.make_view(
                fx.get_dyn_shared(fx.Float32),
                fx.make_layout(
                    (block_m, block_n, split_k - 1),
                    (1, block_m, block_m * block_n),
                ),
            )
            copy_f32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
            thr_cS = fx.make_tiled_copy_C(copy_f32, tiled_mma).get_slice(lane)
            thr_sP_w = thr_cS.partition_D(sP)
            thr_sP_r = thr_cS.partition_S(sP)
            copy_P = thr_cS.retile(frag_C)
            if wave > 0:
                fx.copy(copy_f32, copy_P, thr_sP_w[None, None, None, wave - 1])
            fx.gpu.barrier()
            frag_T = fx.make_fragment_like(frag_C)
            copy_T = thr_cS.retile(frag_T)
            if wave == 0:
                for s in fx.range_constexpr(split_k - 1):
                    fx.copy(copy_f32, thr_sP_r[None, None, None, s], copy_T)
                    frag_C.store(frag_C.load() + frag_T.load())
                _tail()
        else:
            _tail()

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        W: fx.Tensor,
        CNT: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),
    ):
        gemm_splitk_kernel(A, B, C, W, CNT).launch(
            grid=grid,
            block=(threads, 1, 1),
            smem=smem_bytes,
            stream=stream,
        )

    # Persistent workspace, allocated once when the shape is built (outside any
    # graph capture). The counters self-reset, so they are zeroed only here.
    dev = torch.device("cuda", torch.cuda.current_device())
    work = torch.empty(tiles * s_inter * 64 * acc_values, dtype=torch.float32, device=dev)
    cnt = torch.zeros(tiles, dtype=torch.int32, device=dev)

    def launch_sk(A, B, C, stream=None):
        launch(A, B, C, work, cnt, stream=stream)

    launch_sk.counters = cnt
    return launch_sk


# ---------------------------------------------------------------------------
# Large-M path: A and B tiles staged through LDS with direct-to-LDS buffer
# loads (buffer_load_dwordx4 ... lds), an XOR-swizzled K-major LDS layout, a
# STAGES-deep LDS ring and MFMA 16x16x32 bf16 fed by ds_read_b128. Each global
# byte is fetched once per workgroup instead of once per wave, which halves the
# L2->L1 request traffic of the register-direct kernel above.
#
# (BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N, STAGES, XCD_N[, PIPE[, N_PRE,
# PRIO, PIN]]), keyed by exact M; XCD_N = 0 keeps the natural row-major tile
# order. PIPE selects the K-loop schedule: 0 = loads, then per-k-step ds_read ->
# MFMA; 1 = all fragment reads up front with the next tile's LDS-DMA loads
# interleaved between MFMAs; 2 = as 1, plus the barrier moved mid-tile so the
# next tile's first k-step fragments are read while the remaining k-steps'
# MFMAs run; 3 = as 2, but the next tile's loads are spread evenly over the
# MFMA slots, N_PRE of them before the barrier and the rest after it (the
# barrier's vmcnt shrinks accordingly). PRIO = 1 wraps each MFMA cluster in
# s_setprio 1/0; PIN = 1 fences each cluster with sched_barrier, 2 also fences
# after each load group. Measured on MI355X (per call, CUDA graph): PIPE 3 with
# N_PRE 2 is ~5% faster than PIPE 2 at M=4096 and ~9% at M=2048; STAGES 5/6
# and BK 128 were slower. M=512: PIPE 3, N_PRE 4, PIN 1 10.1 vs 10.8 us
# (PIN 0 / PRIO 1 no gain); M=1024 gains nothing from any PIPE 3 variant.
# Inter-WG split-K (KS=2 last-arriver, fp32 partials) was measured and lost:
# 512 10.8 (64x64 tile) / 11.8 (own tile), 1024 15.5-16.7, 2048 23.6-27.3 us.
_LDS_CONFIG = {
    512: (32, 64, 128, 2, 2, 4, 4, 3, 4, 0, 1),
    1024: (64, 64, 64, 2, 2, 4, 4, 2),
    2048: (128, 64, 64, 4, 2, 4, 8, 3, 2, 1),
    4096: (128, 128, 64, 2, 4, 4, 8, 3, 2, 0, 1),
}


def _ir(v):
    if not isinstance(v, ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


@functools.lru_cache(maxsize=None)
def _build_lds_launcher(m, n, k, cfg):
    BM, BN, BK, WM, WN, STAGES, XCD_N = cfg[:7]
    PIPE = cfg[7] if len(cfg) > 7 else 0
    THREADS = 64 * WM * WN
    WARP_M = BM // WM
    WARP_N = BN // WN
    MS = WARP_M // 16
    NS = WARP_N // 16
    KSTEPS = BK // 32
    KB16 = BK * 2 // 16  # 16-byte chunks per LDS row
    A_LOADS = BM * BK // 8 // THREADS
    B_LOADS = BN * BK // 8 // THREADS
    C_STORES = BM * BN // 8 // THREADS
    WAIT_COUNT = A_LOADS + B_LOADS
    NUM_K = k // BK
    N_BLOCKS = n // BN
    GRID = (m // BM) * N_BLOCKS
    assert A_LOADS >= 1 and B_LOADS >= 1 and C_STORES >= 1
    assert BM * BK % (8 * THREADS) == 0 and BN * BK % (8 * THREADS) == 0
    assert NUM_K >= STAGES and m % BM == 0 and n % BN == 0
    N_PRE = cfg[8] if len(cfg) > 8 else WAIT_COUNT
    PRIO = cfg[9] if len(cfg) > 9 else 0
    PIN = cfg[10] if len(cfg) > 10 else 0
    if PIPE == 3:
        assert STAGES >= 3 and KSTEPS >= 2 and 0 <= N_PRE <= WAIT_COUNT
        assert (STAGES - 2) * WAIT_COUNT <= 63
    M_BLOCKS = m // BM
    if XCD_N:
        # Give each of the 8 XCDs one contiguous (XCD_M x XCD_N) block of output
        # tiles so its private L2 sees only that block's A rows and B rows.
        assert GRID % 8 == 0 and N_BLOCKS % XCD_N == 0
        XCD_M = GRID // 8 // XCD_N
        XCD_COLS = N_BLOCKS // XCD_N
        assert M_BLOCKS % XCD_M == 0 and (M_BLOCKS // XCD_M) * XCD_COLS == 8

    @fx.struct
    class PipeStorage:
        a_lds: fx.Array[fx.BFloat16, STAGES * BM * BK, 16]
        b_lds: fx.Array[fx.BFloat16, STAGES * BN * BK, 16]

    @fx.union
    class SharedStorage:
        pipeline: PipeStorage
        c_lds: fx.Array[fx.BFloat16, BM * BN, 16]

    lds_ptr_ty = "!llvm.ptr<3>"

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_lds_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        Ab = fx.rocdl.make_buffer_tensor(A)
        Bb = fx.rocdl.make_buffer_tensor(B)
        Cb = fx.rocdl.make_buffer_tensor(C)
        a_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Ab))
        b_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Bb))
        c_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))

        lds = fx.SharedAllocator().allocate(SharedStorage)
        a_lds_ptr = lds.pipeline.a_lds.peek().ptr
        b_lds_ptr = lds.pipeline.b_lds.peek().ptr
        c_lds_ptr = lds.c_lds.peek().ptr
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = fx.Int64(fx.ptrtoint(b_lds_ptr))

        tid = fx.thread_idx.x
        wid = tid // 64
        lane = tid % 64
        pid = fx.block_idx.x
        if const_expr(XCD_N):
            xcd = pid % 8
            local = pid // 8
            bm = xcd // XCD_COLS * XCD_M + local // XCD_N
            bn = xcd % XCD_COLS * XCD_N + local % XCD_N
        else:
            bm = pid // N_BLOCKS
            bn = pid % N_BLOCKS
        m_off = bm * BM
        n_off = bn * BN
        warp_m = wid // WN * WARP_M
        warp_n = wid % WN * WARP_N
        frag_row = lane % 16
        frag_chunk = lane // 16

        warp_lds_off = rocdl.readfirstlane(
            T.i64,
            arith.index_cast(T.i64, fx.Index(wid) * arith.constant(64 * 16, index=True)),
        )

        acc_init = arith.constant_vector(0.0, T.vec(4, T.f32))
        c_frags = [acc_init] * (MS * NS)

        def wait_barrier(vmcnt):
            llvm.InlineAsmOp(
                None, [], f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier", "", has_side_effects=True
            )

        def stage_tile(rsrc, lds_i64, row_base, rows, loads, k_off, stage):
            for i in range_constexpr(loads):
                gt = THREADS * i + tid
                r = gt // KB16
                c = gt % KB16
                c_sw = c ^ (r % KB16)
                g_elem = fx.Index(row_base + r) * k + fx.Index(c_sw * 8)
                g_off = arith.index_cast(T.i32, g_elem * 2) + k_off * 2
                lds_addr = (
                    lds_i64
                    + fx.Int64(arith.index_cast(T.i64, fx.Index(stage) * (rows * BK * 2)))
                    + fx.Int64(warp_lds_off)
                    + (i * THREADS * 16)
                )
                lds_p = llvm.IntToPtrOp(ir.Type.parse(lds_ptr_ty), _ir(lds_addr)).result
                # Inline asm rather than rocdl.raw_ptr_buffer_load_lds: the
                # intrinsic makes the backend insert vmcnt(0) before the next
                # ds_read, which serializes the prefetch with compute. The
                # explicit vmcnt in wait_barrier is the only wait we want.
                llvm.InlineAsmOp(
                    None,
                    [lds_p, _ir(g_off), _ir(rsrc)],
                    "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen lds",
                    "s,v,s",
                    has_side_effects=True,
                )

        def stage_ab(k_off, stage):
            stage_tile(b_rsrc, b_lds_i64, n_off, BN, B_LOADS, k_off, stage)
            stage_tile(a_rsrc, a_lds_i64, m_off, BM, A_LOADS, k_off, stage)

        def lds_frag(base_ptr, rows, stage, row, kk):
            chunk = (frag_chunk + kk * 4) ^ (row % KB16)
            elem = (
                fx.Int64(stage) * (rows * BK)
                + fx.Int64(row) * BK
                + fx.Int64(chunk * 8)
            )
            return fx.ptr_load(
                base_ptr + elem, result_type=fx.Vector.make_type(8, fx.BFloat16)
            )

        def compute(stage, frags):
            s = fx.Index(stage)
            out = [x for x in frags]
            for kk in range_constexpr(KSTEPS):
                b_fr = [
                    lds_frag(b_lds_ptr, BN, s, warp_n + j * 16 + frag_row, kk)
                    for j in range_constexpr(NS)
                ]
                a_fr = [
                    lds_frag(a_lds_ptr, BM, s, warp_m + i * 16 + frag_row, kk)
                    for i in range_constexpr(MS)
                ]
                rocdl.sched_barrier(0)
                for i in range_constexpr(MS):
                    for j in range_constexpr(NS):
                        out[i * NS + j] = rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [a_fr[i], b_fr[j], out[i * NS + j], 0, 0, 0]
                        )
            return out

        def hot_loop_scheduler():
            for _ in range_constexpr(WAIT_COUNT):
                rocdl.sched_vmem(1)
            for _ in range_constexpr(KSTEPS):
                for _ in range_constexpr(NS + MS):
                    rocdl.sched_dsrd(1)
                for _ in range_constexpr(MS):
                    rocdl.sched_mfma(NS)
            rocdl.sched_barrier(0)

        # ---- PIPE >= 1 helpers: loop-invariant per-lane global offsets, 32-bit
        # uniform LDS bases (m0), k offset carried in soffset.
        def _lds_base_i32(lds_i64):
            base = arith.TruncIOp(T.i32, _ir(lds_i64)).result
            return rocdl.readfirstlane(
                T.i32,
                _ir(fx.Int32(base) + fx.Int32(arith.index_cast(T.i32, fx.Index(wid) * (64 * 16)))),
            )

        def _voffs(row_base, loads):
            offs = []
            for i in range_constexpr(loads):
                gt = THREADS * i + tid
                r = gt // KB16
                c = gt % KB16
                c_sw = c ^ (r % KB16)
                g_elem = fx.Index(row_base + r) * k + fx.Index(c_sw * 8)
                offs.append(arith.index_cast(T.i32, g_elem * 2))
            return offs

        def _load_ops(rsrc, base_i32, voffs, rows, k_off, stage):
            ops = []
            stage_off = fx.Int32(arith.index_cast(T.i32, fx.Index(stage) * (rows * BK * 2)))
            soff = k_off * 2
            for i in range_constexpr(len(voffs)):

                def _op(i=i):
                    m0v = fx.Int32(base_i32) + stage_off + (i * THREADS * 16)
                    llvm.InlineAsmOp(
                        None,
                        [_ir(m0v), _ir(voffs[i]), _ir(rsrc), _ir(soff)],
                        "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen lds",
                        "s,v,s,s",
                        has_side_effects=True,
                    )

                ops.append(_op)
            return ops

        def compute_pipe(stage, frags, ops):
            s = fx.Index(stage)
            out = [x for x in frags]
            a_all = []
            b_all = []
            for kk in range_constexpr(KSTEPS):
                b_all.append(
                    [
                        lds_frag(b_lds_ptr, BN, s, warp_n + j * 16 + frag_row, kk)
                        for j in range_constexpr(NS)
                    ]
                )
                a_all.append(
                    [
                        lds_frag(a_lds_ptr, BM, s, warp_m + i * 16 + frag_row, kk)
                        for i in range_constexpr(MS)
                    ]
                )
            n_mma = MS * NS
            per = (len(ops) + n_mma - 1) // n_mma
            groups = [ops[g * per : (g + 1) * per] for g in range(n_mma)]
            rest = ops[n_mma * per :]
            for kk in range_constexpr(KSTEPS):
                for i in range_constexpr(MS):
                    for j in range_constexpr(NS):
                        out[i * NS + j] = rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32),
                            [a_all[kk][i], b_all[kk][j], out[i * NS + j], 0, 0, 0],
                        )
                        if const_expr(kk == 0):
                            grp = groups[i * NS + j]
                            for q in range_constexpr(len(grp)):
                                grp[q]()
            for q in range_constexpr(len(rest)):
                rest[q]()
            return out

        def wait_barrier_lgkm(vmcnt):
            # lgkmcnt(0): this wave's ds_reads of the tile being retired must
            # have landed before any wave may overwrite that stage.
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({vmcnt}) lgkmcnt(0)\n\ts_barrier",
                "",
                has_side_effects=True,
            )

        def read_kk(stage, kk):
            s = fx.Index(stage)
            a = [
                lds_frag(a_lds_ptr, BM, s, warp_m + i * 16 + frag_row, kk)
                for i in range_constexpr(MS)
            ]
            b = [
                lds_frag(b_lds_ptr, BN, s, warp_n + j * 16 + frag_row, kk)
                for j in range_constexpr(NS)
            ]
            return [_ir(x) for x in a + b]

        def mfma_kk(out, fr, ops):
            n_mma = MS * NS
            per = (len(ops) + n_mma - 1) // n_mma
            groups = [ops[g * per : (g + 1) * per] for g in range(n_mma)]
            rest = ops[n_mma * per :]
            for i in range_constexpr(MS):
                for j in range_constexpr(NS):
                    out[i * NS + j] = rocdl.mfma_f32_16x16x32_bf16(
                        T.vec(4, T.f32), [fr[i], fr[MS + j], out[i * NS + j], 0, 0, 0]
                    )
                    grp = groups[i * NS + j]
                    for q in range_constexpr(len(grp)):
                        grp[q]()
            for q in range_constexpr(len(rest)):
                rest[q]()
            return out

        def _setprio(p):
            llvm.InlineAsmOp(None, [], f"s_setprio {p}", "", has_side_effects=True)

        def mfma_kk3(out, fr, ops):
            # Loads spread evenly over the MFMA cluster instead of packed into
            # its first slots, so TA work overlaps MFMA work.
            n_mma = MS * NS
            slot = {}
            if const_expr(len(ops) > 0):
                if const_expr(len(ops) <= n_mma):
                    stride = n_mma // len(ops)
                    for g in range_constexpr(len(ops)):
                        slot.setdefault(g * stride, []).append(ops[g])
                else:
                    per = (len(ops) + n_mma - 1) // n_mma
                    for g in range_constexpr(len(ops)):
                        slot.setdefault(g // per, []).append(ops[g])
            if const_expr(PIN):
                rocdl.sched_barrier(0)
            if const_expr(PRIO):
                _setprio(1)
            for i in range_constexpr(MS):
                for j in range_constexpr(NS):
                    idx = i * NS + j
                    out[idx] = rocdl.mfma_f32_16x16x32_bf16(
                        T.vec(4, T.f32), [fr[i], fr[MS + j], out[idx], 0, 0, 0]
                    )
                    grp = slot.get(idx, [])
                    for q in range_constexpr(len(grp)):
                        grp[q]()
                    if const_expr(PIN == 2 and len(grp) > 0):
                        rocdl.sched_barrier(0)
            if const_expr(PRIO):
                _setprio(0)
            if const_expr(PIN):
                rocdl.sched_barrier(0)
            return out

        def body3(cur, f0, frags, ops_pre, ops_post, vm, last):
            rest = [read_kk(cur, kk) for kk in range(1, KSTEPS)]
            out = mfma_kk3([x for x in frags], f0, ops_pre)
            f0n = None
            nxt = None
            if const_expr(not last):
                wait_barrier_lgkm(vm)
                nxt = (cur + 1) % STAGES
                f0n = read_kk(nxt, 0)
            for kk in range_constexpr(KSTEPS - 1):
                out = mfma_kk3(out, rest[kk], ops_post if kk == 0 else [])
            return out, f0n, nxt

        def body2(cur, f0, frags, ops, vm, last):
            rest = [read_kk(cur, kk) for kk in range(1, KSTEPS)]
            out = mfma_kk([x for x in frags], f0, ops)
            f0n = None
            nxt = None
            if const_expr(not last):
                wait_barrier_lgkm(vm)
                nxt = (cur + 1) % STAGES
                f0n = read_kk(nxt, 0)
            for kk in range_constexpr(KSTEPS - 1):
                out = mfma_kk(out, rest[kk], [])
            return out, f0n, nxt

        k_begin = arith.constant(0, type=T.i32)
        if const_expr(PIPE == 0):
            for s in range_constexpr(STAGES - 1):
                stage_ab(k_begin + s * BK, s)
            rocdl.sched_barrier(0)

            init_state = [k_begin, arith.constant(0, index=True)] + c_frags
            for _, state in range(0, NUM_K - (STAGES - 1), 1, init=init_state):
                k_off = state[0]
                cur = fx.Index(state[1])
                frags = state[2:]
                next_stage = (cur + 1) % STAGES
                write_stage = (cur + STAGES - 1) % STAGES
                wait_barrier((STAGES - 2) * WAIT_COUNT)
                stage_ab(k_off + (STAGES - 1) * BK, write_stage)
                frags_new = compute(cur, frags)
                hot_loop_scheduler()
                results = yield [k_off + fx.Int32(BK), next_stage] + frags_new
            cur = fx.Index(results[1])
            frags = results[2:]
            for s in range_constexpr(STAGES - 1):
                wait_barrier((STAGES - 2 - s) * WAIT_COUNT)
                frags = compute(cur, frags)
                cur = (cur + 1) % STAGES
        elif const_expr(PIPE == 2):
            a_base32 = _lds_base_i32(a_lds_i64)
            b_base32 = _lds_base_i32(b_lds_i64)
            a_voffs = _voffs(m_off, A_LOADS)
            b_voffs = _voffs(n_off, B_LOADS)

            def tile_ops2(k_off, stage):
                return _load_ops(b_rsrc, b_base32, b_voffs, BN, k_off, stage) + _load_ops(
                    a_rsrc, a_base32, a_voffs, BM, k_off, stage
                )

            for s in range_constexpr(STAGES - 1):
                for op in tile_ops2(k_begin + s * BK, s):
                    op()
            wait_barrier((STAGES - 2) * WAIT_COUNT)
            f0_init = read_kk(arith.constant(0, index=True), 0)
            NF = MS + NS

            init_state = [k_begin, arith.constant(0, index=True)] + f0_init + c_frags
            for _, state in range(0, NUM_K - (STAGES - 1), 1, init=init_state):
                k_off = state[0]
                cur = fx.Index(state[1])
                f0 = state[2 : 2 + NF]
                frags = state[2 + NF :]
                write_stage = (cur + STAGES - 1) % STAGES
                out, f0n, nxt = body2(
                    cur,
                    f0,
                    frags,
                    tile_ops2(k_off + (STAGES - 1) * BK, write_stage),
                    (STAGES - 2) * WAIT_COUNT,
                    False,
                )
                results = yield [k_off + fx.Int32(BK), _ir(nxt)] + f0n + out
            cur = fx.Index(results[1])
            f0 = results[2 : 2 + NF]
            frags = results[2 + NF :]
            for d in range_constexpr(STAGES - 1):
                frags, f0, cur = body2(
                    cur, f0, frags, [], (STAGES - 3 - d) * WAIT_COUNT, d == STAGES - 2
                )
        elif const_expr(PIPE == 3):
            # As PIPE 2, but the next tile's N_PRE first loads are spread over
            # k-step 0's MFMAs (before the barrier) and the remaining ones over
            # k-step 1's MFMAs (after it). At iteration t's barrier the loads
            # still in flight behind tile t+1 are tiles t+2..t+STAGES-2 plus
            # the N_PRE pre-barrier loads of tile t+STAGES-1.
            a_base32 = _lds_base_i32(a_lds_i64)
            b_base32 = _lds_base_i32(b_lds_i64)
            a_voffs = _voffs(m_off, A_LOADS)
            b_voffs = _voffs(n_off, B_LOADS)

            def tile_ops3(k_off, stage):
                return _load_ops(b_rsrc, b_base32, b_voffs, BN, k_off, stage) + _load_ops(
                    a_rsrc, a_base32, a_voffs, BM, k_off, stage
                )

            for s in range_constexpr(STAGES - 1):
                for op in tile_ops3(k_begin + s * BK, s):
                    op()
            wait_barrier((STAGES - 2) * WAIT_COUNT)
            f0_init = read_kk(arith.constant(0, index=True), 0)
            NF = MS + NS
            VM3 = (STAGES - 3) * WAIT_COUNT + N_PRE

            init_state = [k_begin, arith.constant(0, index=True)] + f0_init + c_frags
            for _, state in range(0, NUM_K - (STAGES - 1), 1, init=init_state):
                k_off = state[0]
                cur = fx.Index(state[1])
                f0 = state[2 : 2 + NF]
                frags = state[2 + NF :]
                write_stage = (cur + STAGES - 1) % STAGES
                ops = tile_ops3(k_off + (STAGES - 1) * BK, write_stage)
                out, f0n, nxt = body3(
                    cur, f0, frags, ops[:N_PRE], ops[N_PRE:], VM3, False
                )
                results = yield [k_off + fx.Int32(BK), _ir(nxt)] + f0n + out
            cur = fx.Index(results[1])
            f0 = results[2 : 2 + NF]
            frags = results[2 + NF :]
            for d in range_constexpr(STAGES - 1):
                frags, f0, cur = body3(
                    cur, f0, frags, [], [], (STAGES - 3 - d) * WAIT_COUNT, d == STAGES - 2
                )
        else:
            a_base32 = _lds_base_i32(a_lds_i64)
            b_base32 = _lds_base_i32(b_lds_i64)
            a_voffs = _voffs(m_off, A_LOADS)
            b_voffs = _voffs(n_off, B_LOADS)

            def tile_ops(k_off, stage):
                return _load_ops(b_rsrc, b_base32, b_voffs, BN, k_off, stage) + _load_ops(
                    a_rsrc, a_base32, a_voffs, BM, k_off, stage
                )

            for s in range_constexpr(STAGES - 1):
                for op in tile_ops(k_begin + s * BK, s):
                    op()

            init_state = [k_begin, arith.constant(0, index=True)] + c_frags
            for _, state in range(0, NUM_K - (STAGES - 1), 1, init=init_state):
                k_off = state[0]
                cur = fx.Index(state[1])
                frags = state[2:]
                next_stage = (cur + 1) % STAGES
                write_stage = (cur + STAGES - 1) % STAGES
                wait_barrier((STAGES - 2) * WAIT_COUNT)
                frags_new = compute_pipe(
                    cur, frags, tile_ops(k_off + (STAGES - 1) * BK, write_stage)
                )
                results = yield [k_off + fx.Int32(BK), next_stage] + frags_new
            cur = fx.Index(results[1])
            frags = results[2:]
            for s in range_constexpr(STAGES - 1):
                wait_barrier((STAGES - 2 - s) * WAIT_COUNT)
                frags = compute_pipe(cur, frags, [])
                cur = (cur + 1) % STAGES

        # Epilogue: bf16 tile through LDS, then 16-byte coalesced stores.
        gpu.barrier()
        for i in range_constexpr(MS):
            for j in range_constexpr(NS):
                c_bf = arith.trunc_f(T.vec(4, T.bf16), frags[i * NS + j])
                for e in range_constexpr(4):
                    row = warp_m + i * 16 + frag_chunk * 4 + e
                    col = warp_n + j * 16 + frag_row
                    val = vector.extract(_ir(c_bf), static_position=[e], dynamic_position=[])
                    fx.ptr_store(val, c_lds_ptr + (fx.Int64(row) * BN + fx.Int64(col)))
        gpu.barrier()
        for i in range_constexpr(C_STORES):
            gt = THREADS * i + tid
            r = gt // (BN // 8)
            c8 = gt % (BN // 8) * 8
            v = fx.ptr_load(
                c_lds_ptr + (fx.Int64(r) * BN + fx.Int64(c8)),
                result_type=fx.Vector.make_type(8, fx.BFloat16),
            )
            v_i32 = vector.bitcast(T.vec(4, T.i32), _ir(v))
            off = arith.index_cast(T.i32, (fx.Index(m_off + r) * n + fx.Index(n_off + c8)) * 2)
            rocdl.raw_ptr_buffer_store(
                v_i32, _ir(c_rsrc), _ir(off), _ir(arith.constant(0, type=T.i32))
            )

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),
    ):
        gemm_lds_kernel(A, B, C, value_attrs={"llvm.passthrough": [["amdgpu-num-vgpr", "84"]]}).launch(
            grid=(GRID, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


def _lds_config(m, n):
    cfg = _LDS_CONFIG.get(m)
    if cfg is None or m % cfg[0] != 0 or n % cfg[1] != 0:
        return None
    return cfg


# ---------------------------------------------------------------------------
# Mid-M path: intra-workgroup split-K over LDS. Each of SPLIT_K waves owns the
# whole BM x BN tile and a contiguous 1/SPLIT_K slice of K, and stages its own
# A/B tiles through a wave-private LDS ring with direct-to-LDS 128 B-line DMA.
# Because no wave ever reads another wave's ring, the K loop needs only the
# wave's own vmcnt wait -- no s_barrier. fp32 partials are folded via LDS.
#
# (BLOCK_M, BLOCK_N, BLOCK_K, SPLIT_K, STAGES, XCD_N), keyed by exact M.
# Small M (1..64) uses BN=16 tiles with 4-8 K-split waves (graph-replay us,
# MI355X): M=1 4.82 -> 3.02, M=8 5.27 -> 3.16, M=16 5.59 -> 3.53,
# M=32 6.87 -> 3.62, M=64 8.72 -> 4.02. SPLIT_K=2 was ~0.6 us slower and
# 6-8 stage rings were slower than 4.
_LDS_SPLITK_CONFIG = {
    1: (16, 16, 128, 4, 4, 0),
    2: (16, 16, 128, 4, 4, 0),
    4: (16, 16, 128, 4, 4, 0),
    8: (16, 16, 64, 8, 4, 0),
    16: (16, 16, 64, 4, 4, 0),
    32: (16, 16, 64, 4, 4, 0),
    64: (16, 16, 64, 4, 4, 0),
    128: (16, 32, 64, 4, 4, 0),
    256: (32, 32, 64, 4, 4, 0),
}


@functools.lru_cache(maxsize=None)
def _build_lds_splitk_launcher(m, n, k, cfg):
    BM, BN, BK, SPLIT_K, STAGES, XCD_N = cfg
    THREADS = 64 * SPLIT_K
    MS = BM // 16
    NS = BN // 16
    KSTEPS = BK // 32
    KB16 = BK * 2 // 16
    A_LOADS = BM * BK // 8 // 64
    B_LOADS = BN * BK // 8 // 64
    # EDGE: M is not a multiple of BM (M < 16). A and C then get descriptors
    # sized to the real M, so A rows past M read as zero and C stores past M are
    # dropped; MFMA output row i depends only on A row i, so the padded rows
    # never reach a stored element. Gated so full-tile binaries are unchanged.
    EDGE = m % BM != 0
    if EDGE:
        # Each A load covers 64 // KB16 rows; skip loads that start past M.
        rows_per_load = 64 // (BK * 2 // 16)
        A_LOADS_EFF = min(A_LOADS, (m + rows_per_load - 1) // rows_per_load)
    else:
        A_LOADS_EFF = A_LOADS
    WAIT_COUNT = A_LOADS_EFF + B_LOADS
    K_W = k // SPLIT_K
    NUM_K_W = K_W // BK
    N_BLOCKS = n // BN
    M_BLOCKS = (m + BM - 1) // BM
    GRID = M_BLOCKS * N_BLOCKS
    # Fold width: each storer thread sums VEC contiguous outputs. When the tile
    # has fewer than 2 outputs per thread only the first STORERS threads store.
    VEC = max(2, BM * BN // THREADS)
    STORERS = BM * BN // VEC
    PARTIAL = STORERS < THREADS
    assert A_LOADS >= 1 and B_LOADS >= 1 and VEC in (2, 4, 8)
    assert k % (SPLIT_K * BK) == 0 and NUM_K_W >= STAGES
    assert (STAGES - 2) * WAIT_COUNT <= 63
    assert n % BN == 0 and BN % VEC == 0
    assert not EDGE or M_BLOCKS == 1
    assert SPLIT_K * STAGES * (BM + BN) * BK * 2 <= 160 * 1024
    if XCD_N:
        assert m % BM == 0
        assert GRID % 8 == 0 and N_BLOCKS % XCD_N == 0
        XCD_M = GRID // 8 // XCD_N
        XCD_COLS = N_BLOCKS // XCD_N
        assert M_BLOCKS % XCD_M == 0 and (M_BLOCKS // XCD_M) * XCD_COLS == 8

    @fx.struct
    class PipeStorage:
        a_lds: fx.Array[fx.BFloat16, SPLIT_K * STAGES * BM * BK, 16]
        b_lds: fx.Array[fx.BFloat16, SPLIT_K * STAGES * BN * BK, 16]

    @fx.union
    class SharedStorage:
        pipeline: PipeStorage
        p_lds: fx.Array[fx.Float32, SPLIT_K * BM * BN, 16]

    lds_ptr_ty = "!llvm.ptr<3>"

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_lds_splitk_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        if const_expr(EDGE):
            Ab = fx.rocdl.make_buffer_tensor(
                fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((m, k), (k, 1)))),
                num_records_bytes=m * k * 2,
            )
        else:
            Ab = fx.rocdl.make_buffer_tensor(A)
        if const_expr(EDGE or PARTIAL):
            Cb = fx.rocdl.make_buffer_tensor(
                fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((m, n), (n, 1)))),
                num_records_bytes=m * n * 2,
            )
        else:
            Cb = fx.rocdl.make_buffer_tensor(C)
        Bb = fx.rocdl.make_buffer_tensor(B)
        a_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Ab))
        b_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Bb))
        c_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))

        lds = fx.SharedAllocator().allocate(SharedStorage)
        a_lds_ptr = lds.pipeline.a_lds.peek().ptr
        b_lds_ptr = lds.pipeline.b_lds.peek().ptr
        p_lds_ptr = lds.p_lds.peek().ptr
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = fx.Int64(fx.ptrtoint(b_lds_ptr))

        tid = fx.thread_idx.x
        wave = tid // 64
        lane = tid % 64
        pid = fx.block_idx.x
        if const_expr(XCD_N):
            xcd = pid % 8
            local = pid // 8
            bm = xcd // XCD_COLS * XCD_M + local // XCD_N
            bn = xcd % XCD_COLS * XCD_N + local % XCD_N
        else:
            bm = pid // N_BLOCKS
            bn = pid % N_BLOCKS
        m_off = bm * BM
        n_off = bn * BN
        frag_row = lane % 16
        frag_chunk = lane // 16

        a_wave_off = rocdl.readfirstlane(
            T.i64,
            arith.index_cast(
                T.i64, fx.Index(wave) * arith.constant(STAGES * BM * BK * 2, index=True)
            ),
        )
        b_wave_off = rocdl.readfirstlane(
            T.i64,
            arith.index_cast(
                T.i64, fx.Index(wave) * arith.constant(STAGES * BN * BK * 2, index=True)
            ),
        )
        k_wave = arith.index_cast(T.i32, fx.Index(wave) * K_W)

        acc_init = arith.constant_vector(0.0, T.vec(4, T.f32))
        c_frags = [acc_init] * (MS * NS)

        def wait_vm(vmcnt):
            llvm.InlineAsmOp(
                None, [], f"s_waitcnt vmcnt({vmcnt})", "", has_side_effects=True
            )

        def stage_tile(rsrc, lds_i64, wave_off, row_base, rows, loads, k_off, stage):
            for i in range_constexpr(loads):
                gt = 64 * i + lane
                r = gt // KB16
                c = gt % KB16
                c_sw = c ^ (r % KB16)
                g_elem = fx.Index(row_base + r) * k + fx.Index(c_sw * 8)
                g_off = arith.index_cast(T.i32, g_elem * 2) + k_off * 2
                lds_addr = (
                    lds_i64
                    + fx.Int64(arith.index_cast(T.i64, fx.Index(stage) * (rows * BK * 2)))
                    + fx.Int64(wave_off)
                    + (i * 64 * 16)
                )
                lds_p = llvm.IntToPtrOp(ir.Type.parse(lds_ptr_ty), _ir(lds_addr)).result
                llvm.InlineAsmOp(
                    None,
                    [lds_p, _ir(g_off), _ir(rsrc)],
                    "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen lds",
                    "s,v,s",
                    has_side_effects=True,
                )

        def stage_ab(k_off, stage):
            stage_tile(b_rsrc, b_lds_i64, b_wave_off, n_off, BN, B_LOADS, k_off, stage)
            stage_tile(a_rsrc, a_lds_i64, a_wave_off, m_off, BM, A_LOADS_EFF, k_off, stage)

        def lds_frag(base_ptr, rows, stage, row, kk):
            chunk = (frag_chunk + kk * 4) ^ (row % KB16)
            elem = (
                (fx.Int64(wave) * STAGES + fx.Int64(stage)) * (rows * BK)
                + fx.Int64(row) * BK
                + fx.Int64(chunk * 8)
            )
            return fx.ptr_load(
                base_ptr + elem, result_type=fx.Vector.make_type(8, fx.BFloat16)
            )

        def compute(stage, frags):
            s = fx.Index(stage)
            out = [x for x in frags]
            for kk in range_constexpr(KSTEPS):
                b_fr = [
                    lds_frag(b_lds_ptr, BN, s, j * 16 + frag_row, kk)
                    for j in range_constexpr(NS)
                ]
                a_fr = [
                    lds_frag(a_lds_ptr, BM, s, i * 16 + frag_row, kk)
                    for i in range_constexpr(MS)
                ]
                rocdl.sched_barrier(0)
                for i in range_constexpr(MS):
                    for j in range_constexpr(NS):
                        out[i * NS + j] = rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [a_fr[i], b_fr[j], out[i * NS + j], 0, 0, 0]
                        )
            return out

        k_begin = k_wave
        for s in range_constexpr(STAGES - 1):
            stage_ab(k_begin + s * BK, s)
        rocdl.sched_barrier(0)

        init_state = [k_begin, arith.constant(0, index=True)] + c_frags
        for _, state in range(0, NUM_K_W - (STAGES - 1), 1, init=init_state):
            k_off = state[0]
            cur = fx.Index(state[1])
            frags = state[2:]
            next_stage = (cur + 1) % STAGES
            write_stage = (cur + STAGES - 1) % STAGES
            wait_vm((STAGES - 2) * WAIT_COUNT)
            stage_ab(k_off + (STAGES - 1) * BK, write_stage)
            frags_new = compute(cur, frags)
            rocdl.sched_barrier(0)
            results = yield [k_off + fx.Int32(BK), next_stage] + frags_new
        cur = fx.Index(results[1])
        frags = results[2:]
        for s in range_constexpr(STAGES - 1):
            wait_vm((STAGES - 2 - s) * WAIT_COUNT)
            frags = compute(cur, frags)
            cur = (cur + 1) % STAGES

        # Fold: every wave parks its fp32 partial tile in LDS (row-major), then
        # each thread sums VEC contiguous outputs over the waves in fixed order.
        gpu.barrier()
        p_wave = fx.Int64(wave) * (BM * BN)
        for i in range_constexpr(MS):
            for j in range_constexpr(NS):
                acc = frags[i * NS + j]
                for e in range_constexpr(4):
                    row = i * 16 + frag_chunk * 4 + e
                    col = j * 16 + frag_row
                    val = vector.extract(_ir(acc), static_position=[e], dynamic_position=[])
                    fx.ptr_store(
                        val, p_lds_ptr + (p_wave + fx.Int64(row) * BN + fx.Int64(col))
                    )
        gpu.barrier()
        if const_expr(PARTIAL):
            base = (tid % STORERS) * VEC
        else:
            base = tid * VEC
        r = base // BN
        c = base % BN
        tot = None
        for w in range_constexpr(SPLIT_K):
            v = fx.ptr_load(
                p_lds_ptr + (fx.Int64(base) + w * (BM * BN)),
                result_type=fx.Vector.make_type(VEC, fx.Float32),
            )
            tot = _ir(v) if tot is None else arith.addf(tot, _ir(v))
        c_bf = arith.trunc_f(T.vec(VEC, T.bf16), tot)
        if const_expr(VEC == 2):
            c_out = llvm.BitcastOp(T.i32, _ir(c_bf)).result
        else:
            c_out = vector.bitcast(T.vec(VEC // 2, T.i32), _ir(c_bf))
        off = arith.index_cast(T.i32, (fx.Index(m_off + r) * n + fx.Index(n_off + c)) * 2)
        if const_expr(EDGE or PARTIAL):
            # Rows past M / non-storer threads: push the offset outside the
            # descriptor so the store drops (no divergent branch).
            if const_expr(PARTIAL):
                # tid < STORERS and r < m  <=>  tid < min(STORERS, m*BN/VEC)
                key = fx.Index(tid)
                lim = min(STORERS, m * BN // VEC) if EDGE else STORERS
            else:
                key = fx.Index(r)
                lim = m
            keep = arith.cmpi(
                arith.CmpIPredicate.slt,
                _ir(arith.index_cast(T.i32, key)),
                _ir(arith.constant(lim, type=T.i32)),
            )
            off = arith.select(
                keep, _ir(off), _ir(arith.constant(0x7FFFFFF0, type=T.i32))
            )
        rocdl.raw_ptr_buffer_store(
            c_out, _ir(c_rsrc), _ir(off), _ir(arith.constant(0, type=T.i32))
        )

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),
    ):
        gemm_lds_splitk_kernel(A, B, C).launch(
            grid=(GRID, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


@functools.lru_cache(maxsize=None)
def _build_packed_splitk_launcher(m, n, k, cfg):
    """Stage A in wave-private LDS; load packed B directly into MFMA registers."""
    BM, BN, BK, SPLIT_K, STAGES, XCD_N = cfg
    THREADS = 64 * SPLIT_K
    MS = BM // 16
    NS = BN // 16
    KSTEPS = BK // 32
    KB16 = BK * 2 // 16
    A_LOADS = BM * BK // 8 // 64
    B_LOADS = BN * BK // 8 // 64
    # EDGE: M is not a multiple of BM (M < 16). A and C then get descriptors
    # sized to the real M, so A rows past M read as zero and C stores past M are
    # dropped; MFMA output row i depends only on A row i, so the padded rows
    # never reach a stored element. Gated so full-tile binaries are unchanged.
    EDGE = m % BM != 0
    if EDGE:
        # Each A load covers 64 // KB16 rows; skip loads that start past M.
        rows_per_load = 64 // (BK * 2 // 16)
        A_LOADS_EFF = min(A_LOADS, (m + rows_per_load - 1) // rows_per_load)
    else:
        A_LOADS_EFF = A_LOADS
    # Inline global loads share vmcnt: count both direct-to-LDS A loads
    # and register B loads before consuming each prefetched tile.
    WAIT_COUNT = A_LOADS_EFF + B_LOADS
    K_W = k // SPLIT_K
    NUM_K_W = K_W // BK
    N_BLOCKS = n // BN
    M_BLOCKS = (m + BM - 1) // BM
    GRID = M_BLOCKS * N_BLOCKS
    # Fold width: each storer thread sums VEC contiguous outputs. When the tile
    # has fewer than 2 outputs per thread only the first STORERS threads store.
    # Larger tiles use multiple passes, keeping each BF16 store at most 128 bits.
    VEC = min(8, max(2, BM * BN // THREADS))
    C_PASSES = max(1, BM * BN // (THREADS * VEC))
    STORERS = BM * BN // VEC
    PARTIAL = STORERS < THREADS
    assert A_LOADS >= 1 and B_LOADS >= 1 and VEC in (2, 4, 8)
    assert k % (SPLIT_K * BK) == 0 and NUM_K_W >= STAGES
    assert (STAGES - 2) * WAIT_COUNT <= 63
    assert n % BN == 0 and BN % VEC == 0
    assert not EDGE or M_BLOCKS == 1
    assert max(
        SPLIT_K * STAGES * BM * BK * 2, SPLIT_K * BM * BN * 4
    ) <= 160 * 1024
    if XCD_N:
        assert m % BM == 0
        assert GRID % 8 == 0 and N_BLOCKS % XCD_N == 0
        XCD_M = GRID // 8 // XCD_N
        XCD_COLS = N_BLOCKS // XCD_N
        assert M_BLOCKS % XCD_M == 0 and (M_BLOCKS // XCD_M) * XCD_COLS == 8

    @fx.struct
    class PipeStorage:
        a_lds: fx.Array[fx.BFloat16, SPLIT_K * STAGES * BM * BK, 16]

    @fx.union
    class SharedStorage:
        pipeline: PipeStorage
        p_lds: fx.Array[fx.Float32, SPLIT_K * BM * BN, 16]

    lds_ptr_ty = "!llvm.ptr<3>"

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_packed_splitk_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        if const_expr(EDGE):
            Ab = fx.rocdl.make_buffer_tensor(
                fx.Tensor(fx.make_view(fx.get_iter(A), fx.make_layout((m, k), (k, 1)))),
                num_records_bytes=m * k * 2,
            )
        else:
            Ab = fx.rocdl.make_buffer_tensor(A)
        if const_expr(EDGE or PARTIAL):
            Cb = fx.rocdl.make_buffer_tensor(
                fx.Tensor(fx.make_view(fx.get_iter(C), fx.make_layout((m, n), (n, 1)))),
                num_records_bytes=m * n * 2,
            )
        else:
            Cb = fx.rocdl.make_buffer_tensor(C)
        Bb = fx.rocdl.make_buffer_tensor(B)
        a_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Ab))
        b_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Bb))
        c_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))

        lds = fx.SharedAllocator().allocate(SharedStorage)
        a_lds_ptr = lds.pipeline.a_lds.peek().ptr
        p_lds_ptr = lds.p_lds.peek().ptr
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))

        tid = fx.thread_idx.x
        wave = tid // 64
        lane = tid % 64
        pid = fx.block_idx.x
        if const_expr(XCD_N):
            xcd = pid % 8
            local = pid // 8
            bm = xcd // XCD_COLS * XCD_M + local // XCD_N
            bn = xcd % XCD_COLS * XCD_N + local % XCD_N
        else:
            bm = pid // N_BLOCKS
            bn = pid % N_BLOCKS
        m_off = bm * BM
        n_off = bn * BN
        frag_row = lane % 16
        frag_chunk = lane // 16

        a_wave_off = rocdl.readfirstlane(
            T.i64,
            arith.index_cast(
                T.i64, fx.Index(wave) * arith.constant(STAGES * BM * BK * 2, index=True)
            ),
        )
        k_wave = arith.index_cast(T.i32, fx.Index(wave) * K_W)

        acc_init = arith.constant_vector(0.0, T.vec(4, T.f32))
        c_frags = [acc_init] * (MS * NS)

        def wait_vm(vmcnt):
            llvm.InlineAsmOp(
                None, [], f"s_waitcnt vmcnt({vmcnt})", "", has_side_effects=True
            )

        def stage_tile(rsrc, lds_i64, wave_off, row_base, rows, loads, k_off, stage):
            for i in range_constexpr(loads):
                gt = 64 * i + lane
                r = gt // KB16
                c = gt % KB16
                c_sw = c ^ (r % KB16)
                g_elem = fx.Index(row_base + r) * k + fx.Index(c_sw * 8)
                g_off = arith.index_cast(T.i32, g_elem * 2) + k_off * 2
                lds_addr = (
                    lds_i64
                    + fx.Int64(arith.index_cast(T.i64, fx.Index(stage) * (rows * BK * 2)))
                    + fx.Int64(wave_off)
                    + (i * 64 * 16)
                )
                lds_p = llvm.IntToPtrOp(ir.Type.parse(lds_ptr_ty), _ir(lds_addr)).result
                llvm.InlineAsmOp(
                    None,
                    [lds_p, _ir(g_off), _ir(rsrc)],
                    "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen lds",
                    "s,v,s",
                    has_side_effects=True,
                )

        def stage_a(k_off, stage):
            stage_tile(a_rsrc, a_lds_i64, a_wave_off, m_off, BM, A_LOADS_EFF, k_off, stage)

        def load_b(k_off):
            out = []
            soff = rocdl.readfirstlane(T.i32, _ir(fx.Int32(k_off * 32)))
            for kk in range_constexpr(KSTEPS):
                for j in range_constexpr(NS):
                    off = fx.Int32(
                        (((n_off // 16 + j) * (k // 32) + kk) * 512 + lane * 8) * 2
                    )
                    val = llvm.InlineAsmOp(T.vec(4, T.i32), [_ir(off), _ir(b_rsrc), _ir(soff)], "buffer_load_dwordx4 $0, $1, $2, $3 offen", "=v,v,s,s", has_side_effects=True).result
                    out.append(vector.bitcast(T.vec(8, T.bf16), val))
            return out

        def lds_frag(base_ptr, rows, stage, row, kk):
            chunk = (frag_chunk + kk * 4) ^ (row % KB16)
            elem = (
                (fx.Int64(wave) * STAGES + fx.Int64(stage)) * (rows * BK)
                + fx.Int64(row) * BK
                + fx.Int64(chunk * 8)
            )
            return fx.ptr_load(
                base_ptr + elem, result_type=fx.Vector.make_type(8, fx.BFloat16)
            )

        def compute(stage, frags, b_values):
            s = fx.Index(stage)
            out = [x for x in frags]
            for kk in range_constexpr(KSTEPS):
                b_fr = [
                    b_values[kk * NS + j]
                    for j in range_constexpr(NS)
                ]
                a_fr = [
                    lds_frag(a_lds_ptr, BM, s, i * 16 + frag_row, kk)
                    for i in range_constexpr(MS)
                ]
                rocdl.sched_barrier(0)
                for i in range_constexpr(MS):
                    for j in range_constexpr(NS):
                        out[i * NS + j] = rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [a_fr[i], b_fr[j], out[i * NS + j], 0, 0, 0]
                        )
            return out

        PREF = STAGES - 1
        b_ring = []
        for s in range_constexpr(PREF):
            stage_a(k_wave + s * BK, s)
            b_ring.append(load_b(k_wave + s * BK))
        rocdl.sched_barrier(0)
        frags = c_frags
        for it in range_constexpr(NUM_K_W):
            wait_vm((min(PREF, NUM_K_W - it) - 1) * WAIT_COUNT)
            current_b = b_ring[it % PREF]
            if const_expr(it + PREF < NUM_K_W):
                stage_a(k_wave + (it + PREF) * BK, (it + PREF) % STAGES)
                b_ring[it % PREF] = load_b(k_wave + (it + PREF) * BK)
            frags = compute(it % STAGES, frags, current_b)
            rocdl.sched_barrier(0)

        # Fold: every wave parks its fp32 partial tile in LDS (row-major), then
        # each thread sums VEC contiguous outputs over the waves in fixed order.
        gpu.barrier()
        p_wave = fx.Int64(wave) * (BM * BN)
        for i in range_constexpr(MS):
            for j in range_constexpr(NS):
                acc = frags[i * NS + j]
                for e in range_constexpr(4):
                    row = i * 16 + frag_chunk * 4 + e
                    col = j * 16 + frag_row
                    val = vector.extract(_ir(acc), static_position=[e], dynamic_position=[])
                    fx.ptr_store(
                        val, p_lds_ptr + (p_wave + fx.Int64(row) * BN + fx.Int64(col))
                    )
        gpu.barrier()
        for cp in range_constexpr(C_PASSES):
            if const_expr(PARTIAL):
                base = (tid % STORERS) * VEC
            else:
                base = tid * VEC + cp * THREADS * VEC
            r = base // BN
            c = base % BN
            tot = None
            for w in range_constexpr(SPLIT_K):
                v = fx.ptr_load(
                    p_lds_ptr + (fx.Int64(base) + w * (BM * BN)),
                    result_type=fx.Vector.make_type(VEC, fx.Float32),
                )
                tot = _ir(v) if tot is None else arith.addf(tot, _ir(v))
            c_bf = arith.trunc_f(T.vec(VEC, T.bf16), tot)
            if const_expr(VEC == 2):
                c_out = llvm.BitcastOp(T.i32, _ir(c_bf)).result
            else:
                c_out = vector.bitcast(T.vec(VEC // 2, T.i32), _ir(c_bf))
            off = arith.index_cast(T.i32, (fx.Index(m_off + r) * n + fx.Index(n_off + c)) * 2)
            if const_expr(EDGE or PARTIAL):
                # Rows past M / non-storer threads: push the offset outside the
                # descriptor so the store drops (no divergent branch).
                if const_expr(PARTIAL):
                    # tid < STORERS and r < m  <=>  tid < min(STORERS, m*BN/VEC)
                    key = fx.Index(tid)
                    lim = min(STORERS, m * BN // VEC) if EDGE else STORERS
                else:
                    key = fx.Index(r)
                    lim = m
                keep = arith.cmpi(
                    arith.CmpIPredicate.slt,
                    _ir(arith.index_cast(T.i32, key)),
                    _ir(arith.constant(lim, type=T.i32)),
                )
                off = arith.select(
                    keep, _ir(off), _ir(arith.constant(0x7FFFFFF0, type=T.i32))
                )
            rocdl.raw_ptr_buffer_store(
                c_out, _ir(c_rsrc), _ir(off), _ir(arith.constant(0, type=T.i32))
            )

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),
    ):
        gemm_packed_splitk_kernel(A, B, C).launch(
            grid=(GRID, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


@functools.lru_cache(maxsize=None)
def _build_weight_pack(n, k):
    """Pack B as [N/16, K/32, lane64, bf16x8] for vector MFMA loads."""
    @flyc.kernel(known_block_size=[256, 1, 1])
    def pack_kernel(B: fx.Tensor, P: fx.Tensor):
        Bb = fx.rocdl.make_buffer_tensor(B)
        Pb = fx.rocdl.make_buffer_tensor(P)
        br = fx.rocdl.get_buffer_rsrc(fx.get_iter(Bb))
        pr = fx.rocdl.get_buffer_rsrc(fx.get_iter(Pb))
        idx = fx.block_idx.x * 256 + fx.thread_idx.x
        lane = idx % 64
        tile = idx // 64
        nr = tile // (k // 32) * 16 + lane % 16
        kc = tile % (k // 32) * 32 + lane // 16 * 8
        value = rocdl.raw_ptr_buffer_load(T.vec(4, T.i32), _ir(br), _ir(fx.Int32((nr * k + kc) * 2)), _ir(arith.constant(0, type=T.i32)))
        rocdl.raw_ptr_buffer_store(_ir(value), _ir(pr), _ir(fx.Int32(idx * 16)), _ir(arith.constant(0, type=T.i32)))

    @flyc.jit
    def launch(B: fx.Tensor, P: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        pack_kernel(B, P).launch(grid=(n * k // 2048, 1, 1), block=(256, 1, 1), stream=stream)
    return launch

_PACKED_CONFIG = {
    4: (16, 16, 128, 4, 4, 0),
    512: (32, 64, 64, 4, 3, 4),
    1024: (64, 64, 64, 4, 3, 4),
    2048: (128, 64, 64, 4, 2, 8),
}


@functools.lru_cache(maxsize=None)
def _build_gemv_launcher(n, k):
    """Assign one output column per wave, with BF16 dot2 and FP32 reduction."""
    @flyc.kernel(known_block_size=[256, 1, 1])
    def gemv_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        Ab = fx.rocdl.make_buffer_tensor(A)
        Bb = fx.rocdl.make_buffer_tensor(B)
        Cb = fx.rocdl.make_buffer_tensor(C)
        ar = fx.rocdl.get_buffer_rsrc(fx.get_iter(Ab))
        br = fx.rocdl.get_buffer_rsrc(fx.get_iter(Bb))
        cr = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))
        tid = fx.thread_idx.x
        lane = tid % 64
        col = fx.block_idx.x * 4 + tid // 64
        aa = []
        bb = []
        for it in range_constexpr(k // 512):
            off = fx.Int32((lane * 8 + it * 512) * 2)
            aa.append(rocdl.raw_ptr_buffer_load(T.vec(4, T.i32), _ir(ar), _ir(off), _ir(arith.constant(0, type=T.i32))))
            boff = fx.Int32((col * k + lane * 8 + it * 512) * 2)
            bb.append(rocdl.raw_ptr_buffer_load(T.vec(4, T.i32), _ir(br), _ir(boff), _ir(arith.constant(0, type=T.i32))))
        acc = arith.constant(0.0, type=T.f32)
        for it in range_constexpr(k // 512):
            for q in range_constexpr(4):
                av = llvm.BitcastOp(T.vec(2, T.bf16), vector.extract(_ir(aa[it]), static_position=[q], dynamic_position=[])).result
                bv = llvm.BitcastOp(T.vec(2, T.bf16), vector.extract(_ir(bb[it]), static_position=[q], dynamic_position=[])).result
                acc = rocdl.fdot2_f32_bf16(T.f32, av, bv, _ir(acc), clamp=False).result
        for shift in range_constexpr(6):
            other = rocdl.ds_bpermute(T.i32, _ir(fx.Int32((lane ^ (1 << shift)) * 4)), llvm.BitcastOp(T.i32, _ir(acc)).result)
            acc = arith.addf(_ir(acc), llvm.BitcastOp(T.f32, _ir(other)).result)
        if lane == 0:
            out = arith.trunc_f(T.bf16, _ir(acc))
            rocdl.raw_ptr_buffer_store(out, _ir(cr), _ir(fx.Int32(col * 2)), _ir(arith.constant(0, type=T.i32)))

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        gemv_kernel(A, B, C).launch(grid=(n // 4, 1, 1), block=(256, 1, 1), stream=stream)
    return launch


@functools.lru_cache(maxsize=None)
def _build_multi_gemv_launcher(m, n, k):
    """Reuse B across rows and interleave independent FP32 dot2 chains."""
    @flyc.kernel(known_block_size=[256, 1, 1])
    def gemv_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        Ab = fx.rocdl.make_buffer_tensor(A)
        Bb = fx.rocdl.make_buffer_tensor(B)
        Cb = fx.rocdl.make_buffer_tensor(C)
        ar = fx.rocdl.get_buffer_rsrc(fx.get_iter(Ab))
        br = fx.rocdl.get_buffer_rsrc(fx.get_iter(Bb))
        cr = fx.rocdl.get_buffer_rsrc(fx.get_iter(Cb))
        tid = fx.thread_idx.x
        lane = tid % 64
        col = fx.block_idx.x * 4 + tid // 64
        aa = [[] for _ in range_constexpr(m)]
        bb = []
        for it in range_constexpr(k // 512):
            for r in range_constexpr(m):
                off = fx.Int32((r * k + lane * 8 + it * 512) * 2)
                aa[r].append(rocdl.raw_ptr_buffer_load(T.vec(4, T.i32), _ir(ar), _ir(off), _ir(arith.constant(0, type=T.i32))))
            boff = fx.Int32((col * k + lane * 8 + it * 512) * 2)
            bb.append(rocdl.raw_ptr_buffer_load(T.vec(4, T.i32), _ir(br), _ir(boff), _ir(arith.constant(0, type=T.i32))))
        acc = [arith.constant(0.0, type=T.f32) for _ in range_constexpr(m)]
        for it in range_constexpr(k // 512):
            for q in range_constexpr(4):
                bv = llvm.BitcastOp(T.vec(2, T.bf16), vector.extract(_ir(bb[it]), static_position=[q], dynamic_position=[])).result
                for r in range_constexpr(m):
                    av = llvm.BitcastOp(T.vec(2, T.bf16), vector.extract(_ir(aa[r][it]), static_position=[q], dynamic_position=[])).result
                    acc[r] = rocdl.fdot2_f32_bf16(T.f32, av, bv, _ir(acc[r]), clamp=False).result
        for shift in range_constexpr(6):
            for r in range_constexpr(m):
                other = rocdl.ds_bpermute(T.i32, _ir(fx.Int32((lane ^ (1 << shift)) * 4)), llvm.BitcastOp(T.i32, _ir(acc[r])).result)
                acc[r] = arith.addf(_ir(acc[r]), llvm.BitcastOp(T.f32, _ir(other)).result)
        if lane == 0:
            for r in range_constexpr(m):
                out = arith.trunc_f(T.bf16, _ir(acc[r]))
                rocdl.raw_ptr_buffer_store(out, _ir(cr), _ir(fx.Int32((r * n + col) * 2)), _ir(arith.constant(0, type=T.i32)))

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        gemv_kernel(A, B, C).launch(grid=(n // 4, 1, 1), block=(256, 1, 1), stream=stream)
    return launch


def build_gemm_a16w16_nt_n1024_k4096_module(m, n, k, **kwargs):
    """Return a launch callable computing ``A @ B.T`` for the given shape."""
    m = int(m)
    n = int(n)
    k = int(k)
    sk_cfg = _LDS_SPLITK_CONFIG.get(m)
    lds_cfg = _lds_config(m, n)
    use_packed = m in _PACKED_CONFIG and n == 1024 and k == 4096
    if m == 1 and n == 1024 and k == 4096:
        launch = _build_gemv_launcher(n, k)
    elif m == 2 and n == 1024 and k == 4096:
        launch = _build_multi_gemv_launcher(m, n, k)
    elif use_packed:
        cfg = _PACKED_CONFIG[m]
        launch = _build_packed_splitk_launcher(m, n, k, cfg)
    elif sk_cfg is not None and n % sk_cfg[1] == 0:
        launch = _build_lds_splitk_launcher(m, n, k, sk_cfg)
    elif lds_cfg is not None:
        launch = _build_lds_launcher(m, n, k, lds_cfg)
    else:
        launch = _build_launcher(m, n, k, _select_config(m))

    pack = _build_weight_pack(n, k)
    packed_weight = torch.empty((n, k), dtype=torch.bfloat16, device="cuda") if use_packed else None

    def launch_fn(a, b, out):
        stream = fx.Stream(torch.cuda.current_stream())
        if use_packed:
            pack(b, packed_weight, stream=stream)
        launch(a, packed_weight if use_packed else b, out, stream=stream)

    return launch_fn

# ---------------------------------------------------------------------------
# AKLR workload-schema entry point. Additive: the builder above keeps its name
# and body, so the module the campaign measured is still exactly what runs.
# Launches are cached by shape because the builder compiles for one shape.
# ---------------------------------------------------------------------------

import functools as _aklr_functools


@_aklr_functools.lru_cache(maxsize=None)
def _aklr_launch(m, n, k):
    return build_gemm_a16w16_nt_n1024_k4096_module(m=m, n=n, k=k)


def run(*, a, b, trans_b, bias, out_dtype, out):
    """Compute gemm_a16w16_nt_n1024_k4096 into ``out``; attrs are fixed by the schema point."""
    _aklr_launch(a.shape[0], b.shape[0], a.shape[1])(a, b, out)
