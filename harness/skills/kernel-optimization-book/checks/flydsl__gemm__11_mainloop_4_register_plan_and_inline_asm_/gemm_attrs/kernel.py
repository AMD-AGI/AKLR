"""FlyDSL bf16 GEMM out = a @ b^T: aiter's async-LDS FlyDSL HGEMM at split-K 1, so every output element
is summed in one fixed order. Tile, K depth, stages and warp layout are tuned per m; others run the library.
"""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 6144
_K = 1536
_AUX_SC1 = 16  # buffer store cache policy: sc1 (system-coherent write-through scope)

# m -> (_build_tiled's arguments after m, whose parameters name the fields; its keyword options).
_CONFIGS = types.MappingProxyType(
    {
        256: ((64, 96, 128, 3, 4, 2), {"READ_AHEAD": True}),
        512: (
            (128, 96, 64, 4, 2, 2),
            {"DMA_AT": 1, "A_FIRST": True, "READ_ORDER": True, "SOFF": True},
        ),
        1024: (
            (128, 192, 64, 4, 2, 4),
            {"DMA_AT": 1, "A_FIRST": True, "READ_ORDER": True, "SOFF": True},
        ),
        4096: (
            (256, 384, 64, 2, 2, 4),
            {
                "MFMA32": True,
                "C_SPLIT": 2,
                "SWZ_SHIFT": 1,
                "DMA_AT": 1,
                "EARLY": True,
                "SOFF": True,
            },
        ),
    }
)


def _as_i32(v):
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


def _byte_off(elem_off, elem_ty):
    return std_arith.MulIOp(_as_i32(elem_off), fx.arith.constant(elem_ty.width // 8)).result


def _bstore(data, rsrc, elem_off):
    data = fx.arith.unwrap(data)
    off = _byte_off(elem_off, data.type.element_type)
    rocdl_d.RawPtrBufferStoreOp(
        data, rsrc, off, fx.arith.constant(0), aux=ir.IntegerAttr.get(T.i32, _AUX_SC1)
    )


def _library(a, b, out, stream):
    torch.matmul(a, b.t(), out=out)


@functools.cache
def _launcher(m):
    cfg = _CONFIGS.get(m)
    if cfg is None:
        return _library
    row, opts = cfg
    return _build_tiled(m, *row, **opts)


def _swizzle_xor16(row, col_in_bytes, k_blocks16, shift):
    # shift keys the XOR on row >> shift, so the rows one LDS read phase covers land on distinct banks.
    if shift:
        row = row // (1 << shift)
    return col_in_bytes ^ ((row % k_blocks16) * 16)


def _lds_ptr3(base_i64, byte_off_i64):
    ptr_ty = fx.PointerType.get(T.i8, fx.AddressSpace.Shared)
    return fx.to_llvm_ptr(fx.inttoptr(ptr_ty, base_i64 + byte_off_i64))


def _gep(base_ptr, byte_offset=None, static_byte_offset=0):
    base_ptr = fx.arith.unwrap(base_ptr)
    if byte_offset is None:
        dyn, raw = [], [int(static_byte_offset)]
    else:
        off = fx.arith.unwrap(byte_offset)
        if isinstance(off.type, ir.IndexType):
            off = std_arith.IndexCastOp(T.i64, off).result
        dyn, raw = [off], [-(2**31)]
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, raw, T.i8, None).result


def _build_tiled(
    m,
    TILE_M,
    TILE_N,
    TILE_K,
    STAGES,
    BLOCK_M_WARPS,
    BLOCK_N_WARPS,
    READ_AHEAD=False,
    DMA_AT=0,
    A_FIRST=False,
    READ_ORDER=False,
    SOFF=False,
    MFMA32=False,
    C_SPLIT=1,
    SWZ_SHIFT=0,
    EARLY=False,
    ATTR_WHERE=None,
    ATTR_KEY="llvm.passthrough",
    ATTR_ENTRIES=(),
    NO_FWGS=False,
):
    n, k = _N, _K
    # B is streamed once per M block; a non-temporal load keeps it from displacing reused A lines.
    B_BITS = "sc0 nt"
    A_BITS = "sc0"
    WARP_SIZE = 64
    DTYPE_BYTES = 2
    LDG_VEC_SIZE = 8
    DMA_BYTES = 16
    # MFMA32 takes the larger atom, which halves the operand reads per MFMA.
    WMMA_M = 32 if MFMA32 else 16
    WMMA_N = WMMA_M
    WMMA_K = 16 if MFMA32 else 32
    WMMA_FRAG_VALUES = 8
    WMMA_C_FRAG_VALUES = 16 if MFMA32 else 4
    # A lane's C fragment of the larger atom is runs of C_RUN consecutive n, the lane halves interleaved.
    C_RUN = 4
    C_RUNS = WMMA_C_FRAG_VALUES // C_RUN
    C_RUN_STRIDE = C_RUN * (WARP_SIZE // WMMA_M)
    BLOCK_K = TILE_K
    BLOCK_K_LOOPS = k // BLOCK_K
    assert k % BLOCK_K == 0 and BLOCK_K_LOOPS >= STAGES
    WARP_K_STEPS = BLOCK_K // WMMA_K
    BLOCK_THREADS = BLOCK_M_WARPS * BLOCK_N_WARPS * WARP_SIZE
    WARP_M_STEPS = TILE_M // BLOCK_M_WARPS // WMMA_M
    WARP_N_STEPS = TILE_N // BLOCK_N_WARPS // WMMA_N
    assert WARP_M_STEPS >= 1 and WARP_N_STEPS >= 1
    WARP_M = WARP_M_STEPS * WMMA_M
    WARP_N = WARP_N_STEPS * WMMA_N
    BLOCK_M = BLOCK_M_WARPS * WARP_M
    BLOCK_N = BLOCK_N_WARPS * WARP_N
    assert BLOCK_M == TILE_M and BLOCK_N == TILE_N and n % BLOCK_N == 0 and m % BLOCK_M == 0
    N_BLOCKS = n // BLOCK_N
    GRID = m // BLOCK_M * N_BLOCKS
    LDG_C_X_THREADS = BLOCK_N // LDG_VEC_SIZE
    C_VECS = BLOCK_M * BLOCK_N // LDG_VEC_SIZE
    LDG_REG_C_COUNT = (C_VECS + BLOCK_THREADS - 1) // BLOCK_THREADS
    C_PARTIAL = C_VECS % BLOCK_THREADS != 0
    BLOCK_K_BYTES = BLOCK_K * DTYPE_BYTES
    AS_ELEMS = STAGES * BLOCK_M * BLOCK_K
    BS_ELEMS = STAGES * BLOCK_N * BLOCK_K
    # The MFMA operands are swapped so a lane holds consecutive n of one m row; C is staged in LDS
    # at a row stride padded by one store vector, which keeps the vector reads aligned.
    C_STRIDE = BLOCK_N + LDG_VEC_SIZE
    # C_SPLIT stages C a part of BLOCK_M // C_SPLIT rows at a time, one wave row per part.
    assert C_SPLIT == 1 or (MFMA32 and BLOCK_M_WARPS % C_SPLIT == 0)
    N_EARLY = int(EARLY)
    CMN_ELEMS = (BLOCK_M - BLOCK_M_WARPS * WMMA_M * N_EARLY) // C_SPLIT * C_STRIDE
    # EARLY: the last K step stores each wave's first atom row via its free ring stage while other MFMAs run.
    assert not EARLY or (MFMA32 and STAGES == 2 and BLOCK_M_WARPS == 2)
    LDS_ELEMS = max(AS_ELEMS + BS_ELEMS, CMN_ELEMS)
    LDG_ASYNC_VEC_SIZE = DMA_BYTES // DTYPE_BYTES
    LDG_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    ROUND_ELEMS = LDG_ASYNC_VEC_SIZE * BLOCK_THREADS
    assert BLOCK_M * BLOCK_K % ROUND_ELEMS == 0 and BLOCK_N * BLOCK_K % ROUND_ELEMS == 0
    A_LOADS = BLOCK_M * BLOCK_K // ROUND_ELEMS
    B_LOADS = BLOCK_N * BLOCK_K // ROUND_ELEMS
    assert A_LOADS >= 1 and B_LOADS >= 1
    LDG_WAIT_COUNT = B_LOADS + A_LOADS
    assert (STAGES - 2) * LDG_WAIT_COUNT < 63
    FWGS = BLOCK_THREADS > 256 and not NO_FWGS
    LdsArr = fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def gemm_n6144_k1536_tiled(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        acc_init = arith.constant_vector(0.0, T.vec(WMMA_C_FRAG_VALUES, T.f32))
        bf16x8_ty = fx.Vector.make_type(LDG_VEC_SIZE, fx.BFloat16)
        a_rsrc = _rsrc(A, m * k * DTYPE_BYTES)
        b_rsrc = _rsrc(B, n * k * DTYPE_BYTES)
        c_rsrc = _rsrc(C, m * n * DTYPE_BYTES)
        lds_base = fx.SharedAllocator().allocate(LdsArr).peek().ptr
        a_lds_ptr = lds_base
        b_lds_ptr = lds_base + AS_ELEMS
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = a_lds_i64 + fx.Int64(AS_ELEMS * DTYPE_BYTES)

        tid = fx.thread_idx.x
        wid = tid // WARP_SIZE
        w_tid = tid % WARP_SIZE
        pid = fx.block_idx.x
        block_m_idx = pid // N_BLOCKS
        block_n_idx = pid % N_BLOCKS
        m_offset = fx.Index(block_m_idx * BLOCK_M)
        n_offset = fx.Index(block_n_idx * BLOCK_N)
        k_blocks16 = fx.Int32(BLOCK_K_BYTES // 16)
        warp_m_idx = wid // BLOCK_N_WARPS * WARP_M
        warp_n_idx = wid % BLOCK_N_WARPS * WARP_N
        ldmatrix_m_idx = w_tid % WMMA_M
        ldmatrix_k_vec_idx = w_tid // WMMA_M * WMMA_FRAG_VALUES
        c_frags = [acc_init] * (WARP_M_STEPS * WARP_N_STEPS)

        def mfma(a_frag, b_frag, c_frag):
            if const_expr(MFMA32):
                return rocdl.mfma_f32_32x32x16_bf16(
                    T.vec(WMMA_C_FRAG_VALUES, T.f32), [b_frag, a_frag, c_frag, 0, 0, 0]
                )
            return rocdl.mfma_f32_16x16x32_bf16(
                T.vec(WMMA_C_FRAG_VALUES, T.f32), [b_frag, a_frag, c_frag, 0, 0, 0]
            )

        def wait_barrier(vmcnt):
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier",
                "",
                has_side_effects=True,
            )

        warp_offset = rocdl.readfirstlane(
            T.i64,
            arith.index_cast(
                T.i64,
                fx.Index(wid) * arith.constant(WARP_SIZE * DMA_BYTES, index=True),
            ),
        )

        def buffer_load_lds_inline(rsrc, lds_ptr, global_offset, bits, soff):
            # soff carries the uniform K byte offset, so the per-thread voffset is the same every K step.
            if const_expr(soff is None):
                llvm.InlineAsmOp(
                    None,
                    [lds_ptr, global_offset, rsrc],
                    "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen " + bits + " lds",
                    "s,v,s",
                    has_side_effects=True,
                )
            else:
                llvm.InlineAsmOp(
                    None,
                    [lds_ptr, global_offset, rsrc, soff],
                    "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen " + bits + " lds",
                    "s,v,s,s",
                    has_side_effects=True,
                )

        def split_k(k_offset, col_in_bytes):
            # Returns the element column the voffset carries and the soffset (None: all in voffset).
            if const_expr(SOFF):
                return fx.Index(col_in_bytes // DTYPE_BYTES), _as_i32(k_offset * DTYPE_BYTES)
            return fx.Index(k_offset + col_in_bytes // DTYPE_BYTES), None

        def ldg_sts_async(rsrc, lds_i64, rows, row_offset, bits, loads, k_offset, write_stage):
            lds_ptr = None
            for ii in range_constexpr(loads):
                global_tid = BLOCK_THREADS * ii + tid
                row_local_idx = global_tid // LDG_X_THREADS_AS
                k_local_idx = global_tid % LDG_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
                col_in_bytes = k_local_idx * DTYPE_BYTES
                col_in_bytes = _swizzle_xor16(row_local_idx, col_in_bytes, k_blocks16, SWZ_SHIFT)
                row_idx = row_offset + fx.Index(row_local_idx)
                col_idx, soff = split_k(k_offset, col_in_bytes)
                global_offset = (row_idx * k + col_idx) * DTYPE_BYTES
                global_offset = arith.index_cast(T.i32, global_offset)
                if const_expr(lds_ptr is None):
                    stage_off = arith.index_cast(
                        T.i64, fx.Index(write_stage) * (rows * BLOCK_K * DTYPE_BYTES)
                    )
                    lds_ptr = _gep(_lds_ptr3(lds_i64, fx.Int64(stage_off)), warp_offset)
                else:
                    lds_ptr = _gep(lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES)
                buffer_load_lds_inline(rsrc, lds_ptr, global_offset, bits=bits, soff=soff)

        def ldg_sts_a_async(k_offset, write_stage):
            ldg_sts_async(a_rsrc, a_lds_i64, BLOCK_M, m_offset, A_BITS, A_LOADS, k_offset, write_stage)

        def ldg_sts_b_async(k_offset, write_stage):
            ldg_sts_async(b_rsrc, b_lds_i64, BLOCK_N, n_offset, B_BITS, B_LOADS, k_offset, write_stage)

        def issue_dma(k_offset, write_stage):
            if const_expr(A_FIRST):
                ldg_sts_a_async(k_offset, write_stage)
                ldg_sts_b_async(k_offset, write_stage)
            else:
                ldg_sts_b_async(k_offset, write_stage)
                ldg_sts_a_async(k_offset, write_stage)

        def load_frag(lds_ptr, rows, s, row, warp_atom_k_idx):
            col_in_bytes = (warp_atom_k_idx + ldmatrix_k_vec_idx) * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(row, col_in_bytes, k_blocks16, SWZ_SHIFT)
            elem_off = (
                fx.Int64(s) * (rows * BLOCK_K)
                + fx.Int64(row) * BLOCK_K
                + fx.Int64(col_in_bytes // DTYPE_BYTES)
            )
            return fx.ptr_load(lds_ptr + elem_off, result_type=bf16x8_ty)

        def store_c_vec(lds_off, m_global, n_local):
            vec = fx.ptr_load(lds_base + lds_off, result_type=bf16x8_ty)
            _bstore(vec, c_rsrc, m_global * n + block_n_idx * BLOCK_N + n_local)

        def load_b_frag(s, n_step, warp_atom_k_idx):
            row = warp_n_idx + n_step * WMMA_N + ldmatrix_m_idx
            return load_frag(b_lds_ptr, BLOCK_N, s, row, warp_atom_k_idx)

        def load_a_frag(s, m_step, warp_atom_k_idx):
            row = warp_m_idx + m_step * WMMA_M + ldmatrix_m_idx
            return load_frag(a_lds_ptr, BLOCK_M, s, row, warp_atom_k_idx)

        def ldmatrix_compute_tile_streaming(lds_stage, c_frags, dma_fn=None):
            # The step's DMAs follow K slice DMA_AT's reads; READ_AHEAD reads each slice one slice early.
            s = fx.Index(lds_stage)
            c_new = list(c_frags)

            def reads(kk):
                wk = kk * WMMA_K
                if const_expr(READ_ORDER and kk == 0):
                    # Issue the slice in MFMA consumption order (a0, every b, then the other a),
                    # fenced so the scheduler keeps it: the first MFMA waits on two reads, not all.
                    a_frags = [load_a_frag(s, 0, wk)]
                    rocdl.sched_barrier(0)
                    b_frags = []
                    for ii in range_constexpr(WARP_N_STEPS):
                        b_frags.append(load_b_frag(s, ii, wk))
                        rocdl.sched_barrier(0)
                    for ii in range_constexpr(1, WARP_M_STEPS):
                        a_frags.append(load_a_frag(s, ii, wk))
                        rocdl.sched_barrier(0)
                    return a_frags, b_frags
                b_frags = [load_b_frag(s, ii, wk) for ii in range_constexpr(WARP_N_STEPS)]
                a_frags = [load_a_frag(s, ii, wk) for ii in range_constexpr(WARP_M_STEPS)]
                return a_frags, b_frags

            pend = {}
            for kk in range_constexpr(WARP_K_STEPS):
                if const_expr(kk not in pend):
                    pend[kk] = reads(kk)
                if const_expr(kk == DMA_AT and dma_fn is not None):
                    dma_fn()
                if const_expr(READ_AHEAD and kk + 1 < WARP_K_STEPS):
                    pend[kk + 1] = reads(kk + 1)
                a_frags, b_frags = pend.pop(kk)
                rocdl.sched_barrier(0)
                for ii in range_constexpr(WARP_M_STEPS):
                    for jj in range_constexpr(WARP_N_STEPS):
                        c_idx = ii * WARP_N_STEPS + jj
                        c_new[c_idx] = mfma(a_frags[ii], b_frags[jj], c_new[c_idx])
            return c_new

        c_m = w_tid % WMMA_M
        c_q = w_tid // WMMA_M * C_RUN

        def drain_early(lds_stage, c_frags):
            s = fx.Index(lds_stage)
            c_new = list(c_frags)
            for kk in range_constexpr(WARP_K_STEPS):
                wk = kk * WMMA_K
                b_frags = [load_b_frag(s, jj, wk) for jj in range_constexpr(WARP_N_STEPS)]
                a0 = load_a_frag(s, 0, wk)
                for jj in range_constexpr(WARP_N_STEPS):
                    c_new[jj] = mfma(a0, b_frags[jj], c_new[jj])
            # The stage this step does not read: A's part for wave row 0, B's for wave row 1.
            free = (BLOCK_K_LOOPS - STAGES) % STAGES
            e_stride = fx.Int64(AS_ELEMS + free * (BLOCK_N - BLOCK_M) * BLOCK_K)
            e_base = fx.Int64(free * BLOCK_M * BLOCK_K) + fx.Int64(wid // BLOCK_N_WARPS) * e_stride
            for jj in range_constexpr(WARP_N_STEPS):
                cast = Vector(c_new[jj]).to(fx.BFloat16)
                for g in range_constexpr(C_RUNS):
                    part = cast.shuffle(cast, [C_RUN * g + e for e in range(C_RUN)])
                    e_off = fx.Int64(c_m * C_STRIDE + warp_n_idx + jj * WMMA_N + g * C_RUN_STRIDE + c_q)
                    fx.ptr_store(part, lds_base + (e_base + e_off))
            fx.gpu.barrier()
            E_VECS = BLOCK_M_WARPS * WMMA_M * BLOCK_N // LDG_VEC_SIZE
            for i in range_constexpr(E_VECS // BLOCK_THREADS):
                global_tid = BLOCK_THREADS * i + tid
                r = global_tid // LDG_C_X_THREADS
                wr = r // WMMA_M
                r_in = r % WMMA_M
                n_local = global_tid % LDG_C_X_THREADS * LDG_VEC_SIZE
                rb = fx.Int64(free * BLOCK_M * BLOCK_K) + fx.Int64(wr) * e_stride
                m_global = block_m_idx * BLOCK_M + wr * WARP_M + r_in
                store_c_vec(rb + fx.Int64(r_in) * C_STRIDE + fx.Int64(n_local), m_global, n_local)
            for kk in range_constexpr(WARP_K_STEPS):
                wk = kk * WMMA_K
                b_frags = [load_b_frag(s, jj, wk) for jj in range_constexpr(WARP_N_STEPS)]
                a_frags = [load_a_frag(s, ii, wk) for ii in range_constexpr(1, WARP_M_STEPS)]
                for ii in range_constexpr(1, WARP_M_STEPS):
                    for jj in range_constexpr(WARP_N_STEPS):
                        c_idx = ii * WARP_N_STEPS + jj
                        c_new[c_idx] = mfma(a_frags[ii - 1], b_frags[jj], c_new[c_idx])
            return c_new

        def hot_loop_scheduler():
            for ki in range_constexpr(WARP_K_STEPS):
                for i in range_constexpr(WARP_N_STEPS):
                    rocdl.sched_dsrd(1)
                for i in range_constexpr(WARP_M_STEPS):
                    rocdl.sched_dsrd(1)
                if const_expr(ki == 0):
                    for i in range_constexpr(LDG_WAIT_COUNT):
                        rocdl.sched_vmem(1)
                for i in range_constexpr(WARP_M_STEPS):
                    rocdl.sched_mfma(WARP_N_STEPS)
            rocdl.sched_barrier(0)

        ks_begin = fx.Int32(0)
        for s in range_constexpr(STAGES - 1):
            ldg_sts_b_async(ks_begin + s * BLOCK_K, s)
            ldg_sts_a_async(ks_begin + s * BLOCK_K, s)
        rocdl.sched_barrier(0)

        init_state = [ks_begin, arith.constant(0, index=True)] + c_frags
        for bki, state in range(0, BLOCK_K_LOOPS - (STAGES - 1), 1, init=init_state):
            k_offset = state[0]
            current_stage = fx.Index(state[1])
            c_frags = state[2:]
            next_stage = (current_stage + 1) % STAGES
            write_stage = (current_stage + STAGES - 1) % STAGES
            wait_barrier((STAGES - 2) * LDG_WAIT_COUNT)
            dma = functools.partial(issue_dma, k_offset + (STAGES - 1) * BLOCK_K, write_stage)
            c_frags_new = ldmatrix_compute_tile_streaming(current_stage, c_frags, dma)
            k_offset_next = k_offset + fx.Int32(BLOCK_K)
            hot_loop_scheduler()
            results = yield [k_offset_next, next_stage] + c_frags_new
        current_stage = fx.Index(results[1])
        c_frags = results[2:]
        for s in range_constexpr(STAGES - 1):
            wait_barrier((STAGES - 2 - s) * LDG_WAIT_COUNT)
            if const_expr(EARLY):
                c_frags = drain_early(current_stage, c_frags)
            else:
                c_frags = ldmatrix_compute_tile_streaming(current_stage, c_frags)
            current_stage = (current_stage + 1) % STAGES

        if const_expr(MFMA32):
            # Part h is wave rows h*WPP.. less any EARLY atom row: those waves stage it, all threads store it.
            WR_ROWS = WARP_M - N_EARLY * WMMA_M
            WPP = BLOCK_M_WARPS // C_SPLIT
            PART_VECS = WPP * WR_ROWS * BLOCK_N // LDG_VEC_SIZE
            assert PART_VECS % BLOCK_THREADS == 0
            wave_row = wid // BLOCK_N_WARPS
            for h in range_constexpr(C_SPLIT):
                fx.gpu.barrier()

                def stage_part():
                    for ii in range_constexpr(N_EARLY, WARP_M_STEPS):
                        for jj in range_constexpr(WARP_N_STEPS):
                            cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                            lds_m = fx.Int64((wave_row % WPP) * WR_ROWS + (ii - N_EARLY) * WMMA_M + c_m)
                            for g in range_constexpr(C_RUNS):
                                part = cast.shuffle(cast, [C_RUN * g + e for e in range(C_RUN)])
                                lds_n = fx.Int64(warp_n_idx + jj * WMMA_N + g * C_RUN_STRIDE + c_q)
                                fx.ptr_store(part, lds_base + (lds_m * C_STRIDE + lds_n))

                if const_expr(C_SPLIT == 1):
                    stage_part()
                else:
                    if wave_row == fx.Int32(h):
                        stage_part()
                fx.gpu.barrier()
                for i in range_constexpr(PART_VECS // BLOCK_THREADS):
                    global_tid = BLOCK_THREADS * i + tid
                    r = global_tid // LDG_C_X_THREADS
                    n_local = global_tid % LDG_C_X_THREADS * LDG_VEC_SIZE
                    if const_expr(WPP == 1):
                        m_tile = h * WARP_M + N_EARLY * WMMA_M + r
                    else:
                        m_tile = (h * WPP + r // WR_ROWS) * WARP_M + N_EARLY * WMMA_M + r % WR_ROWS
                    m_global = block_m_idx * BLOCK_M + m_tile
                    store_c_vec(fx.Int64(r) * C_STRIDE + fx.Int64(n_local), m_global, n_local)
        else:
            c_m_vec_idx = w_tid // WMMA_N * WMMA_C_FRAG_VALUES
            c_n_idx = w_tid % WMMA_N
            fx.gpu.barrier()
            for ii in range_constexpr(WARP_M_STEPS):
                for jj in range_constexpr(WARP_N_STEPS):
                    cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                    lds_m = fx.Int64(warp_m_idx + ii * WMMA_M + c_n_idx)
                    lds_n = fx.Int64(warp_n_idx + jj * WMMA_N + c_m_vec_idx)
                    fx.ptr_store(cast, lds_base + (lds_m * C_STRIDE + lds_n))
            fx.gpu.barrier()
            for i in range_constexpr(LDG_REG_C_COUNT):
                global_tid = BLOCK_THREADS * i + tid
                m_local = global_tid // LDG_C_X_THREADS
                n_local = global_tid % LDG_C_X_THREADS * LDG_VEC_SIZE
                m_global = block_m_idx * BLOCK_M + m_local
                lds_off = fx.Int64(m_local) * C_STRIDE + fx.Int64(n_local)
                if const_expr(C_PARTIAL):
                    if fx.Int32(global_tid) < fx.Int32(C_VECS):
                        store_c_vec(lds_off, m_global, n_local)
                else:
                    store_c_vec(lds_off, m_global, n_local)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        value_attrs = {"rocdl.flat_work_group_size": f"{BLOCK_THREADS},{BLOCK_THREADS}"} if FWGS else {}
        # the check's knob: the same LLVM function attributes under ATTR_KEY, in the kernel call or in .launch
        extra = {ATTR_KEY: [list(e) for e in ATTR_ENTRIES]} if ATTR_ENTRIES else {}
        kernel_attrs = extra if ATTR_WHERE == "kernel" and extra else None
        if ATTR_WHERE == "launch":
            value_attrs = {**value_attrs, **extra}
        gemm_n6144_k1536_tiled(A, B, C, value_attrs=kernel_attrs).launch(
            grid=(GRID, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
            value_attrs=value_attrs or None,
        )

    # Static-layout tensors make the kernel's arguments three bare pointers, which LLVM preloads into
    # SGPRs: no kernarg s_load before the first copy. FlyDSL exposes the option only as a compile hint.
    launch.compile_hints = {
        **launch.compile_hints,
        "llvm_options": {"amdgpu-kernarg-preload-count": 3},
    }

    def launch_preloaded(A, B, C, stream):
        launch(
            flyc.from_torch_tensor(A),
            flyc.from_torch_tensor(B),
            flyc.from_torch_tensor(C),
            stream=stream,
        )

    return launch_preloaded


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("gemm_n6144_k1536 expects trans_b=True and no bias")
    launch = _launcher(a.shape[0])
    launch(a, b, out, stream=fx.Stream(torch.cuda.current_stream(a.device)))


def make_run(m, **attr):
    """run() of the tuned config for m, built with the check's attribute knobs (ATTR_WHERE, ATTR_KEY, ATTR_ENTRIES)."""
    row, opts = _CONFIGS[m]
    launch = _build_tiled(m, *row, **opts, **attr)

    def run_variant(*, a, b, trans_b, bias, out_dtype, out):
        launch(a, b, out, stream=fx.Stream(torch.cuda.current_stream(a.device)))

    return run_variant
