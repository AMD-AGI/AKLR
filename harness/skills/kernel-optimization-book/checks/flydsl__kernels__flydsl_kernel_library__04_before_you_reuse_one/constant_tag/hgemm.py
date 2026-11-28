"""bf16 GEMM out = a @ b.T: aiter's async-LDS FlyDSL HGEMM at split-K 1 (every output element summed in one fixed
order), with the tile, K depth, stages and wave layout as parameters. Small tiles run two workgroups per CU on VGPR
accumulators.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector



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
    buf = rocdl.make_buffer_tensor(
        tensor, max_size=False, num_records_bytes=num_records_bytes
    )
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _byte_off(elem_off, elem_ty):
    return std_arith.MulIOp(
        _as_i32(elem_off), fx.arith.constant(elem_ty.width // 8)
    ).result


def _bstore(data, rsrc, elem_off, aux=0):
    data = fx.arith.unwrap(data)
    off = _byte_off(elem_off, data.type.element_type)
    rocdl_d.RawPtrBufferStoreOp(
        data, rsrc, off, fx.arith.constant(0), aux=ir.IntegerAttr.get(T.i32, aux)
    )


def _swizzle_xor16(row, col_in_bytes, k_blocks16):
    return col_in_bytes ^ ((row % k_blocks16) * 16)


def _lds_ptr3(base_i64, byte_off_i64):
    v = fx.arith.unwrap(base_i64 + byte_off_i64)
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), v).result


def _gep(base_ptr, byte_offset=None, static_byte_offset=0):
    base_ptr = fx.arith.unwrap(base_ptr)
    if byte_offset is None:
        dyn, raw = [], [int(static_byte_offset)]
    else:
        off = fx.arith.unwrap(byte_offset)
        if isinstance(off.type, ir.IndexType):
            off = std_arith.IndexCastOp(T.i64, off).result
        if static_byte_offset != 0:
            c = std_arith.ConstantOp(
                off.type, ir.IntegerAttr.get(off.type, int(static_byte_offset))
            ).result
            off = std_arith.AddIOp(off, c).result
        dyn, raw = [off], [-(2**31)]
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, raw, T.i8, None).result


def _build_tiled(
    m,
    n,
    k,
    TILE_M,
    TILE_N,
    TILE_K,
    STAGES,
    BLOCK_M_WARPS,
    BLOCK_N_WARPS,
    C_AUX=0,
):
    B_BITS = "sc0"
    A_BITS = "sc0"
    WARP_SIZE = 64
    DTYPE_BYTES = 2
    LDG_VEC_SIZE = 8
    DMA_BYTES = 16
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 32
    WMMA_FRAG_VALUES = 8
    WMMA_C_FRAG_VALUES = 4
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
    assert BLOCK_M == TILE_M and BLOCK_N == TILE_N and n % BLOCK_N == 0
    N_BLOCKS = n // BLOCK_N
    M_BLOCKS = (m + BLOCK_M - 1) // BLOCK_M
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
    CMN_ELEMS = BLOCK_M * C_STRIDE
    LDS_ELEMS = max(AS_ELEMS + BS_ELEMS, CMN_ELEMS)
    TILES = M_BLOCKS * N_BLOCKS
    GRID = TILES
    LDG_ASYNC_VEC_SIZE = DMA_BYTES // DTYPE_BYTES
    LDG_A_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_B_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_REG_B_COUNT_AS = BLOCK_N * BLOCK_K // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    A_CHUNKS = BLOCK_M * BLOCK_K // LDG_ASYNC_VEC_SIZE
    A_FULL = A_CHUNKS // BLOCK_THREADS
    A_TAIL = A_CHUNKS % BLOCK_THREADS
    assert A_TAIL == 0
    A_LOADS = A_FULL
    assert BLOCK_N * BLOCK_K % (LDG_ASYNC_VEC_SIZE * BLOCK_THREADS) == 0
    assert A_LOADS >= 1 and LDG_REG_B_COUNT_AS >= 1
    LDG_WAIT_COUNT = LDG_REG_B_COUNT_AS + A_LOADS
    assert (STAGES - 2) * LDG_WAIT_COUNT < 63
    LdsArr = fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def gemm_family_hgemm(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        acc_init = arith.constant_vector(0.0, T.vec(WMMA_C_FRAG_VALUES, T.f32))
        bf16x8_ty = fx.Vector.make_type(LDG_VEC_SIZE, fx.BFloat16)
        a_rsrc = _rsrc(A, m * k * DTYPE_BYTES)
        b_rsrc = _rsrc(B, n * k * DTYPE_BYTES)
        c_rsrc = _rsrc(C, m * n * DTYPE_BYTES)
        lds_base = fx.SharedAllocator().allocate(LdsArr).peek().ptr
        a_lds_ptr = lds_base
        b_lds_ptr = lds_base + AS_ELEMS
        c_lds_ptr = lds_base
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = a_lds_i64 + fx.Int64(AS_ELEMS * DTYPE_BYTES)

        def as_load(stage, row, col):
            elem_off = (
                fx.Int64(stage) * (BLOCK_M * BLOCK_K)
                + fx.Int64(row) * BLOCK_K
                + fx.Int64(col)
            )
            return fx.ptr_load(a_lds_ptr + elem_off, result_type=bf16x8_ty)

        def bs_load(stage, row, col):
            elem_off = (
                fx.Int64(stage) * (BLOCK_N * BLOCK_K)
                + fx.Int64(row) * BLOCK_K
                + fx.Int64(col)
            )
            return fx.ptr_load(b_lds_ptr + elem_off, result_type=bf16x8_ty)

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
            return rocdl.mfma_f32_16x16x32_bf16(
                T.vec(WMMA_C_FRAG_VALUES, T.f32), [b_frag, a_frag, c_frag, 0, 0, 0]
            )

        def wait_barrier(vmcnt=0):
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

        def buffer_load_lds_inline(rsrc, lds_ptr, global_offset, bits):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, global_offset, rsrc],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen "
                + bits
                + " lds",
                "s,v,s",
                has_side_effects=True,
            )

        def ldg_sts_a_async_one(ii, k_offset, write_stage, lds_ptr=None, mo=None):
            if const_expr(mo is None):
                mo = m_offset
            global_tid = BLOCK_THREADS * ii + tid
            m_local_idx = global_tid // LDG_A_X_THREADS_AS
            k_local_idx = global_tid % LDG_A_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
            col_in_bytes = k_local_idx * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(m_local_idx, col_in_bytes, k_blocks16)
            # Rows past m fall outside the buffer bound and read zero without memory traffic;
            # they only feed output rows that are never stored.
            row_idx = mo + fx.Index(m_local_idx)
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = (row_idx * k + col_idx) * DTYPE_BYTES
            global_offset = arith.index_cast(T.i32, global_offset)
            if const_expr(lds_ptr is None):
                stage_off = arith.index_cast(
                    T.i64, fx.Index(write_stage) * (BLOCK_M * BLOCK_K * DTYPE_BYTES)
                )
                lds_ptr = _gep(
                    _lds_ptr3(a_lds_i64, fx.Int64(stage_off)),
                    warp_offset,
                    static_byte_offset=ii * BLOCK_THREADS * DMA_BYTES,
                )
            else:
                lds_ptr = _gep(lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES)
            buffer_load_lds_inline(a_rsrc, lds_ptr, global_offset, bits=A_BITS)
            return lds_ptr

        def ldg_sts_a_async(k_offset, lds_stage, mo=None):
            lds_ptr = None
            for i in range_constexpr(A_LOADS):
                lds_ptr = ldg_sts_a_async_one(i, k_offset, lds_stage, lds_ptr, mo)

        def ldg_sts_b_async_one(ii, k_offset, write_stage, lds_ptr=None, no=None):
            if const_expr(no is None):
                no = n_offset
            global_tid = BLOCK_THREADS * ii + tid
            n_local_idx = global_tid // LDG_B_X_THREADS_AS
            k_local_idx = global_tid % LDG_B_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
            col_in_bytes = k_local_idx * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(n_local_idx, col_in_bytes, k_blocks16)
            row_idx = no + fx.Index(n_local_idx)
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = (row_idx * k + col_idx) * DTYPE_BYTES
            global_offset = arith.index_cast(T.i32, global_offset)
            if const_expr(lds_ptr is None):
                stage_off = arith.index_cast(
                    T.i64, fx.Index(write_stage) * (BLOCK_N * BLOCK_K * DTYPE_BYTES)
                )
                lds_ptr = _gep(_lds_ptr3(b_lds_i64, fx.Int64(stage_off)), warp_offset)
            else:
                lds_ptr = _gep(lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES)
            buffer_load_lds_inline(b_rsrc, lds_ptr, global_offset, bits=B_BITS)
            return lds_ptr

        def ldg_sts_b_async(k_offset, lds_stage, no=None):
            lds_ptr = None
            for i in range_constexpr(LDG_REG_B_COUNT_AS):
                lds_ptr = ldg_sts_b_async_one(i, k_offset, lds_stage, lds_ptr, no)

        def load_b_frag(s, n_step, warp_atom_k_idx):
            row = warp_n_idx + n_step * WMMA_N + ldmatrix_m_idx
            col_in_bytes = (warp_atom_k_idx + ldmatrix_k_vec_idx) * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(row, col_in_bytes, k_blocks16)
            return bs_load(s, row, col_in_bytes // DTYPE_BYTES)

        def load_a_frag(s, m_step, warp_atom_k_idx):
            row = warp_m_idx + m_step * WMMA_M + ldmatrix_m_idx
            col_in_bytes = (warp_atom_k_idx + ldmatrix_k_vec_idx) * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(row, col_in_bytes, k_blocks16)
            return as_load(s, row, col_in_bytes // DTYPE_BYTES)

        def ldmatrix_compute_tile_streaming(lds_stage, c_frags):
            s = fx.Index(lds_stage)
            c_new = list(c_frags)
            for kk in range_constexpr(WARP_K_STEPS):
                wk = kk * WMMA_K
                b_frags = [
                    load_b_frag(s, ii, wk) for ii in range_constexpr(WARP_N_STEPS)
                ]
                a_frags = [
                    load_a_frag(s, ii, wk) for ii in range_constexpr(WARP_M_STEPS)
                ]
                rocdl.sched_barrier(0)
                for ii in range_constexpr(WARP_M_STEPS):
                    for jj in range_constexpr(WARP_N_STEPS):
                        c_idx = ii * WARP_N_STEPS + jj
                        c_new[c_idx] = mfma(a_frags[ii], b_frags[jj], c_new[c_idx])
            return c_new

        def hot_loop_scheduler():
            for i in range_constexpr(LDG_REG_B_COUNT_AS):
                rocdl.sched_vmem(1)
            for i in range_constexpr(A_LOADS):
                rocdl.sched_vmem(1)
            for ki in range_constexpr(WARP_K_STEPS):
                for i in range_constexpr(WARP_N_STEPS):
                    rocdl.sched_dsrd(1)
                for i in range_constexpr(WARP_M_STEPS):
                    rocdl.sched_dsrd(1)
                for i in range_constexpr(WARP_M_STEPS):
                    rocdl.sched_mfma(WARP_N_STEPS)
            rocdl.sched_barrier(0)

        ks_begin = fx.Int32(0)
        for s in range_constexpr(STAGES - 1):
            ldg_sts_b_async(ks_begin + s * BLOCK_K, s)
            ldg_sts_a_async(ks_begin + s * BLOCK_K, s)
        rocdl.sched_barrier(0)

        init_state = [ks_begin, arith.constant(0, index=True)] + c_frags
        for bki, state in range(
            0, BLOCK_K_LOOPS - (STAGES - 1), 1, init=init_state
        ):
            k_offset = state[0]
            current_stage = fx.Index(state[1])
            c_frags = state[2:]
            next_stage = (current_stage + 1) % STAGES
            write_stage = (current_stage + STAGES - 1) % STAGES
            wait_barrier((STAGES - 2) * LDG_WAIT_COUNT)
            ldg_sts_b_async(k_offset + (STAGES - 1) * BLOCK_K, write_stage)
            ldg_sts_a_async(k_offset + (STAGES - 1) * BLOCK_K, write_stage)
            c_frags_new = ldmatrix_compute_tile_streaming(
                current_stage, c_frags
            )
            k_offset_next = k_offset + fx.Int32(BLOCK_K)
            hot_loop_scheduler()
            results = yield [k_offset_next, next_stage] + c_frags_new
        current_stage = fx.Index(results[1])
        c_frags = results[2:]
        for s in range_constexpr(0, STAGES - 1):
            wait_barrier((STAGES - 2 - s) * LDG_WAIT_COUNT)
            c_frags = ldmatrix_compute_tile_streaming(current_stage, c_frags)
            current_stage = (current_stage + 1) % STAGES

        c_m_vec_idx = w_tid // WMMA_N * WMMA_C_FRAG_VALUES
        c_n_idx = w_tid % WMMA_N
        fx.gpu.barrier()
        for ii in range_constexpr(WARP_M_STEPS):
            for jj in range_constexpr(WARP_N_STEPS):
                cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                lds_m = fx.Int64(warp_m_idx + ii * WMMA_M + c_n_idx)
                lds_n = fx.Int64(warp_n_idx + jj * WMMA_N + c_m_vec_idx)
                fx.ptr_store(cast, c_lds_ptr + (lds_m * C_STRIDE + lds_n))
        fx.gpu.barrier()
        for i in range_constexpr(LDG_REG_C_COUNT):
            global_tid = BLOCK_THREADS * i + tid
            m_local = global_tid // LDG_C_X_THREADS
            n_local = global_tid % LDG_C_X_THREADS * LDG_VEC_SIZE
            m_global = block_m_idx * BLOCK_M + m_local
            ok = m_global < fx.Int32(m)
            if const_expr(C_PARTIAL):
                ok = ok & (fx.Int32(global_tid) < fx.Int32(C_VECS))
            if ok:
                vec = fx.ptr_load(
                    c_lds_ptr + (fx.Int64(m_local) * C_STRIDE + fx.Int64(n_local)),
                    result_type=bf16x8_ty,
                )
                _bstore(
                    vec,
                    c_rsrc,
                    m_global * n + block_n_idx * BLOCK_N + n_local,
                    aux=C_AUX,
                )

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemm_family_hgemm(A, B, C).launch(
            grid=(GRID, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
            value_attrs=None,
        )

    return launch


@functools.cache
def compiled(m, n, k, *cfg):
    return _build_tiled(m, n, k, *cfg)
