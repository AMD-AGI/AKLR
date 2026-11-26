"""FlyDSL bf16 GEMM out = a @ b^T for the fixed n and k below, trans_b and no bias, one fixed-order K sum per output.
A and B tiles move global -> LDS by buffer-load DMA into an XOR-swizzled ring feeding bf16 MFMAs. Small m runs a
one-shot tiled kernel; larger m runs an eight-wave pipelined tile walk, one persistent workgroup per CU."""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl._mlir.dialects import vector as vector_d
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 7168
_K = 512
_LDS_BYTES = 163840  # per CU
_XCDS = 8  # the hardware deals workgroup i to XCD i % _XCDS
_CUS = 256
_AUX_NT = 2  # buffer store cache policy: non-temporal
_AUX_SC1 = 16  # buffer store cache policy: sc1
# Kernel arguments preloaded into SGPRs, so a workgroup starts without a kernarg s_load round trip.
_PRELOAD = 16

# m upper bound -> (kind, *args) for _build_large ("l") or _build_pipe ("p"), whose parameters name the fields.
_CONFIGS = types.MappingProxyType(
    {
        256: ("l", 64, 128, 2, 2, 3, 128),
        512: ("l", 128, 128, 4, 2, 4, 64),
        1024: ("p", 128, 4, 3, _AUX_NT, True, 0),
        2048: ("p", 256, 3, 3, _AUX_SC1, True, 0),
        1 << 30: ("p", 256, 3, 2, _AUX_SC1, False, 120),
    }
)
# m upper bound -> LLVM scheduler options, which FlyDSL takes only as its per-compile llvm_options hint.
_ROW_LLVM = types.MappingProxyType(
    {
        256: (("misched-cluster", False),),
        512: (("amdgpu-sched-strategy", "max-memory-clause"),),
        1024: (("misched-cluster", False),),
    }
)


def _unwrap(value):
    if hasattr(value, "ir_value") and not isinstance(value, ir.Value):
        return value.ir_value()
    depth = 0
    while depth < 10 and not isinstance(value, ir.Value):
        if hasattr(value, "_value"):
            value = value._value
        elif hasattr(value, "value"):
            value = value.value
        else:
            break
        depth += 1
    return value


def _as_i32(v):
    if isinstance(v, int):
        return fx.arith.constant(v)
    v = _unwrap(fx.arith.unwrap(v))
    t = v.type
    if isinstance(t, ir.IntegerType):
        if t.width == 32:
            return v
        if t.width > 32:
            return std_arith.TruncIOp(T.i32, v).result
        return std_arith.ExtSIOp(T.i32, v).result
    return std_arith.IndexCastOp(T.i32, v).result


def _bstore(data, rsrc, elem_off, aux):
    # check variant: the C store deleted; the data goes to an empty side-effect asm (a sink) instead
    from flydsl._mlir.dialects import llvm as _sink_llvm
    _sink_llvm.InlineAsmOp(None, [_unwrap(fx.arith.unwrap(data))], "; c-store sink $0", "v", has_side_effects=True)


def _bstore_deleted(data, rsrc, elem_off, aux):
    data = _unwrap(fx.arith.unwrap(data))
    dt = data.type
    et = dt.element_type if hasattr(dt, "element_type") else dt
    off = std_arith.MulIOp(_as_i32(elem_off), fx.arith.constant(et.width // 8)).result
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, off, fx.arith.constant(0), aux=ir.IntegerAttr.get(T.i32, aux))


def _create_llvm_ptr(value, address_space=0):
    value = _unwrap(value)
    if isinstance(value.type, ir.IndexType):
        value = _unwrap(std_arith.IndexCastOp(T.i64, value).result)
    return llvm.IntToPtrOp(ir.Type.parse(f"!llvm.ptr<{address_space}>"), value).result


def _gep(base_ptr, byte_offset=None, static_byte_offset=0):
    base_ptr = _unwrap(base_ptr)
    if byte_offset is None:
        dyn = []
        raw = [int(static_byte_offset)]
    else:
        off = _unwrap(byte_offset)
        if isinstance(off.type, ir.IndexType):
            off = _unwrap(std_arith.IndexCastOp(T.i64, off).result)
        if static_byte_offset != 0:
            c = std_arith.ConstantOp(off.type, ir.IntegerAttr.get(off.type, int(static_byte_offset))).result
            off = _unwrap(std_arith.AddIOp(off, c).result)
        dyn = [off]
        raw = [-(2**31)]
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, raw, T.i8, None).result


def _ptr_rsrc_t(tensor, num_records_bytes):
    buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=num_records_bytes)
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _slice_key(srow, row_vecs):
    # XOR key of a C-slice row's store vectors. Keying row pairs puts each half-wave ds_write phase
    # (one vector column of a run of rows) on distinct bank slots and keeps the vector reads conflict-free.
    assert row_vecs == 8
    return (srow // 2) % row_vecs


def _swizzle_xor16(row, col_in_bytes, k_blocks16):
    return col_in_bytes ^ ((row % k_blocks16) * 16)


def _perm_rows(l, wmma_n, warp_n):
    # B's LDS rows are filled from permuted rows of each warp_n group, so after an A-first MFMA a lane's
    # fragments over the group's n steps are adjacent output columns: C goes out as whole rows from registers.
    return l - l % warp_n + l % wmma_n * (warp_n // wmma_n) + l % warp_n // wmma_n


def _pack4(frags, v):
    f32x4 = T.vec(len(frags), T.f32)
    elems = [vector_d.ExtractOp(_unwrap(fx.arith.unwrap(f)), [], [v]).result for f in frags]
    return Vector(vector_d.FromElementsOp(f32x4, elems).result).to(fx.BFloat16)


def _build_large(m, TILE_M, TILE_N, BLOCK_M_WARPS, BLOCK_N_WARPS, STAGES, TILE_K):
    n, k = _N, _K
    N_BLOCKS = n // TILE_N
    assert n % TILE_N == 0
    BLOCK_K = TILE_K
    DMA_BYTES = 16
    WARP_SIZE = 64
    DTYPE_BYTES = 2
    WMMA_M = WMMA_N = 16
    WMMA_K = 32
    FRAG = 8
    WMMA_C_FRAG_VALUES = 4
    BLOCK_K_LOOPS = k // BLOCK_K
    assert BLOCK_K_LOOPS * BLOCK_K == k and STAGES <= BLOCK_K_LOOPS
    WARP_K_STEPS = BLOCK_K // WMMA_K
    BLOCK_THREADS = BLOCK_M_WARPS * BLOCK_N_WARPS * WARP_SIZE
    WARP_M_STEPS = TILE_M // BLOCK_M_WARPS // WMMA_M
    WARP_N_STEPS = TILE_N // BLOCK_N_WARPS // WMMA_N
    WARP_M = WARP_M_STEPS * WMMA_M
    WARP_N = WARP_N_STEPS * WMMA_N
    BLOCK_M = BLOCK_M_WARPS * WARP_M
    BLOCK_N = BLOCK_N_WARPS * WARP_N
    BLOCK_K_BYTES = BLOCK_K * DTYPE_BYTES
    AS_ELEMS = STAGES * BLOCK_M * BLOCK_K
    BS_ELEMS = STAGES * BLOCK_N * BLOCK_K
    LDG_ASYNC_VEC_SIZE = DMA_BYTES // DTYPE_BYTES
    LDG_A_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_REG_A_COUNT_AS = BLOCK_M * BLOCK_K // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    LDG_B_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_REG_B_COUNT_AS = BLOCK_N * BLOCK_K // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    LDG_WAIT_COUNT = LDG_REG_B_COUNT_AS + LDG_REG_A_COUNT_AS
    assert LDG_REG_A_COUNT_AS * LDG_ASYNC_VEC_SIZE * BLOCK_THREADS == BLOCK_M * BLOCK_K
    assert LDG_REG_B_COUNT_AS * LDG_ASYNC_VEC_SIZE * BLOCK_THREADS == BLOCK_N * BLOCK_K
    assert (STAGES - 2) * LDG_WAIT_COUNT <= 63  # the vmcnt field's maximum
    assert STAGES * (BLOCK_M + BLOCK_N) * BLOCK_K * DTYPE_BYTES <= _LDS_BYTES
    assert m % BLOCK_M == 0 and WARP_N == 64
    M_BLOCKS = m // BLOCK_M

    LdsArray = fx.Array[fx.BFloat16, AS_ELEMS + BS_ELEMS, 16]

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def gemm_n7168_k512_tiled(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
    ):
        acc_init = arith.constant_vector(0.0, T.vec(WMMA_C_FRAG_VALUES, T.f32))
        a_rsrc = _ptr_rsrc_t(A, m * k * 2)
        b_rsrc = _ptr_rsrc_t(B, n * k * 2)
        c_rsrc = _ptr_rsrc_t(C, m * n * 2)
        lds_base = fx.SharedAllocator().allocate(LdsArray).peek().ptr
        a_lds_ptr = lds_base
        b_lds_ptr = lds_base + AS_ELEMS
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = fx.Int64(fx.ptrtoint(b_lds_ptr))

        def _lds_a3_ptr(base_i64, elem_off):
            off_i64 = arith.index_cast(T.i64, fx.Index(elem_off) * fx.Index(DTYPE_BYTES))
            return _create_llvm_ptr(base_i64 + fx.Int64(off_i64), address_space=3)

        def as_load(stage, row, col, vec_size):
            elem_off = fx.Int64(stage) * (BLOCK_M * BLOCK_K) + fx.Int64(row) * BLOCK_K + fx.Int64(col)
            return fx.ptr_load(
                a_lds_ptr + elem_off,
                result_type=fx.Vector.make_type(vec_size, fx.BFloat16),
            )

        def bs_load(stage, row, col, vec_size):
            elem_off = fx.Int64(stage) * (BLOCK_N * BLOCK_K) + fx.Int64(row) * BLOCK_K + fx.Int64(col)
            return fx.ptr_load(
                b_lds_ptr + elem_off,
                result_type=fx.Vector.make_type(vec_size, fx.BFloat16),
            )

        tid = fx.thread_idx.x
        wid = tid // WARP_SIZE
        w_tid = tid % WARP_SIZE

        pid = fx.block_idx.x
        block_m_idx = pid // N_BLOCKS
        block_n_idx = pid % N_BLOCKS
        ks_begin = fx.Int32(0)

        m_offset = fx.Index(block_m_idx * BLOCK_M)
        n_offset = fx.Index(block_n_idx * BLOCK_N)
        k_blocks16 = fx.Int32(BLOCK_K_BYTES // 16)

        warp_m_idx = wid // BLOCK_N_WARPS * WARP_M
        warp_n_idx = wid % BLOCK_N_WARPS * WARP_N
        ldmatrix_a_m_idx = w_tid % WMMA_M
        ldmatrix_a_k_vec_idx = w_tid // WMMA_M * FRAG
        ldmatrix_b_n_idx = w_tid % WMMA_N
        ldmatrix_b_k_vec_idx = w_tid // WMMA_N * FRAG
        c_frags = [acc_init] * (WARP_M_STEPS * WARP_N_STEPS)

        def mma(a_frag, b_frag, c_frag):
            return rocdl.mfma_f32_16x16x32_bf16(
                T.vec(WMMA_C_FRAG_VALUES, T.f32), [a_frag, b_frag, c_frag, 0, 0, 0]
            )

        def wait_barrier(vmcnt=0):
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier",
                "",
                has_side_effects=True,
            )

        def buffer_load_lds_inline(rsrc, lds_ptr, global_offset):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, global_offset, rsrc],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen sc0 lds",
                "s,v,s",
                has_side_effects=True,
            )

        warp_offset = rocdl.readfirstlane(
            T.i64,
            arith.index_cast(T.i64, fx.Index(wid) * arith.constant(WARP_SIZE * DMA_BYTES, index=True)),
        )

        def ldg_sts_a_async_one(ii, k_offset, write_stage, lds_ptr=None):
            global_tid = BLOCK_THREADS * ii + tid
            m_local_idx = global_tid // LDG_A_X_THREADS_AS
            k_local_idx = global_tid % LDG_A_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
            col_in_bytes = k_local_idx * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(m_local_idx, col_in_bytes, k_blocks16)
            row_idx = m_offset + fx.Index(m_local_idx)
            safe_row_idx = arith.select(
                arith.cmpi(arith.CmpIPredicate.ult, row_idx, fx.Index(m)),
                row_idx,
                fx.Index(0),
            )
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = (safe_row_idx * k + col_idx) * DTYPE_BYTES
            global_offset = arith.index_cast(T.i32, global_offset)
            if const_expr(lds_ptr is None):
                lds_ptr_base = _lds_a3_ptr(a_lds_i64, fx.Index(write_stage) * (BLOCK_M * BLOCK_K))
                lds_ptr = _gep(lds_ptr_base, warp_offset)
            else:
                lds_ptr = _gep(lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES)
            buffer_load_lds_inline(a_rsrc, lds_ptr, global_offset)
            return lds_ptr

        def ldg_sts_a_async(k_offset, lds_stage):
            lds_ptr = None
            for i in range_constexpr(LDG_REG_A_COUNT_AS):
                lds_ptr = ldg_sts_a_async_one(i, k_offset, lds_stage, lds_ptr if i > 0 else None)

        def ldg_sts_b_async_one(ii, k_offset, write_stage, lds_ptr=None):
            global_tid = BLOCK_THREADS * ii + tid
            n_local_idx = global_tid // LDG_B_X_THREADS_AS
            k_local_idx = global_tid % LDG_B_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
            col_in_bytes = k_local_idx * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(n_local_idx, col_in_bytes, k_blocks16)
            row_idx = n_offset + fx.Index(_perm_rows(n_local_idx, WMMA_N, WARP_N))
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = (row_idx * k + col_idx) * DTYPE_BYTES
            global_offset = arith.index_cast(T.i32, global_offset)
            if const_expr(lds_ptr is None):
                lds_ptr_base = _lds_a3_ptr(b_lds_i64, fx.Index(write_stage) * (BLOCK_N * BLOCK_K))
                lds_ptr = _gep(lds_ptr_base, warp_offset)
            else:
                lds_ptr = _gep(lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES)
            buffer_load_lds_inline(b_rsrc, lds_ptr, global_offset)
            return lds_ptr

        def ldg_sts_b_async(k_offset, lds_stage):
            lds_ptr = None
            for i in range_constexpr(LDG_REG_B_COUNT_AS):
                lds_ptr = ldg_sts_b_async_one(i, k_offset, lds_stage, lds_ptr if i > 0 else None)

        def load_b_frag(s, n_step, warp_atom_k_idx):
            row = warp_n_idx + n_step * WMMA_N + ldmatrix_b_n_idx
            col_in_bytes = (warp_atom_k_idx + ldmatrix_b_k_vec_idx) * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(row, col_in_bytes, k_blocks16)
            return bs_load(s, row, col_in_bytes // DTYPE_BYTES, FRAG)

        def load_a_frag(s, m_step, warp_atom_k_idx):
            row = warp_m_idx + m_step * WMMA_M + ldmatrix_a_m_idx
            col_in_bytes = (warp_atom_k_idx + ldmatrix_a_k_vec_idx) * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(row, col_in_bytes, k_blocks16)
            return as_load(s, row, col_in_bytes // DTYPE_BYTES, FRAG)

        def ldmatrix_compute_tile_streaming(lds_stage, c_frags):
            # Step kk+1's LDS fragments are read before step kk's MFMAs issue.
            s = fx.Index(lds_stage)
            c_new = list(c_frags)
            nb = [load_b_frag(s, ii, 0) for ii in range_constexpr(WARP_N_STEPS)]
            na = [load_a_frag(s, ii, 0) for ii in range_constexpr(WARP_M_STEPS)]
            for kk in range_constexpr(WARP_K_STEPS):
                wk = kk * WMMA_K
                b_frags, a_frags = nb, na
                if const_expr(kk + 1 < WARP_K_STEPS):
                    nb = [load_b_frag(s, ii, wk + WMMA_K) for ii in range_constexpr(WARP_N_STEPS)]
                    na = [load_a_frag(s, ii, wk + WMMA_K) for ii in range_constexpr(WARP_M_STEPS)]
                rocdl.sched_barrier(0)
                for ii in range_constexpr(WARP_M_STEPS):
                    for jj in range_constexpr(WARP_N_STEPS):
                        c_idx = ii * WARP_N_STEPS + jj
                        c_new[c_idx] = mma(a_frags[ii], b_frags[jj], c_new[c_idx])
            return c_new

        for s in range_constexpr(STAGES - 1):
            ldg_sts_b_async(ks_begin + s * BLOCK_K, s)
            ldg_sts_a_async(ks_begin + s * BLOCK_K, s)
        rocdl.sched_barrier(0)

        def hot_loop_scheduler():
            for i in range_constexpr(LDG_REG_B_COUNT_AS):
                rocdl.sched_vmem(1)
            for i in range_constexpr(LDG_REG_A_COUNT_AS):
                rocdl.sched_vmem(1)
            for ki in range_constexpr(WARP_K_STEPS):
                for i in range_constexpr(WARP_N_STEPS):
                    rocdl.sched_dsrd(1)
                for i in range_constexpr(WARP_M_STEPS):
                    rocdl.sched_dsrd(1)
                for i in range_constexpr(WARP_M_STEPS):
                    rocdl.sched_mfma(WARP_N_STEPS)
            rocdl.sched_barrier(0)

        init_state = [ks_begin, arith.constant(0, index=True)] + c_frags
        for bki, state in range(0, BLOCK_K_LOOPS - (STAGES - 1), 1, init=init_state):
            k_offset = state[0]
            current_stage = fx.Index(state[1])
            c_frags = state[2:]
            next_stage = (current_stage + 1) % STAGES
            write_stage = (current_stage + STAGES - 1) % STAGES
            wait_barrier((STAGES - 2) * LDG_WAIT_COUNT)
            ldg_sts_b_async(k_offset + (STAGES - 1) * BLOCK_K, write_stage)
            ldg_sts_a_async(k_offset + (STAGES - 1) * BLOCK_K, write_stage)
            c_frags_new = ldmatrix_compute_tile_streaming(current_stage, c_frags)
            k_offset_next = k_offset + fx.Int32(BLOCK_K)
            hot_loop_scheduler()
            results = yield [k_offset_next, next_stage] + c_frags_new

        def store_c_rows(c_frags, ii):
            w_row = w_tid % WMMA_N
            w_quad = w_tid // WMMA_N
            col = n_offset + fx.Index(warp_n_idx + w_row * WARP_N_STEPS)
            for v in range_constexpr(WMMA_C_FRAG_VALUES):
                m_global = m_offset + fx.Index(warp_m_idx + ii * WMMA_M + w_quad * WMMA_C_FRAG_VALUES + v)
                _bstore(
                    _pack4(c_frags[ii * WARP_N_STEPS : (ii + 1) * WARP_N_STEPS], v),
                    c_rsrc,
                    m_global * n + col,
                    _AUX_SC1,
                )

        def tail_sliced(lds_stage, c_frags):
            # Last K block one m step at a time, its C stores under the next step's MFMAs; K order is kept.
            s = fx.Index(lds_stage)
            c_new = list(c_frags)
            bh = [
                [load_b_frag(s, jj, kk * WMMA_K) for jj in range_constexpr(WARP_N_STEPS)]
                for kk in range_constexpr(WARP_K_STEPS)
            ]

            def a_step(ii):
                return [load_a_frag(s, ii, kk * WMMA_K) for kk in range_constexpr(WARP_K_STEPS)]

            a_next = a_step(0)
            for ii in range_constexpr(WARP_M_STEPS):
                a_cur = a_next
                for jj in range_constexpr(WARP_N_STEPS):
                    c_idx = ii * WARP_N_STEPS + jj
                    for kk in range_constexpr(WARP_K_STEPS):
                        c_new[c_idx] = mma(a_cur[kk], bh[kk][jj], c_new[c_idx])
                if const_expr(ii > 0):
                    store_c_rows(c_new, ii - 1)
                if const_expr(ii + 1 < WARP_M_STEPS):
                    a_next = a_step(ii + 1)
                rocdl.sched_barrier(0)
            store_c_rows(c_new, WARP_M_STEPS - 1)

        current_stage = fx.Index(results[1])
        c_frags = results[2:]
        for s in range_constexpr(STAGES - 2):
            wait_barrier((STAGES - 2 - s) * LDG_WAIT_COUNT)
            c_frags = ldmatrix_compute_tile_streaming(current_stage, c_frags)
            current_stage = (current_stage + 1) % STAGES
        wait_barrier()
        tail_sliced(current_stage, c_frags)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemm_n7168_k512_tiled(A, B, C).launch(
            grid=(M_BLOCKS * N_BLOCKS, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch


# Eight-wave software-pipelined tile: the next K block's DMAs interleave with this block's MFMA clusters.


def _build_pipe(m, TILE_M, GROUP_M, B_STAGES, C_AUX, C_DIRECT, DELAY):
    n, k = _N, _K
    WARP_SIZE = 64
    DTYPE_BYTES = 2
    LDG_VEC_SIZE = 8
    DMA_BYTES = 16
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 32
    WMMA_FRAG_VALUES = 8
    WMMA_C_FRAG_VALUES = 4
    BLOCK_M_WARPS = 2
    BLOCK_N_WARPS = 4
    BLOCK_N = 256
    BLOCK_K = 64
    STAGES = 2
    BLOCK_K_LOOPS = k // BLOCK_K
    assert k % BLOCK_K == 0 and BLOCK_K_LOOPS >= STAGES
    WARP_K_STEPS = BLOCK_K // WMMA_K
    BLOCK_THREADS = BLOCK_M_WARPS * BLOCK_N_WARPS * WARP_SIZE
    WARP_M_STEPS = TILE_M // BLOCK_M_WARPS // WMMA_M
    WARP_N_STEPS = BLOCK_N // BLOCK_N_WARPS // WMMA_N
    WARP_M = WARP_M_STEPS * WMMA_M
    WARP_N = WARP_N_STEPS * WMMA_N
    BLOCK_M = BLOCK_M_WARPS * WARP_M
    assert BLOCK_M == TILE_M and n % BLOCK_N == 0 and GROUP_M > 0
    assert not C_DIRECT or m % BLOCK_M == 0
    N_BLOCKS = n // BLOCK_N
    M_BLOCKS = (m + BLOCK_M - 1) // BLOCK_M
    BLOCK_K_BYTES = BLOCK_K * DTYPE_BYTES
    AS_ELEMS = STAGES * BLOCK_M * BLOCK_K
    B3 = B_STAGES == 3
    BS_ELEMS = B_STAGES * BLOCK_N * BLOCK_K
    TILES = M_BLOCKS * N_BLOCKS
    GRID = min(_CUS, TILES)
    # One workgroup per CU walks tiles _CUS apart, loading the next tile's first K stage as this one drains.
    PERSIST_EVEN = TILES % _CUS == 0
    PERSIST_TPW = TILES // _CUS
    SLICE_ELEMS = WMMA_M * WARP_N
    ROW_VECS = WARP_N // LDG_VEC_SIZE
    PASS_ROWS = WARP_SIZE // ROW_VECS
    assert WMMA_M % PASS_ROWS == 0
    # B's third stage has no next tile to prefetch, so every workgroup takes a single tile.
    assert not B3 or TILES <= _CUS
    LDS_ELEMS = AS_ELEMS + BS_ELEMS
    if not C_DIRECT:
        LDS_ELEMS += BLOCK_M_WARPS * BLOCK_N_WARPS * SLICE_ELEMS
    LDG_ASYNC_VEC_SIZE = DMA_BYTES // DTYPE_BYTES
    LDG_A_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_B_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_REG_B_COUNT_AS = BLOCK_N * BLOCK_K // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    assert LDG_REG_B_COUNT_AS == 4  # two VMEM slots of two B loads each
    A_LOADS = BLOCK_M * BLOCK_K // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    assert BLOCK_M * BLOCK_K % (LDG_ASYNC_VEC_SIZE * BLOCK_THREADS) == 0
    assert A_LOADS >= 1
    A_SLOT1 = (A_LOADS + 1) // 2
    LdsArr = fx.Array[fx.BFloat16, LDS_ELEMS, 16]
    DELAY_ASM = "\n\t".join([f"s_sleep {min(127, DELAY - i)}" for i in range(0, DELAY, 127)])
    VALUE_ATTRS = {
        "rocdl.flat_work_group_size": f"{BLOCK_THREADS},{BLOCK_THREADS}",
        "rocdl.waves_per_eu": 2,
    }

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def gemm_n7168_k512_pipe(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        acc_init = arith.constant_vector(0.0, T.vec(WMMA_C_FRAG_VALUES, T.f32))
        bf16x8_ty = fx.Vector.make_type(LDG_VEC_SIZE, fx.BFloat16)
        a_rsrc = _ptr_rsrc_t(A, m * k * DTYPE_BYTES)
        b_rsrc = _ptr_rsrc_t(B, n * k * DTYPE_BYTES)
        c_rsrc = _ptr_rsrc_t(C, m * n * DTYPE_BYTES)
        lds_base = fx.SharedAllocator().allocate(LdsArr).peek().ptr
        a_lds_ptr = lds_base
        b_lds_ptr = lds_base + AS_ELEMS
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = a_lds_i64 + fx.Int64(AS_ELEMS * DTYPE_BYTES)

        def as_load(stage, row, col):
            elem_off = fx.Int64(stage) * (BLOCK_M * BLOCK_K) + fx.Int64(row) * BLOCK_K + fx.Int64(col)
            return fx.ptr_load(a_lds_ptr + elem_off, result_type=bf16x8_ty)

        def bs_load(stage, row, col):
            elem_off = fx.Int64(stage) * (BLOCK_N * BLOCK_K) + fx.Int64(row) * BLOCK_K + fx.Int64(col)
            return fx.ptr_load(b_lds_ptr + elem_off, result_type=bf16x8_ty)

        tid = fx.thread_idx.x
        wid = tid // WARP_SIZE
        w_tid = tid % WARP_SIZE
        pid = fx.block_idx.x

        def tile_coords(tile):
            # Workgroups go round-robin to the XCDs; give each XCD a contiguous run of tiles,
            # walked in GROUP_M-row groups, so the tiles that share an XCD's L2 share A and B.
            T_XCD = TILES // _XCDS
            xcd_tile = (tile % _XCDS) * T_XCD + tile // _XCDS
            if const_expr(TILES % _XCDS):
                xcd_tile = (tile < fx.Int32(T_XCD * _XCDS)).select(xcd_tile, tile)
            group_tiles = GROUP_M * N_BLOCKS
            first_m = xcd_tile // group_tiles * GROUP_M
            in_group = xcd_tile % group_tiles
            gsz = fx.min(fx.Int32(M_BLOCKS) - first_m, fx.Int32(GROUP_M))
            return first_m + in_group % gsz, in_group // gsz

        block_m_idx, block_n_idx = tile_coords(pid)
        m_offset = fx.Index(block_m_idx * BLOCK_M)
        n_offset = fx.Index(block_n_idx * BLOCK_N)
        k_blocks16 = fx.Int32(BLOCK_K_BYTES // 16)
        warp_m_idx = wid // BLOCK_N_WARPS * WARP_M
        warp_n_idx = wid % BLOCK_N_WARPS * WARP_N
        ldmatrix_m_idx = w_tid % WMMA_M
        ldmatrix_k_vec_idx = w_tid // WMMA_M * WMMA_FRAG_VALUES
        c_frags = [acc_init] * (WARP_M_STEPS * WARP_N_STEPS)

        def mfma(a_frag, b_frag, c_frag):
            # Staged C swaps the operands so a lane holds consecutive n of one m row.
            if const_expr(C_DIRECT):
                return rocdl.mfma_f32_16x16x32_bf16(
                    T.vec(WMMA_C_FRAG_VALUES, T.f32), [a_frag, b_frag, c_frag, 0, 0, 0]
                )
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

        def buffer_load_lds_inline(rsrc, lds_ptr, global_offset):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, global_offset, rsrc],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen sc0 lds",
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
            # Rows past m read zero (outside the buffer bound) and feed only output rows never stored.
            row_idx = mo + fx.Index(m_local_idx)
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = (row_idx * k + col_idx) * DTYPE_BYTES
            global_offset = arith.index_cast(T.i32, global_offset)
            if const_expr(lds_ptr is None):
                stage_off = arith.index_cast(T.i64, fx.Index(write_stage) * (BLOCK_M * BLOCK_K * DTYPE_BYTES))
                lds_ptr = _gep(
                    _create_llvm_ptr(a_lds_i64 + fx.Int64(stage_off), address_space=3),
                    warp_offset,
                    static_byte_offset=ii * BLOCK_THREADS * DMA_BYTES,
                )
            else:
                lds_ptr = _gep(lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES)
            buffer_load_lds_inline(a_rsrc, lds_ptr, global_offset)
            return lds_ptr

        def ldg_sts_a_async(k_offset, lds_stage, mo=None):
            lds_ptr = None
            for i in range_constexpr(A_LOADS):
                lds_ptr = ldg_sts_a_async_one(i, k_offset, lds_stage, lds_ptr, mo)

        def ldg_sts_b_async_one(ii, k_offset, write_stage, lds_ptr=None, no=None, live=None):
            if const_expr(no is None):
                no = n_offset
            global_tid = BLOCK_THREADS * ii + tid
            n_local_idx = global_tid // LDG_B_X_THREADS_AS
            k_local_idx = global_tid % LDG_B_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
            col_in_bytes = k_local_idx * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(n_local_idx, col_in_bytes, k_blocks16)
            if const_expr(C_DIRECT):
                ROWS_PER_LOAD = BLOCK_THREADS // LDG_B_X_THREADS_AS
                assert ROWS_PER_LOAD % WARP_N == 0
                row_idx = no + fx.Index(
                    _perm_rows(tid // LDG_B_X_THREADS_AS, WMMA_N, WARP_N) + ii * ROWS_PER_LOAD
                )
            else:
                row_idx = no + fx.Index(n_local_idx)
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = (row_idx * k + col_idx) * DTYPE_BYTES
            global_offset = arith.index_cast(T.i32, global_offset)
            if const_expr(live is not None):
                # Past K: an offset at the buffer bound reads zero without memory traffic.
                global_offset = arith.select(live, global_offset, fx.Int32(n * k * DTYPE_BYTES))
            if const_expr(lds_ptr is None):
                stage_off = arith.index_cast(T.i64, fx.Index(write_stage) * (BLOCK_N * BLOCK_K * DTYPE_BYTES))
                lds_ptr = _gep(
                    _create_llvm_ptr(b_lds_i64 + fx.Int64(stage_off), address_space=3),
                    warp_offset,
                )
            else:
                lds_ptr = _gep(lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES)
            buffer_load_lds_inline(b_rsrc, lds_ptr, global_offset)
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

        M_LO = (WARP_M_STEPS + 1) // 2
        M_HI = WARP_M_STEPS - M_LO
        N_HALF = WARP_N_STEPS // 2

        def async_copy_ldmatrix_compute_tile_streaming(
            lds_stage, c_frags, k_offset_next_tile, write_stage, mo, no, b3=None
        ):
            # Each operand read is issued one MFMA cluster before its first use: b1 ahead of C1,
            # a1 ahead of C2, and the next K step's b0/a0 ahead of C4.
            s = fx.Index(lds_stage)
            sb = s
            if const_expr(b3 is not None):
                # Three-deep B: (read stage, write stage, k offset, live); A goes first so the
                # last LDG_REG_B_COUNT_AS loads in flight are always B.
                sb, wb, kb, live = b3
            c_new = list(c_frags)
            pre = None

            def vmem_slot(j):
                # Slot j of the first K step's VMEM schedule.
                if const_expr(b3 is None):
                    if const_expr(j == 0 or j == 2):
                        for bi in range_constexpr(j, j + 2):
                            lp = ldg_sts_b_async_one(bi, k_offset_next_tile, write_stage, ptrs[1], no)
                            ptrs[1] = lp
                    else:
                        lo, hi = (0, A_SLOT1) if j == 1 else (A_SLOT1, A_LOADS)
                        for ai in range_constexpr(lo, hi):
                            ptrs[0] = ldg_sts_a_async_one(ai, k_offset_next_tile, write_stage, ptrs[0], mo)
                else:
                    if const_expr(j < 2):
                        lo, hi = (0, A_SLOT1) if j == 0 else (A_SLOT1, A_LOADS)
                        for ai in range_constexpr(lo, hi):
                            ptrs[0] = ldg_sts_a_async_one(ai, k_offset_next_tile, write_stage, ptrs[0], mo)
                    else:
                        for bi in range_constexpr(2 * (j - 2), 2 * (j - 2) + 2):
                            ptrs[1] = ldg_sts_b_async_one(bi, kb, wb, ptrs[1], no, live)

            ptrs = [None, None]
            for kk in range_constexpr(WARP_K_STEPS):
                wk = kk * WMMA_K
                if const_expr(kk == 0):
                    vmem_slot(0)
                if const_expr(pre is None):
                    b0 = [load_b_frag(sb, ni, wk) for ni in range_constexpr(N_HALF)]
                    a0 = [load_a_frag(s, mi, wk) for mi in range_constexpr(M_LO)]
                else:
                    b0, a0 = pre
                    pre = None
                b1 = [load_b_frag(sb, N_HALF + ni, wk) for ni in range_constexpr(N_HALF)]
                if const_expr(kk == 0):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_LO):
                    for ni in range_constexpr(N_HALF):
                        c_idx = mi * WARP_N_STEPS + ni
                        c_new[c_idx] = mfma(a0[mi], b0[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
                    vmem_slot(1)
                a1 = [load_a_frag(s, M_LO + mi, wk) for mi in range_constexpr(M_HI)]
                if const_expr(kk == 0):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_LO):
                    for ni in range_constexpr(N_HALF):
                        c_idx = mi * WARP_N_STEPS + N_HALF + ni
                        c_new[c_idx] = mfma(a0[mi], b1[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
                    vmem_slot(2)
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_HI):
                    for ni in range_constexpr(N_HALF):
                        c_idx = (M_LO + mi) * WARP_N_STEPS + ni
                        c_new[c_idx] = mfma(a1[mi], b0[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
                    vmem_slot(3)
                if const_expr(kk + 1 < WARP_K_STEPS):
                    wk2 = (kk + 1) * WMMA_K
                    pre = (
                        [load_b_frag(sb, ni, wk2) for ni in range_constexpr(N_HALF)],
                        [load_a_frag(s, mi, wk2) for mi in range_constexpr(M_LO)],
                    )
                if const_expr(kk == 0):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_HI):
                    for ni in range_constexpr(N_HALF):
                        c_idx = (M_LO + mi) * WARP_N_STEPS + N_HALF + ni
                        c_new[c_idx] = mfma(a1[mi], b1[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
            return c_new

        def hot_loop_scheduler():
            for ki in range_constexpr(WARP_K_STEPS):
                if const_expr(ki == 0):
                    rocdl.sched_vmem(2)
                    rocdl.sched_dsrd(N_HALF + M_LO)
                rocdl.sched_dsrd(N_HALF)
                rocdl.sched_mfma(M_LO * N_HALF)
                if const_expr(ki == 0):
                    rocdl.sched_vmem(A_SLOT1)
                rocdl.sched_dsrd(M_HI)
                rocdl.sched_mfma(M_LO * N_HALF)
                if const_expr(ki == 0):
                    rocdl.sched_vmem(2)
                rocdl.sched_mfma(M_HI * N_HALF)
                if const_expr(ki == 0):
                    rocdl.sched_vmem(A_LOADS - A_SLOT1)
                if const_expr(ki + 1 < WARP_K_STEPS):
                    rocdl.sched_dsrd(N_HALF + M_LO)
                rocdl.sched_mfma(M_HI * N_HALF)
            rocdl.sched_barrier(0)

        def store_c_rows(c_frags, bm, bn, ii):
            w_row = w_tid % WMMA_N
            w_quad = w_tid // WMMA_N
            if const_expr(C_DIRECT):
                col = bn * BLOCK_N + warp_n_idx + w_row * WARP_N_STEPS
                for v in range_constexpr(WMMA_C_FRAG_VALUES):
                    m_global = bm * BLOCK_M + warp_m_idx + ii * WMMA_M + w_quad * WMMA_C_FRAG_VALUES + v
                    _bstore(
                        _pack4(c_frags[ii * WARP_N_STEPS : (ii + 1) * WARP_N_STEPS], v),
                        c_rsrc,
                        m_global * n + col,
                        C_AUX,
                    )
                return
            # The m step's fragments go to the wave's slice and come back as whole row vectors for
            # the store; vectors are XOR-swizzled by row against bank conflicts.
            slice_base = fx.Int64(AS_ELEMS + BS_ELEMS) + fx.Int64(wid) * SLICE_ELEMS
            r_row_lo = w_tid // ROW_VECS
            r_vec = w_tid % ROW_VECS
            row_base = bm * BLOCK_M + warp_m_idx
            col = bn * BLOCK_N + warp_n_idx + r_vec * LDG_VEC_SIZE
            quads = LDG_VEC_SIZE // WMMA_C_FRAG_VALUES
            for jj in range_constexpr(WARP_N_STEPS):
                cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                vec_i = jj * (WMMA_N // LDG_VEC_SIZE) + w_quad // quads
                e = (
                    w_row * WARP_N
                    + (vec_i ^ _slice_key(w_row, ROW_VECS)) * LDG_VEC_SIZE
                    + (w_quad % quads) * WMMA_C_FRAG_VALUES
                )
                fx.ptr_store(cast, lds_base + (slice_base + fx.Int64(e)))
            for q in range_constexpr(WMMA_M // PASS_ROWS):
                srow = q * PASS_ROWS + r_row_lo
                e = srow * WARP_N + (r_vec ^ _slice_key(srow, ROW_VECS)) * LDG_VEC_SIZE
                vec = fx.ptr_load(lds_base + (slice_base + fx.Int64(e)), result_type=bf16x8_ty)
                m_global = row_base + ii * WMMA_M + srow
                if const_expr(m % BLOCK_M == 0):
                    _bstore(vec, c_rsrc, m_global * n + col, C_AUX)
                else:
                    if m_global < fx.Int32(m):
                        _bstore(vec, c_rsrc, m_global * n + col, C_AUX)

        def tail_sliced(lds_stage, c_frags, bm, bn, b_stage=None):
            # Last K block one m step at a time, its C stores under the next step's MFMAs; K order is kept.
            s = fx.Index(lds_stage)
            sb = s if b_stage is None else fx.Index(b_stage)
            c_new = list(c_frags)
            bh = [
                [load_b_frag(sb, nj, kk * WMMA_K) for nj in range_constexpr(WARP_N_STEPS)]
                for kk in range_constexpr(WARP_K_STEPS)
            ]

            def a_step(ii):
                return [load_a_frag(s, ii, kk * WMMA_K) for kk in range_constexpr(WARP_K_STEPS)]

            a_next = a_step(0)
            for ii in range_constexpr(WARP_M_STEPS):
                a_cur = a_next
                for jj in range_constexpr(WARP_N_STEPS):
                    c_idx = ii * WARP_N_STEPS + jj
                    for kk in range_constexpr(WARP_K_STEPS):
                        c_new[c_idx] = mfma(a_cur[kk], bh[kk][jj], c_new[c_idx])
                if const_expr(ii > 0):
                    store_c_rows(c_new, bm, bn, ii - 1)
                if const_expr(ii + 1 < WARP_M_STEPS):
                    # The next step's A fragments are read after this step's stores issue.
                    a_next = a_step(ii + 1)
                rocdl.sched_barrier(0)
            store_c_rows(c_new, bm, bn, WARP_M_STEPS - 1)

        if const_expr(DELAY > 0 and not PERSIST_EVEN and TILES > _CUS):
            # Workgroups that walk one tile fewer start DELAY s_sleep units late, so their C stores
            # land mid-way through the others' second tile instead of in the first-round burst.
            if pid >= fx.Int32(TILES % _CUS):
                llvm.InlineAsmOp(None, [], DELAY_ASM, "", has_side_effects=True)
        ldg_sts_b_async(fx.Int32(0), 0)
        ldg_sts_a_async(fx.Int32(0), 0)
        if const_expr(B3):
            ldg_sts_b_async(fx.Int32(BLOCK_K), 1)
        rocdl.sched_barrier(0)
        SINGLE = TILES <= _CUS
        if const_expr(SINGLE):
            n_walk = 1
        elif const_expr(PERSIST_EVEN):
            n_walk = PERSIST_TPW
        else:
            n_walk = (fx.Int32(TILES + _CUS - 1) - pid) // _CUS
        for t in range(n_walk):
            tile = pid + t * _CUS
            bm, bn = tile_coords(tile)
            if const_expr(not SINGLE):
                if const_expr(PERSIST_EVEN):
                    tile_next = (t + 1 < PERSIST_TPW).select(tile + _CUS, tile)
                else:
                    tile_next = (tile + _CUS < fx.Int32(TILES)).select(tile + _CUS, tile)
                bm2, bn2 = tile_coords(tile_next)
            mo = fx.Index(bm * BLOCK_M)
            no = fx.Index(bn * BLOCK_N)
            if const_expr(B3):
                i0 = arith.constant(0, index=True)
                init_b = [fx.Int32(0), i0, arith.constant(0, index=True)] + c_frags
                for bki, state in range(0, BLOCK_K_LOOPS - 1, 1, init=init_b):
                    k_offset = state[0]
                    sa = fx.Index(state[1])
                    sbv = fx.Index(state[2])
                    cf = state[3:]
                    na = (sa + 1) % STAGES
                    nb = (sbv + 1) % B_STAGES
                    wb = (sbv + 2) % B_STAGES
                    kb = k_offset + 2 * BLOCK_K
                    live = kb < fx.Int32(k)
                    # A(i) and B(i) have landed when only B(i+1)'s loads remain.
                    wait_barrier(LDG_REG_B_COUNT_AS)
                    cf_new = async_copy_ldmatrix_compute_tile_streaming(
                        sa, cf, k_offset + BLOCK_K, na, mo, no, (sbv, wb, kb, live)
                    )
                    hot_loop_scheduler()
                    results = yield [k_offset + fx.Int32(BLOCK_K), na, nb] + cf_new
                cur_a = fx.Index(results[1])
                cur_b = fx.Index(results[2])
                cf = results[3:]
                # B(K) still lands in a stage nobody reads.
                wait_barrier(LDG_REG_B_COUNT_AS)
                tail_sliced(cur_a, cf, bm, bn, cur_b)
            else:
                init_p = [fx.Int32(0), arith.constant(0, index=True)] + c_frags
                for bki, state in range(0, BLOCK_K_LOOPS - 1, 1, init=init_p):
                    k_offset = state[0]
                    current_stage = fx.Index(state[1])
                    cf = state[2:]
                    next_stage = (current_stage + 1) % STAGES
                    wait_barrier(0)
                    cf_new = async_copy_ldmatrix_compute_tile_streaming(
                        current_stage, cf, k_offset + BLOCK_K, next_stage, mo, no
                    )
                    hot_loop_scheduler()
                    results = yield [k_offset + fx.Int32(BLOCK_K), next_stage] + cf_new
                cur = fx.Index(results[1])
                cf = results[2:]
                wait_barrier(0)
                if const_expr(not SINGLE):
                    # Every wave is past its reads of stage 0: start the next tile's first stage.
                    ldg_sts_b_async(fx.Int32(0), 0, fx.Index(bn2 * BLOCK_N))
                    ldg_sts_a_async(fx.Int32(0), 0, fx.Index(bm2 * BLOCK_M))
                tail_sliced(cur, cf, bm, bn)
        llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "", has_side_effects=True)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemm_n7168_k512_pipe(A, B, C).launch(
            grid=(GRID, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
            value_attrs=VALUE_ATTRS,
        )

    return launch


@functools.cache
def _launcher(m):
    bound = min(b for b in _CONFIGS if m <= b)
    kind, *args = _CONFIGS[bound]
    launch = (_build_pipe if kind == "p" else _build_large)(m, *args)
    opts = {"amdgpu-kernarg-preload-count": _PRELOAD, **dict(_ROW_LLVM.get(bound, ()))}
    launch.compile_hints = {"llvm_options": opts}
    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("gemm_n7168_k512 expects trans_b=True and no bias")
    launch = _launcher(a.shape[0])
    stream = fx.Stream(torch.cuda.current_stream(a.device))
    # Static layouts pass each tensor as a bare pointer, which the kernarg preload can carry.
    launch(*(flyc.from_torch_tensor(t) for t in (a, b, out)), stream=stream)
