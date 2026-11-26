"""FlyDSL bf16 GEMM out = a @ b^T: aiter's async-LDS FlyDSL HGEMM at split-K 1, so every output
element is summed in one fixed order. The tile, K depth, stages and warp layout are chosen per m.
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
from flydsl._mlir.dialects import vector as _vector

_N = 7168
_K = 1536
_XCDS = 8
_CUS = 256
_AUX_NT = 2  # buffer store cache policy: non-temporal

# m upper bound -> _build_tiled's arguments after m, whose parameters name the fields. Tiles
# are sized so the grid fills whole rounds of workgroups without a mostly idle last one.
_CONFIGS = types.MappingProxyType(
    {
        8: (16, 32, 128, 6, 1, 2, 0, True),
        12: (16, 32, 128, 6, 1, 2, 0, False),
        16: (16, 32, 128, 6, 1, 2, 0, False),
        24: (32, 32, 128, 4, 1, 2, 0, True),
        32: (32, 32, 128, 4, 1, 2, 0, True),
        48: (48, 32, 128, 4, 1, 2, 0, True),
        60: (64, 32, 128, 4, 2, 2, 0, True),
        64: (64, 32, 128, 4, 2, 2, 0, True),
        80: (48, 64, 128, 4, 1, 4, 0, True),
        96: (64, 64, 128, 4, 2, 4),
        128: (64, 64, 128, 4, 2, 4, 0, True),
        1024: (128, 128, 64, 2, 2, 2),
        2731: (160, 256, 64, 3, 2, 4, 7, False, _AUX_NT),
        4096: (160, 256, 64, 3, 2, 4, 6, False, _AUX_NT, False, True),
        12288: (256, 256, 64, 2, 2, 4, 3, False, _AUX_NT, True),
        1 << 30: (256, 256, 64, 2, 2, 4, 6, False, _AUX_NT, True),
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


# m upper bound -> (row multiple, tail config): the bucket's tile runs over the largest multiple of
# the row count and the remaining rows run as a second launch on a smaller tile, so the big tile's
# mostly idle last round of workgroups is not paid for.
_TAIL_SPLITS = types.MappingProxyType({12288: (256, (96, 64, 128, 3, 2, 4, 0, False))})


@functools.cache
def _launcher(shape):
    m = shape[0]
    bound = min(bound for bound in _CONFIGS if m <= bound)
    cfg = _CONFIGS[bound]
    split = _TAIL_SPLITS.get(bound)
    if split is None or m <= split[0] or m % split[0] == 0:
        return _build_tiled(m, *cfg)
    main = m // split[0] * split[0]
    head = _build_tiled(main, *cfg)
    tail = _build_tiled(m - main, *split[1])

    def launch(a, b, out, stream):
        head(a, b, out, stream=stream)
        tail(a[main:], b, out[main:], stream=stream)

    return launch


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
    TILE_M,
    TILE_N,
    TILE_K,
    STAGES,
    BLOCK_M_WARPS,
    BLOCK_N_WARPS,
    GROUP_M=0,
    B_NT=False,
    C_AUX=0,
    PERSIST=False,
    A_DEDUP=False,
):
    n, k = _N, _K
    # B is streamed once per M block; a non-temporal load keeps it from displacing reused A lines.
    B_BITS = "sc0 nt" if B_NT else "sc0"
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
    GRID = min(_CUS, TILES) if PERSIST else TILES
    if PERSIST:
        # One workgroup per CU walks tiles _CUS apart, loading the next tile's first K stage while
        # the current one drains; each wave stages C through its own LDS slice past the ring.
        assert STAGES == 2 and GROUP_M > 0
        PERSIST_EVEN = TILES % _CUS == 0
        PERSIST_TPW = TILES // _CUS
        SLICE_M_STEPS = 2
        SLICE_ROWS = SLICE_M_STEPS * WMMA_M
        SLICE_ELEMS = SLICE_ROWS * WARP_N
        ROW_VECS = WARP_N // LDG_VEC_SIZE
        PASS_ROWS = WARP_SIZE // ROW_VECS
        assert WARP_M_STEPS % SLICE_M_STEPS == 0 and SLICE_ROWS % PASS_ROWS == 0
        LDS_ELEMS = AS_ELEMS + BS_ELEMS + BLOCK_M_WARPS * BLOCK_N_WARPS * SLICE_ELEMS
    LDG_ASYNC_VEC_SIZE = DMA_BYTES // DTYPE_BYTES
    LDG_A_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_B_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_REG_B_COUNT_AS = BLOCK_N * BLOCK_K // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    USE_8WAVE_PIPE = (
        BLOCK_M in (128, 160, 192, 256)
        and BLOCK_N == 256
        and BLOCK_K == 64
        and STAGES in (2, 3)
        and LDG_REG_B_COUNT_AS == 4
        and BLOCK_M_WARPS == 2
        and BLOCK_N_WARPS == 4
    )
    # A stage's DMA chunks of A may end in a half round of threads; that tail is loaded by every
    # wave, the upper half of the waves duplicating the lower half into the same LDS bytes.
    A_CHUNKS = BLOCK_M * BLOCK_K // LDG_ASYNC_VEC_SIZE
    A_FULL = A_CHUNKS // BLOCK_THREADS
    A_TAIL = A_CHUNKS % BLOCK_THREADS
    assert A_TAIL == 0 or (USE_8WAVE_PIPE and A_TAIL * 2 == BLOCK_THREADS)
    A_LOADS = A_FULL + (1 if A_TAIL else 0)
    assert BLOCK_N * BLOCK_K % (LDG_ASYNC_VEC_SIZE * BLOCK_THREADS) == 0
    assert A_LOADS >= 1 and LDG_REG_B_COUNT_AS >= 1
    LDG_WAIT_COUNT = LDG_REG_B_COUNT_AS + A_LOADS
    # A_DEDUP: only the lower half of the waves load A's tail, so each waits on one load fewer.
    assert not A_DEDUP or A_TAIL
    if A_DEDUP:
        LDG_WAIT_COUNT -= 1
    assert (STAGES - 2) * LDG_WAIT_COUNT < 63
    A_SLOT1 = (A_LOADS + 1) // 2
    FWGS = BLOCK_THREADS > 256
    LdsArr = fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def gemm_n7168_k1536_tiled(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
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

        if const_expr(GROUP_M > 0):
            block_m_idx, block_n_idx = tile_coords(pid)
        else:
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

        tail_warp_offset = rocdl.readfirstlane(
            T.i64,
            arith.index_cast(
                T.i64,
                fx.Index(wid % (A_TAIL // WARP_SIZE if A_TAIL else 1))
                * arith.constant(WARP_SIZE * DMA_BYTES, index=True),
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

        wid_s = rocdl.readfirstlane(T.i32, _as_i32(fx.Index(wid))) if A_DEDUP else None

        def buffer_load_lds_lower_waves(rsrc, lds_ptr, global_offset, bits):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, global_offset, rsrc, wid_s],
                "s_cmp_lt_u32 $3, "
                + str(A_TAIL // WARP_SIZE)
                + "\n\ts_cbranch_scc0 .Ladedup${:uid}\n\ts_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen "
                + bits
                + " lds\n.Ladedup${:uid}:",
                "s,v,s,s,~{scc}",
                has_side_effects=True,
            )

        def ldg_sts_a_async_one(ii, k_offset, write_stage, lds_ptr=None, mo=None):
            if const_expr(mo is None):
                mo = m_offset
            is_tail = A_TAIL != 0 and ii == A_FULL
            if const_expr(is_tail):
                global_tid = BLOCK_THREADS * ii + tid % A_TAIL
            else:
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
            if const_expr(is_tail):
                stage_off = arith.index_cast(
                    T.i64, fx.Index(write_stage) * (BLOCK_M * BLOCK_K * DTYPE_BYTES)
                )
                tail_ptr = _gep(
                    _lds_ptr3(a_lds_i64, fx.Int64(stage_off)),
                    tail_warp_offset,
                    static_byte_offset=A_FULL * BLOCK_THREADS * DMA_BYTES,
                )
                if const_expr(A_DEDUP):
                    buffer_load_lds_lower_waves(
                        a_rsrc, tail_ptr, global_offset, bits=A_BITS
                    )
                else:
                    buffer_load_lds_inline(a_rsrc, tail_ptr, global_offset, bits=A_BITS)
                return lds_ptr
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

        M_LO = (WARP_M_STEPS + 1) // 2
        M_HI = WARP_M_STEPS - M_LO
        N_HALF = WARP_N_STEPS // 2

        def async_copy_ldmatrix_compute_tile_streaming(
            lds_stage, c_frags, k_offset_next_tile, write_stage, mo=None, no=None
        ):
            # Each operand read is issued one MFMA cluster before its first use: b1 ahead of C1,
            # a1 ahead of C2, and the next K step's b0/a0 ahead of C4.
            s = fx.Index(lds_stage)
            c_new = list(c_frags)
            lds_ptr_a = None
            lds_ptr_b = None
            pre = None
            for kk in range_constexpr(WARP_K_STEPS):
                wk = kk * WMMA_K
                if const_expr(kk == 0):
                    lds_ptr_b = ldg_sts_b_async_one(
                        0, k_offset_next_tile, write_stage, lds_ptr_b, no
                    )
                    lds_ptr_b = ldg_sts_b_async_one(
                        1, k_offset_next_tile, write_stage, lds_ptr_b, no
                    )
                if const_expr(pre is None):
                    b0 = [load_b_frag(s, ni, wk) for ni in range_constexpr(N_HALF)]
                    a0 = [load_a_frag(s, mi, wk) for mi in range_constexpr(M_LO)]
                else:
                    b0, a0 = pre
                    pre = None
                b1 = [load_b_frag(s, N_HALF + ni, wk) for ni in range_constexpr(N_HALF)]
                if const_expr(kk == 0):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_LO):
                    for ni in range_constexpr(N_HALF):
                        c_idx = mi * WARP_N_STEPS + ni
                        c_new[c_idx] = mfma(a0[mi], b0[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
                    for ai in range_constexpr(A_SLOT1):
                        lds_ptr_a = ldg_sts_a_async_one(
                            ai, k_offset_next_tile, write_stage, lds_ptr_a, mo
                        )
                a1 = [load_a_frag(s, M_LO + mi, wk) for mi in range_constexpr(M_HI)]
                if const_expr(kk == 0):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_LO):
                    for ni in range_constexpr(N_HALF):
                        c_idx = mi * WARP_N_STEPS + N_HALF + ni
                        c_new[c_idx] = mfma(a0[mi], b1[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
                    lds_ptr_b = ldg_sts_b_async_one(
                        2, k_offset_next_tile, write_stage, lds_ptr_b, no
                    )
                    lds_ptr_b = ldg_sts_b_async_one(
                        3, k_offset_next_tile, write_stage, lds_ptr_b, no
                    )
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_HI):
                    for ni in range_constexpr(N_HALF):
                        c_idx = (M_LO + mi) * WARP_N_STEPS + ni
                        c_new[c_idx] = mfma(a1[mi], b0[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
                    for ai in range_constexpr(A_SLOT1, A_LOADS):
                        lds_ptr_a = ldg_sts_a_async_one(
                            ai, k_offset_next_tile, write_stage, lds_ptr_a, mo
                        )
                if const_expr(kk + 1 < WARP_K_STEPS):
                    wk2 = (kk + 1) * WMMA_K
                    pre = (
                        [load_b_frag(s, ni, wk2) for ni in range_constexpr(N_HALF)],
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
            if const_expr(USE_8WAVE_PIPE):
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
            else:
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

        def epilogue_slice(c_frags, bm, bn):
            # VARIANT rowmerge_f32: fragments jj, jj+1 of a lane swap their 4 f32 values (4 permlane16_swap),
            # then pack; this gives lane group g (16 lanes) 8 adjacent columns of fragment jj + g % 2: one 16 B store.
            c_m_vec_idx = w_tid // WMMA_N * WMMA_C_FRAG_VALUES
            c_n_idx = w_tid % WMMA_N
            g4 = w_tid // WMMA_N
            _i32 = T.i32
            _v2 = T.vec(2, T.i32)
            _v4 = T.vec(4, T.i32)
            _v8 = ir.VectorType.get([8], ir.BF16Type.get())
            _pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
            for ii in range_constexpr(WARP_M_STEPS):
                m_global = bm * BLOCK_M + warp_m_idx + ii * WMMA_M + c_n_idx
                if const_expr(WARP_N_STEPS % 2 == 0):
                    for jp in range_constexpr(WARP_N_STEPS // 2):
                        fa = _vector.BitCastOp(_v4, fx.arith.unwrap(c_frags[ii * WARP_N_STEPS + 2 * jp])).result
                        fb = _vector.BitCastOp(_v4, fx.arith.unwrap(c_frags[ii * WARP_N_STEPS + 2 * jp + 1])).result
                        outs_a, outs_b = [], []
                        for kk in range_constexpr(4):
                            a_k = _vector.ExtractOp(fa, static_position=[kk], dynamic_position=[]).result
                            b_k = _vector.ExtractOp(fb, static_position=[kk], dynamic_position=[]).result
                            pair = rocdl_d.permlane16_swap(_pair_ty, a_k, b_k, False, False)
                            outs_a.append(llvm.ExtractValueOp(_i32, pair, [0]).result)
                            outs_b.append(llvm.ExtractValueOp(_i32, pair, [1]).result)
                        _v4f = T.vec(4, T.f32)
                        ha = fx.arith.unwrap(Vector(_vector.BitCastOp(_v4f, _vector.FromElementsOp(_v4, outs_a).result).result).to(fx.BFloat16))
                        hb = fx.arith.unwrap(Vector(_vector.BitCastOp(_v4f, _vector.FromElementsOp(_v4, outs_b).result).result).to(fx.BFloat16))
                        vec = _vector.ShuffleOp(ha, hb, [0, 1, 2, 3, 4, 5, 6, 7]).result
                        col = bn * BLOCK_N + warp_n_idx + (2 * jp + g4 % 2) * WMMA_N + (g4 // 2) * LDG_VEC_SIZE
                        if const_expr(m % BLOCK_M == 0):
                            _bstore(vec, c_rsrc, m_global * n + col, aux=C_AUX)
                        else:
                            if m_global < fx.Int32(m):
                                _bstore(vec, c_rsrc, m_global * n + col, aux=C_AUX)
                else:
                    for jj in range_constexpr(WARP_N_STEPS):
                        cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                        col = bn * BLOCK_N + warp_n_idx + jj * WMMA_N + c_m_vec_idx
                        if const_expr(m % BLOCK_M == 0):
                            _bstore(cast, c_rsrc, m_global * n + col, aux=C_AUX)
                        else:
                            if m_global < fx.Int32(m):
                                _bstore(cast, c_rsrc, m_global * n + col, aux=C_AUX)

        if const_expr(PERSIST):
            ldg_sts_b_async(fx.Int32(0), 0)
            ldg_sts_a_async(fx.Int32(0), 0)
            rocdl.sched_barrier(0)
            if const_expr(PERSIST_EVEN):
                n_walk = PERSIST_TPW
            else:
                n_walk = (fx.Int32(TILES + _CUS - 1) - pid) // _CUS
            for t in range(n_walk):
                tile = pid + t * _CUS
                bm, bn = tile_coords(tile)
                if const_expr(PERSIST_EVEN):
                    tile_next = (t + 1 < PERSIST_TPW).select(tile + _CUS, tile)
                else:
                    tile_next = (tile + _CUS < fx.Int32(TILES)).select(
                        tile + _CUS, tile
                    )
                bm2, bn2 = tile_coords(tile_next)
                mo = fx.Index(bm * BLOCK_M)
                no = fx.Index(bn * BLOCK_N)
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
                # Every wave is past its reads of stage 0: start the next tile's first stage.
                ldg_sts_b_async(fx.Int32(0), 0, fx.Index(bn2 * BLOCK_N))
                ldg_sts_a_async(fx.Int32(0), 0, fx.Index(bm2 * BLOCK_M))
                cf = ldmatrix_compute_tile_streaming(cur, cf)
                epilogue_slice(cf, bm, bn)
            llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "", has_side_effects=True)
        else:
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
                if const_expr(USE_8WAVE_PIPE):
                    c_frags_new = async_copy_ldmatrix_compute_tile_streaming(
                        current_stage,
                        c_frags,
                        k_offset + (STAGES - 1) * BLOCK_K,
                        write_stage,
                    )
                else:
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

            # VARIANT rowmerge_f32: fragments jj, jj+1 of a lane swap their 4 f32 values (4 permlane16_swap),
            # then pack; this gives lane group g (16 lanes) 8 adjacent columns of fragment jj + g % 2: one 16 B store.
            c_m_vec_idx = w_tid // WMMA_N * WMMA_C_FRAG_VALUES
            c_n_idx = w_tid % WMMA_N
            g4 = w_tid // WMMA_N
            _i32 = T.i32
            _v2 = T.vec(2, T.i32)
            _v4 = T.vec(4, T.i32)
            _v8 = ir.VectorType.get([8], ir.BF16Type.get())
            _pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
            for ii in range_constexpr(WARP_M_STEPS):
                m_global = block_m_idx * BLOCK_M + warp_m_idx + ii * WMMA_M + c_n_idx
                if const_expr(WARP_N_STEPS % 2 == 0):
                    for jp in range_constexpr(WARP_N_STEPS // 2):
                        fa = _vector.BitCastOp(_v4, fx.arith.unwrap(c_frags[ii * WARP_N_STEPS + 2 * jp])).result
                        fb = _vector.BitCastOp(_v4, fx.arith.unwrap(c_frags[ii * WARP_N_STEPS + 2 * jp + 1])).result
                        outs_a, outs_b = [], []
                        for kk in range_constexpr(4):
                            a_k = _vector.ExtractOp(fa, static_position=[kk], dynamic_position=[]).result
                            b_k = _vector.ExtractOp(fb, static_position=[kk], dynamic_position=[]).result
                            pair = rocdl_d.permlane16_swap(_pair_ty, a_k, b_k, False, False)
                            outs_a.append(llvm.ExtractValueOp(_i32, pair, [0]).result)
                            outs_b.append(llvm.ExtractValueOp(_i32, pair, [1]).result)
                        _v4f = T.vec(4, T.f32)
                        ha = fx.arith.unwrap(Vector(_vector.BitCastOp(_v4f, _vector.FromElementsOp(_v4, outs_a).result).result).to(fx.BFloat16))
                        hb = fx.arith.unwrap(Vector(_vector.BitCastOp(_v4f, _vector.FromElementsOp(_v4, outs_b).result).result).to(fx.BFloat16))
                        vec = _vector.ShuffleOp(ha, hb, [0, 1, 2, 3, 4, 5, 6, 7]).result
                        col = block_n_idx * BLOCK_N + warp_n_idx + (2 * jp + g4 % 2) * WMMA_N + (g4 // 2) * LDG_VEC_SIZE
                        if const_expr(m % BLOCK_M == 0):
                            _bstore(vec, c_rsrc, m_global * n + col, aux=C_AUX)
                        else:
                            if m_global < fx.Int32(m):
                                _bstore(vec, c_rsrc, m_global * n + col, aux=C_AUX)
                else:
                    for jj in range_constexpr(WARP_N_STEPS):
                        cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                        col = block_n_idx * BLOCK_N + warp_n_idx + jj * WMMA_N + c_m_vec_idx
                        if const_expr(m % BLOCK_M == 0):
                            _bstore(cast, c_rsrc, m_global * n + col, aux=C_AUX)
                        else:
                            if m_global < fx.Int32(m):
                                _bstore(cast, c_rsrc, m_global * n + col, aux=C_AUX)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        value_attrs = (
            {
                "rocdl.waves_per_eu": 2,
                "rocdl.flat_work_group_size": f"{BLOCK_THREADS},{BLOCK_THREADS}",
            }
            if USE_8WAVE_PIPE
            else (
                {"rocdl.flat_work_group_size": f"{BLOCK_THREADS},{BLOCK_THREADS}"}
                if FWGS
                else None
            )
        )
        gemm_n7168_k1536_tiled(A, B, C).launch(
            grid=(GRID, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
            value_attrs=value_attrs,
        )

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("gemm_n7168_k1536 expects trans_b=True and no bias")
    launch = _launcher(tuple(a.shape))
    launch(a, b, out, stream=fx.Stream(torch.cuda.current_stream(a.device)))
