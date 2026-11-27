# VARIANT of gemm_n7168_k35840/7a3e4369839c9930 (delivered): only _CONFIGS/_TAIL_SPLITS rows for 1024 < m <= 4096 changed.
"""FlyDSL bf16 GEMM ``out = a @ b.T``: a tiled async-LDS HGEMM. Split-K buckets fold
the fp32 partials of a tile's K slices in one launch, each XCD owning one slice; every
output is one fixed-order fp32 sum."""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, scf, vector
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 7168
_K = 35840
_XCDS = 8
_LDS_BYTES = 160 * 1024


# m bound -> (tile_m, tile_n, tile_k, stages, m_warps, n_warps, group_m[, b_nt, split]): group_m
# groups tiles per XCD, b_nt loads B non-temporally, split > 1 splits K over slices folded in the
# same launch. Tiles are sized so the grid's last round of workgroups is not mostly idle.
_CONFIGS = types.MappingProxyType(
    {
        32: (32, 256, 64, 4, 1, 4, 0, True, 8),
        64: (64, 256, 64, 4, 1, 4, 0, True, 8),
        96: (96, 256, 64, 3, 1, 4, 0, True, 8),
        112: (128, 256, 64, 3, 2, 4, 0, True, 8),
        1024: (256, 224, 64, 2, 4, 2, 0, False, 2),
        4096: (256, 256, 64, 2, 2, 4, 9),
        12288: (256, 256, 64, 2, 2, 4, 9),
        1 << 30: (256, 256, 64, 2, 2, 4, 4),
    }
)


def _as_i32(v):
    v = arith.unwrap(v)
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
    return arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _byte_off(elem_off, elem_ty):
    return std_arith.MulIOp(
        _as_i32(elem_off), arith.constant(elem_ty.width // 8)
    ).result


# Non-temporal buffer-store cache policy: the tiled kernel's C is never re-read.
_AUX_NT = 2


def _bstore(data, rsrc, elem_off):
    data = arith.unwrap(data)
    off = _byte_off(elem_off, data.type.element_type)
    rocdl_d.RawPtrBufferStoreOp(
        data, rsrc, off, arith.constant(0), aux=ir.IntegerAttr.get(T.i32, _AUX_NT)
    )


# m bound -> (row multiple, tail config): the bucket's tile covers the largest row multiple and the
# remaining rows run as a split-K launch, filling the CUs the big tile's last round would leave idle.
_TAIL_SPLITS = types.MappingProxyType(
    {
        4096: (256, (256, 224, 64, 2, 4, 2, 0, False, 4)),
        12288: (256, (192, 224, 64, 3, 4, 2, 0, True, 8)),
    }
)


# Polls of the split flags before an owner folds without them: a guard against a hang, not a path
# that runs (every split of a tile is resident at once).
_SPIN_LIMIT = 1 << 22
_FLAG_LINE_BYTES = 128


def _split_launcher(m, cfg):
    """Split-K over cfg[8] K slices in one launch; the slices fold their fp32 partials themselves."""
    split = cfg[8]
    tm, tn = cfg[0], cfg[1]
    main = _build_tiled(m, *cfg)
    tiles = (m + tm - 1) // tm * (_N // tn)
    # fp32 elements: one partial tile per (tile, split) plus a flag line per tile.
    ws_elems = tiles * (split * tm * tn + _FLAG_LINE_BYTES // 4)

    def launch(a, b, out, stream):
        ws = torch.empty((ws_elems,), device=a.device, dtype=torch.float32)
        main(a, b, out, ws, stream=stream)

    return launch


@functools.cache
def _launcher(shape):
    m = shape[0]
    bound = min(bound for bound in _CONFIGS if m <= bound)
    cfg = _CONFIGS[bound]
    if len(cfg) > 8 and cfg[8] > 1:
        return _split_launcher(m, cfg)
    split = _TAIL_SPLITS.get(bound)
    if split is None or m <= split[0] or m % split[0] == 0:
        tiled = _build_tiled(m, *cfg)
        return lambda a, b, out, stream: tiled(a, b, out, out, stream=stream)
    main = m // split[0] * split[0]
    head = _build_tiled(main, *cfg)
    tail = _split_launcher(m - main, split[1])

    def launch(a, b, out, stream):
        head(a, b, out, out, stream=stream)
        tail(a[main:], b, out[main:], stream)

    return launch


def _swizzle_xor16(row, col_in_bytes, k_blocks16):
    return col_in_bytes ^ ((row % k_blocks16) * 16)


def _lds_ptr3(base_i64, byte_off_i64):
    v = arith.unwrap(base_i64 + byte_off_i64)
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), v).result


def _gep(base_ptr, byte_offset=None, static_byte_offset=0):
    base_ptr = arith.unwrap(base_ptr)
    if byte_offset is None:
        dyn, raw = [], [int(static_byte_offset)]
    else:
        off = arith.unwrap(byte_offset)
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
    GROUP_M,
    B_NT=False,
    SPLIT=1,
):
    n, k = _N, _K
    K_SPAN = k // SPLIT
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
    BLOCK_K_LOOPS = K_SPAN // BLOCK_K
    assert k % SPLIT == 0 and K_SPAN % BLOCK_K == 0 and BLOCK_K_LOOPS >= STAGES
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
    LDG_REG_C_COUNT = C_VECS // BLOCK_THREADS
    assert SPLIT > 1 or C_VECS % BLOCK_THREADS == 0
    BLOCK_K_BYTES = BLOCK_K * DTYPE_BYTES
    AS_ELEMS = STAGES * BLOCK_M * BLOCK_K
    BS_ELEMS = STAGES * BLOCK_N * BLOCK_K
    # The MFMA operands are swapped so a lane holds consecutive n of one m row; C is staged in LDS
    # at a row stride padded by one store vector, which keeps the vector reads aligned.
    C_STRIDE = BLOCK_N + LDG_VEC_SIZE
    CMN_ELEMS = BLOCK_M * C_STRIDE
    LDS_ELEMS = max(AS_ELEMS + BS_ELEMS, CMN_ELEMS)
    assert LDS_ELEMS * DTYPE_BYTES <= _LDS_BYTES
    LDG_ASYNC_VEC_SIZE = DMA_BYTES // DTYPE_BYTES
    LDG_A_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_B_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    # B's DMA chunks may end in a half round of threads; that tail is loaded by every wave, the
    # upper half of the waves duplicating the lower half into the same LDS bytes.
    B_CHUNKS = BLOCK_N * BLOCK_K // LDG_ASYNC_VEC_SIZE
    B_FULL = B_CHUNKS // BLOCK_THREADS
    B_TAIL = B_CHUNKS % BLOCK_THREADS
    LDG_REG_B_COUNT_AS = B_FULL + (1 if B_TAIL else 0)
    USE_8WAVE_PIPE = (
        BLOCK_M in (128, 160, 192, 256, 320)
        and BLOCK_N in (224, 256)
        and BLOCK_K == 64
        and STAGES in (2, 3)
        and LDG_REG_B_COUNT_AS == 4
        and BLOCK_M_WARPS * BLOCK_N_WARPS == 8
    )
    assert B_TAIL == 0 or (USE_8WAVE_PIPE and B_TAIL * 2 == BLOCK_THREADS)
    A_CHUNKS = BLOCK_M * BLOCK_K // LDG_ASYNC_VEC_SIZE
    A_LOADS = A_CHUNKS // BLOCK_THREADS
    assert A_CHUNKS % BLOCK_THREADS == 0 and A_LOADS >= 1 and LDG_REG_B_COUNT_AS >= 1
    LDG_WAIT_COUNT = LDG_REG_B_COUNT_AS + A_LOADS
    assert (STAGES - 2) * LDG_WAIT_COUNT < 63
    A_SLOT1 = (A_LOADS + 1) // 2
    LdsArr = fx.Array[fx.BFloat16, LDS_ELEMS, 16]
    VALUE_ATTRS = {"rocdl.flat_work_group_size": f"{BLOCK_THREADS},{BLOCK_THREADS}"}
    FRAG_GROUPS = WARP_M_STEPS * WARP_N_STEPS * BLOCK_THREADS
    FRAG_BYTES = WMMA_C_FRAG_VALUES * 4
    PLANE_BYTES = M_BLOCKS * N_BLOCKS * SPLIT * FRAG_GROUPS * FRAG_BYTES
    WS_BYTES = PLANE_BYTES + M_BLOCKS * N_BLOCKS * _FLAG_LINE_BYTES
    assert SPLIT <= 32 and WARP_M_STEPS * WARP_N_STEPS >= SPLIT
    if USE_8WAVE_PIPE:
        VALUE_ATTRS["rocdl.waves_per_eu"] = 2

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def gemm_n7168_k35840_tiled(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor):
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
        if const_expr(SPLIT > 1):
            # XCD-banded order: each XCD owns one K slice of a contiguous run of tiles, so its L2
            # holds only that slice of A; each split writes fp32 partials.
            XPS = _XCDS // SPLIT
            TILES_PER = M_BLOCKS * N_BLOCKS // XPS
            x = pid % _XCDS
            split_idx = x // XPS
            tpid = (x % XPS) * TILES_PER + pid // _XCDS
            block_m_idx = tpid % M_BLOCKS
            block_n_idx = tpid // M_BLOCKS
        else:
            # Workgroups go round-robin to the XCDs; give each XCD a contiguous run of tiles,
            # walked in GROUP_M-row groups, so the tiles that share an XCD's L2 share A and B.
            T_XCD = M_BLOCKS * N_BLOCKS // _XCDS
            xcd_tile = (pid % _XCDS) * T_XCD + pid // _XCDS
            tile = (pid < fx.Int32(T_XCD * _XCDS)).select(xcd_tile, pid)
            group_tiles = GROUP_M * N_BLOCKS
            first_m = tile // group_tiles * GROUP_M
            in_group = tile % group_tiles
            gsz = fx.min(fx.Int32(M_BLOCKS) - first_m, fx.Int32(GROUP_M))
            block_m_idx = first_m + in_group % gsz
            block_n_idx = in_group // gsz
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

        def ldg_sts_a_async_one(ii, k_offset, write_stage, lds_ptr=None):
            global_tid = BLOCK_THREADS * ii + tid
            m_local_idx = global_tid // LDG_A_X_THREADS_AS
            k_local_idx = global_tid % LDG_A_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
            col_in_bytes = k_local_idx * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(m_local_idx, col_in_bytes, k_blocks16)
            # Rows past m fall outside the buffer bound and read zero without memory traffic;
            # they only feed output rows that are never stored.
            row_idx = m_offset + fx.Index(m_local_idx)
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

        def ldg_sts_a_async(k_offset, lds_stage):
            lds_ptr = None
            for i in range_constexpr(A_LOADS):
                lds_ptr = ldg_sts_a_async_one(i, k_offset, lds_stage, lds_ptr)

        b_tail_warp_offset = rocdl.readfirstlane(
            T.i64,
            arith.index_cast(
                T.i64,
                fx.Index(wid % (B_TAIL // WARP_SIZE if B_TAIL else 1))
                * arith.constant(WARP_SIZE * DMA_BYTES, index=True),
            ),
        )

        def ldg_sts_b_async_one(ii, k_offset, write_stage, lds_ptr=None):
            is_tail = B_TAIL != 0 and ii == B_FULL
            if const_expr(is_tail):
                global_tid = BLOCK_THREADS * ii + tid % B_TAIL
            else:
                global_tid = BLOCK_THREADS * ii + tid
            n_local_idx = global_tid // LDG_B_X_THREADS_AS
            k_local_idx = global_tid % LDG_B_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
            col_in_bytes = k_local_idx * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(n_local_idx, col_in_bytes, k_blocks16)
            row_idx = n_offset + fx.Index(n_local_idx)
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = (row_idx * k + col_idx) * DTYPE_BYTES
            global_offset = arith.index_cast(T.i32, global_offset)
            if const_expr(is_tail):
                stage_off = arith.index_cast(
                    T.i64, fx.Index(write_stage) * (BLOCK_N * BLOCK_K * DTYPE_BYTES)
                )
                tail_ptr = _gep(
                    _lds_ptr3(b_lds_i64, fx.Int64(stage_off)),
                    b_tail_warp_offset,
                    static_byte_offset=B_FULL * BLOCK_THREADS * DMA_BYTES,
                )
                buffer_load_lds_inline(b_rsrc, tail_ptr, global_offset, bits=B_BITS)
                return lds_ptr
            if const_expr(lds_ptr is None):
                stage_off = arith.index_cast(
                    T.i64, fx.Index(write_stage) * (BLOCK_N * BLOCK_K * DTYPE_BYTES)
                )
                lds_ptr = _gep(_lds_ptr3(b_lds_i64, fx.Int64(stage_off)), warp_offset)
            else:
                lds_ptr = _gep(lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES)
            buffer_load_lds_inline(b_rsrc, lds_ptr, global_offset, bits=B_BITS)
            return lds_ptr

        def ldg_sts_b_async(k_offset, lds_stage):
            lds_ptr = None
            for i in range_constexpr(LDG_REG_B_COUNT_AS):
                lds_ptr = ldg_sts_b_async_one(i, k_offset, lds_stage, lds_ptr)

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
        N_LO = (WARP_N_STEPS + 1) // 2
        N_HI = WARP_N_STEPS - N_LO

        def async_copy_ldmatrix_compute_tile_streaming(
            lds_stage, c_frags, k_offset_next_tile, write_stage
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
                        0, k_offset_next_tile, write_stage, lds_ptr_b
                    )
                    lds_ptr_b = ldg_sts_b_async_one(
                        1, k_offset_next_tile, write_stage, lds_ptr_b
                    )
                if const_expr(pre is None):
                    b0 = [load_b_frag(s, ni, wk) for ni in range_constexpr(N_LO)]
                    a0 = [load_a_frag(s, mi, wk) for mi in range_constexpr(M_LO)]
                else:
                    b0, a0 = pre
                    pre = None
                b1 = [load_b_frag(s, N_LO + ni, wk) for ni in range_constexpr(N_HI)]
                if const_expr(kk == 0):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_LO):
                    for ni in range_constexpr(N_LO):
                        c_idx = mi * WARP_N_STEPS + ni
                        c_new[c_idx] = mfma(a0[mi], b0[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
                    for ai in range_constexpr(A_SLOT1):
                        lds_ptr_a = ldg_sts_a_async_one(
                            ai, k_offset_next_tile, write_stage, lds_ptr_a
                        )
                a1 = [load_a_frag(s, M_LO + mi, wk) for mi in range_constexpr(M_HI)]
                if const_expr(kk == 0):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_LO):
                    for ni in range_constexpr(N_HI):
                        c_idx = mi * WARP_N_STEPS + N_LO + ni
                        c_new[c_idx] = mfma(a0[mi], b1[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
                    lds_ptr_b = ldg_sts_b_async_one(
                        2, k_offset_next_tile, write_stage, lds_ptr_b
                    )
                    lds_ptr_b = ldg_sts_b_async_one(
                        3, k_offset_next_tile, write_stage, lds_ptr_b
                    )
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_HI):
                    for ni in range_constexpr(N_LO):
                        c_idx = (M_LO + mi) * WARP_N_STEPS + ni
                        c_new[c_idx] = mfma(a1[mi], b0[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
                    for ai in range_constexpr(A_SLOT1, A_LOADS):
                        lds_ptr_a = ldg_sts_a_async_one(
                            ai, k_offset_next_tile, write_stage, lds_ptr_a
                        )
                if const_expr(kk + 1 < WARP_K_STEPS):
                    wk2 = (kk + 1) * WMMA_K
                    pre = (
                        [load_b_frag(s, ni, wk2) for ni in range_constexpr(N_LO)],
                        [load_a_frag(s, mi, wk2) for mi in range_constexpr(M_LO)],
                    )
                if const_expr(kk == 0):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_HI):
                    for ni in range_constexpr(N_HI):
                        c_idx = (M_LO + mi) * WARP_N_STEPS + N_LO + ni
                        c_new[c_idx] = mfma(a1[mi], b1[ni], c_new[c_idx])
                if const_expr(kk == 0):
                    rocdl.s_setprio(0)
            return c_new

        def _fold_in_launch(
            c_frags, split_idx, block_m_idx, block_n_idx, warp_m_idx, warp_n_idx
        ):
            # Each split publishes its fp32 partials in fragment order and then its flag set to
            # this dispatch's tag; fragment p is owned by split owner(p), which waits for every
            # flag and sums the planes q = 0..SPLIT-1 in order, its own from registers.
            NFRAG = WARP_M_STEPS * WARP_N_STEPS
            wr = _rsrc(W, WS_BYTES)
            sc1 = ir.IntegerAttr.get(T.i32, 16)
            tile = block_n_idx * M_BLOCKS + block_m_idx
            tag_v = dispatch_tag()
            tile_base = tile * SPLIT * FRAG_GROUPS
            plane = tile_base + split_idx * FRAG_GROUPS
            row_l = block_m_idx * BLOCK_M + warp_m_idx + w_tid % WMMA_N
            col_l = (
                block_n_idx * BLOCK_N
                + warp_n_idx
                + w_tid // WMMA_N * WMMA_C_FRAG_VALUES
            )

            def owner(p):
                return p * SPLIT // NFRAG

            def i32(v):
                return arith.unwrap(fx.Int32(v))

            for ii in range_constexpr(WARP_M_STEPS):
                live = (row_l + ii * WMMA_M) < fx.Int32(m)
                for jj in range_constexpr(WARP_N_STEPS):
                    p = ii * WARP_N_STEPS + jj
                    if live & (split_idx != fx.Int32(owner(p))):
                        rocdl.raw_ptr_buffer_store(
                            arith.unwrap(c_frags[p]),
                            wr,
                            i32((plane + p * BLOCK_THREADS + tid) * FRAG_BYTES),
                            i32(0),
                            aux=sc1,
                        )
            wait_barrier(0)
            flag_off = PLANE_BYTES + tile * _FLAG_LINE_BYTES
            if tid == 0:
                rocdl.raw_ptr_buffer_store(
                    tag_v,
                    wr,
                    i32(flag_off + split_idx * 4),
                    i32(0),
                    aux=sc1,
                )
            i1 = ir.IntegerType.get_signless(1)

            def flags_ready():
                good = None
                for h in range_constexpr((SPLIT + 3) // 4):
                    fv = rocdl.raw_ptr_buffer_load(
                        T.vec(4, T.i32),
                        wr,
                        i32(flag_off + h * 16),
                        i32(0),
                        aux=sc1,
                    )
                    for c in range_constexpr(min(4, SPLIT - h * 4)):
                        eq = arith.cmpi(
                            arith.CmpIPredicate.eq, vector.extract(fv, [], [c]), tag_v
                        )
                        good = eq if good is None else arith.andi(good, eq)
                return good

            loop = scf.WhileOp([i1, T.i32], [flags_ready(), i32(0)])
            before = ir.Block.create_at_start(loop.before, [i1, T.i32])
            after = ir.Block.create_at_start(loop.after, [i1, T.i32])
            with ir.InsertionPoint(before):
                ready, count = before.arguments
                waiting = arith.andi(
                    arith.xori(ready, arith.unwrap(arith.constant(1, type=i1))),
                    arith.cmpi(
                        arith.CmpIPredicate.slt,
                        count,
                        arith.unwrap(arith.constant(_SPIN_LIMIT, type=T.i32)),
                    ),
                )
                scf.ConditionOp(waiting, [ready, count])
            with ir.InsertionPoint(after):
                rocdl.s_sleep(0)
                scf.YieldOp([flags_ready(), arith.addi(after.arguments[1], i32(1))])
            # The flag loads must complete before any partial is read.
            llvm.InlineAsmOp(
                None, [], "s_waitcnt vmcnt(0)", "~{memory}", has_side_effects=True
            )
            rocdl.sched_barrier(0)
            cr = _rsrc(C, m * n * DTYPE_BYTES)
            for p in range_constexpr(NFRAG):
                o = owner(p)
                ii = p // WARP_N_STEPS
                jj = p % WARP_N_STEPS
                row = row_l + ii * WMMA_M
                if (split_idx == fx.Int32(o)) & (row < fx.Int32(m)):
                    total = None
                    lane = p * BLOCK_THREADS + tid
                    for q in range_constexpr(SPLIT):
                        if const_expr(q == o):
                            val = arith.unwrap(c_frags[p])
                        else:
                            val = rocdl.raw_ptr_buffer_load(
                                T.vec(4, T.f32),
                                wr,
                                i32((tile_base + q * FRAG_GROUPS + lane) * FRAG_BYTES),
                                i32(0),
                                aux=sc1,
                            )
                        total = val if q == 0 else arith.addf(total, val)
                    packed = vector.bitcast(
                        T.vec(2, T.i32),
                        arith.unwrap(arith.truncf(T.vec(4, T.bf16), total)),
                    )
                    rocdl.raw_ptr_buffer_store(
                        packed,
                        cr,
                        i32((row * n + col_l + jj * WMMA_N) * DTYPE_BYTES),
                        i32(0),
                        aux=ir.IntegerAttr.get(T.i32, _AUX_NT),
                    )

        def dispatch_tag():
            """A value unique to this dispatch on its queue."""
            did = llvm.call_intrinsic(T.i64, "llvm.amdgcn.dispatch.id", [], [], [])
            qptr = llvm.call_intrinsic(
                ir.Type.parse("!llvm.ptr<4>"), "llvm.amdgcn.queue.ptr", [], [], []
            )
            tag64 = fx.Int64(arith.xori(did, llvm.PtrToIntOp(T.i64, qptr).result))
            tag = fx.Int32(tag64) ^ fx.Int32(tag64 >> 32) ^ fx.Int32(0x5A3C96E1)
            return rocdl.readfirstlane(T.i32, arith.unwrap(tag))

        def hot_loop_scheduler():
            if const_expr(USE_8WAVE_PIPE):
                for ki in range_constexpr(WARP_K_STEPS):
                    if const_expr(ki == 0):
                        rocdl.sched_vmem(2)
                        rocdl.sched_dsrd(N_LO + M_LO)
                    rocdl.sched_dsrd(N_HI)
                    rocdl.sched_mfma(M_LO * N_LO)
                    if const_expr(ki == 0):
                        rocdl.sched_vmem(A_SLOT1)
                    rocdl.sched_dsrd(M_HI)
                    rocdl.sched_mfma(M_LO * N_HI)
                    if const_expr(ki == 0):
                        rocdl.sched_vmem(2)
                    rocdl.sched_mfma(M_HI * N_LO)
                    if const_expr(ki == 0):
                        rocdl.sched_vmem(A_LOADS - A_SLOT1)
                    if const_expr(ki + 1 < WARP_K_STEPS):
                        rocdl.sched_dsrd(N_LO + M_LO)
                    rocdl.sched_mfma(M_HI * N_HI)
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

        if const_expr(SPLIT > 1):
            ks_begin = fx.Int32(split_idx * K_SPAN)
        else:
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
                c_frags_new = ldmatrix_compute_tile_streaming(current_stage, c_frags)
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
        if const_expr(SPLIT > 1):
            _fold_in_launch(
                c_frags, split_idx, block_m_idx, block_n_idx, warp_m_idx, warp_n_idx
            )
            return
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
            if m_global < fx.Int32(m):
                vec = fx.ptr_load(
                    c_lds_ptr + (fx.Int64(m_local) * C_STRIDE + fx.Int64(n_local)),
                    result_type=bf16x8_ty,
                )
                _bstore(vec, c_rsrc, m_global * n + block_n_idx * BLOCK_N + n_local)

    @flyc.jit
    def launch(
        A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, stream: fx.Stream
    ):
        gemm_n7168_k35840_tiled(A, B, C, W).launch(
            grid=(M_BLOCKS * N_BLOCKS * SPLIT, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
            value_attrs=VALUE_ATTRS,
        )

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    """Compute ``out = a @ b.T`` for bf16 ``a`` [m, k] and ``b`` [n, k]; ``bias`` is absent."""
    if not trans_b or bias is not None:
        raise ValueError("gemm_n7168_k35840 expects trans_b=True and no bias")
    launch = _launcher(tuple(a.shape))
    launch(a, b, out, stream=fx.Stream(torch.cuda.current_stream(a.device)))
