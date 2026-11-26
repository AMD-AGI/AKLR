"""BF16 GEMM out = a @ b.T for n=1280, k=7168 on gfx950, written in FlyDSL.

MFMA 16x16x32 bf16 with FP32 accumulators. A and B tiles stream into LDS
through asynchronous buffer_load ... lds DMA into an XOR-swizzled multi-stage
ring. Large M runs one workgroup per output tile and rounds the FP32 tile to
BF16 once, staging it through LDS for 16 B stores. Small and mid M split K
across workgroups: every split writes its FP32 partial tile into its own plane
of a scratch buffer, and reducer workgroups appended to the same launch (or a
second kernel) sum the planes in the fixed order 0..S-1 in FP32 and round once
to BF16, so the result is bitwise reproducible.
Partials crossing workgroups are rounded to their top 24 bits (16-bit
significand) and packed 4 values per 3 dwords, which cuts plane traffic by a
quarter; the added error is at most 2^-16 of sum |a||b|, under a quarter of
the fp32 dot-product bound.
"""

import functools

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm, scf
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl._mlir.dialects import vector as _vector
from flydsl.expr import arith, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector, as_ir_value

N_DIM = 1280
K_DIM = 7168

# kbcheck variant (gemm/mainloop.md section 2 check): where the 8-wave streaming loop wraps its four MFMA clusters in
# s_setprio(1) / s_setprio(0): "first" (the delivered kernel: the first k-substep of each K tile), "all" (every
# k-substep), "none". Set on the loaded module before building.
PRIO = "first"


def _prio_at(kk):
    return PRIO == "all" or (PRIO == "first" and kk == 0)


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


def _i32c(value):
    if value > 0x7FFFFFFF:
        value = int(value - 2**32)
    return std_arith.ConstantOp(T.i32, ir.IntegerAttr.get(T.i32, value)).result


def _i64c(value):
    return std_arith.ConstantOp(T.i64, ir.IntegerAttr.get(T.i64, value)).result


def _to_i32(offset):
    ot = offset.type
    if isinstance(ot, ir.IntegerType):
        if ot.width == 32:
            return offset
        if ot.width > 32:
            return std_arith.TruncIOp(T.i32, offset).result
        return std_arith.ExtSIOp(T.i32, offset).result
    return std_arith.IndexCastOp(T.i32, offset).result


def v_extract(vec, idx):
    return _vector.ExtractOp(as_ir_value(vec), static_position=[idx], dynamic_position=[]).result


def create_llvm_ptr(value, address_space=0):
    value = _unwrap(value)
    if isinstance(value.type, ir.IndexType):
        value = std_arith.IndexCastOp(T.i64, value).result
    return llvm.IntToPtrOp(ir.Type.parse(f"!llvm.ptr<{address_space}>"), value).result


def get_element_ptr(base_ptr, byte_offset=None, static_byte_offset=0):
    base_ptr = _unwrap(base_ptr)
    if byte_offset is None:
        dyn, const = [], [int(static_byte_offset)]
    else:
        off = _unwrap(byte_offset)
        if isinstance(off.type, ir.IndexType):
            off = std_arith.IndexCastOp(T.i64, off).result
        if static_byte_offset != 0:
            c = std_arith.ConstantOp(off.type, ir.IntegerAttr.get(off.type, int(static_byte_offset))).result
            off = std_arith.AddIOp(off, c).result
        dyn, const = [off], [-(2**31)]
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, const, T.i8, None).result


def rsrc_from_ptr(ptr):
    addr_i64 = _unwrap(fx.Int64(fx.ptrtoint(ptr)))
    base_ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), addr_i64).result
    flags = _i32c((7 << 12) | (4 << 15))
    stride = std_arith.ConstantOp(T.i16, ir.IntegerAttr.get(T.i16, 0)).result
    return rocdl_d.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"), base_ptr, stride, _i64c(0xFFFFFFFF), flags
    ).result


def _aux(cpol):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), cpol) if cpol else None


def buffer_load(rsrc, offset, vec_width, dtype, cpol=0):
    offset = _to_i32(_unwrap(offset))
    offset = std_arith.MulIOp(offset, _i32c(dtype.width // 8)).result
    result_type = dtype if vec_width == 1 else ir.VectorType.get([vec_width], dtype)
    return rocdl_d.RawPtrBufferLoadOp(result_type, rsrc, offset, _i32c(0), aux=_aux(cpol)).result


def buffer_store(data, rsrc, offset, cpol=0):
    data = _unwrap(data)
    offset = _to_i32(_unwrap(offset))
    dt = data.type
    et = dt.element_type if hasattr(dt, "element_type") else dt
    offset = std_arith.MulIOp(offset, _i32c(et.width // 8)).result
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, offset, _i32c(0), aux=_aux(cpol))


def swizzle_xor16(row, col_in_bytes, k_blocks16):
    return col_in_bytes ^ ((row % k_blocks16) * 16)


def mfma_bf16_16x16x32(a_frag, b_frag, c_frag):
    return rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a_frag, b_frag, c_frag, 0, 0, 0])


def ptr_arg(t):
    return flyc.from_c_void_p(fx.Uint8, t.data_ptr())


def _build_gemm(
    TILE_M,
    TILE_N,
    TILE_K,
    STAGES,
    SPLIT_K,
    BLOCK_M_WARPS,
    BLOCK_N_WARPS,
    M_PAD,
    XCD_REMAP=False,
    GROUP_M=1,
    LOOKAHEAD=False,
    SK_G=0,
    SK_A=0,
    FUSED_RQ=0,
    DEEP=0,
    DMA_PLACE=((0, 0), (0, 1), (0, 2), (0, 3)),
):
    n = N_DIM
    k = K_DIM
    WARP_SIZE = 64
    DTYPE_BYTES = 2
    LDG_VEC_SIZE = 8
    DMA_BYTES = 16
    WMMA_M = WMMA_N = 16
    WMMA_K = 32
    FRAG = 8
    C_FRAG = 4
    IS_SPLIT_K = SPLIT_K > 1
    BLOCK_K = TILE_K
    N_BLOCKS = n // TILE_N
    assert n % TILE_N == 0 and k % SPLIT_K == 0
    ks = k // SPLIT_K
    assert ks % BLOCK_K == 0
    BLOCK_K_LOOPS = ks // BLOCK_K
    assert BLOCK_K_LOOPS >= STAGES
    WARP_K_STEPS = BLOCK_K // WMMA_K
    BLOCK_THREADS = BLOCK_M_WARPS * BLOCK_N_WARPS * WARP_SIZE
    WARP_M_STEPS = TILE_M // BLOCK_M_WARPS // WMMA_M
    WARP_N_STEPS = TILE_N // BLOCK_N_WARPS // WMMA_N
    assert WARP_M_STEPS >= 1 and WARP_N_STEPS >= 1
    WARP_M = WARP_M_STEPS * WMMA_M
    WARP_N = WARP_N_STEPS * WMMA_N
    BLOCK_M = BLOCK_M_WARPS * WARP_M
    BLOCK_N = BLOCK_N_WARPS * WARP_N
    assert BLOCK_M == TILE_M and BLOCK_N == TILE_N
    BLOCK_MK_SIZE = BLOCK_M * BLOCK_K
    BLOCK_NK_SIZE = BLOCK_N * BLOCK_K
    BLOCK_MN_SIZE = BLOCK_M * BLOCK_N
    LDG_C_X_THREADS = BLOCK_N // LDG_VEC_SIZE
    BLOCK_VECS = LDG_VEC_SIZE * BLOCK_THREADS
    assert BLOCK_MK_SIZE % BLOCK_VECS == 0 and BLOCK_NK_SIZE % BLOCK_VECS == 0
    BLOCK_K_BYTES = BLOCK_K * DTYPE_BYTES

    # DEEP "a" / "b": that operand gets a third LDS stage and is prefetched two k-tiles
    # ahead, so the loop-top wait leaves its newest tile in flight.
    STAGES_A = STAGES + (1 if DEEP == "a" else 0)
    STAGES_B = STAGES + (1 if DEEP == "b" else 0)
    if DEEP:
        assert DEEP in ("a", "b") and STAGES == 2 and SPLIT_K == 1 and not SK_G and not FUSED_RQ
    AS_ELEMS = STAGES_A * BLOCK_M * BLOCK_K
    BS_ELEMS = STAGES_B * BLOCK_N * BLOCK_K
    PIPE_BYTES = (AS_ELEMS + BS_ELEMS) * DTYPE_BYTES
    C_BYTES = BLOCK_MN_SIZE * (4 if IS_SPLIT_K else DTYPE_BYTES)
    # A split-K fp32 tile too large to stage in LDS is stored straight from the fragments.
    DIRECT_EPI = IS_SPLIT_K and C_BYTES > 163840
    # The split-K reduce reads 24-bit packed planes, which only the LDS-staged epilogue writes.
    assert not DIRECT_EPI
    LDS_ELEMS = max(PIPE_BYTES, 0 if DIRECT_EPI else C_BYTES) // DTYPE_BYTES
    assert LDS_ELEMS * DTYPE_BYTES <= 163840
    fx_dtype = fx.BFloat16

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx_dtype, LDS_ELEMS, 16]

    LDG_ASYNC_VEC_SIZE = DMA_BYTES // DTYPE_BYTES
    LDG_A_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_REG_A_COUNT_AS = BLOCK_MK_SIZE // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    LDG_B_X_THREADS_AS = BLOCK_K // LDG_ASYNC_VEC_SIZE
    LDG_REG_B_COUNT_AS = BLOCK_NK_SIZE // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    assert LDG_REG_A_COUNT_AS >= 1
    LDG_WAIT_COUNT = LDG_REG_B_COUNT_AS + LDG_REG_A_COUNT_AS
    assert ((STAGES - 2) * LDG_WAIT_COUNT) < 63

    USE_8WAVE_PIPE = (
        not LOOKAHEAD
        and BLOCK_M_WARPS * BLOCK_N_WARPS == 8
        and WARP_M_STEPS % 2 == 0
        and WARP_N_STEPS % 2 == 0
        and BLOCK_K in (64, 128)
    )
    if LOOKAHEAD:
        assert not USE_8WAVE_PIPE
    _LA, _LB = LDG_REG_A_COUNT_AS, LDG_REG_B_COUNT_AS
    _LA_H, _LB_H = (_LA + 1) // 2, (_LB + 1) // 2
    if DEEP == "b":
        DMA_SLOTS = (
            ("a", tuple(range(0, _LA_H))),
            ("a", tuple(range(_LA_H, _LA))),
            ("b", tuple(range(0, _LB_H))),
            ("b", tuple(range(_LB_H, _LB))),
        )
    elif DEEP == "a":
        DMA_SLOTS = (
            ("b", tuple(range(0, _LB_H))),
            ("b", tuple(range(_LB_H, _LB))),
            ("a", tuple(range(0, _LA_H))),
            ("a", tuple(range(_LA_H, _LA))),
        )
    else:
        DMA_SLOTS = (
            ("b", tuple(range(0, _LB_H))),
            ("a", tuple(range(0, _LA_H))),
            ("b", tuple(range(_LB_H, _LB))),
            ("a", tuple(range(_LA_H, _LA))),
        )
    DMA_SLOT_LENS = tuple(len(sl[1]) for sl in DMA_SLOTS)
    # Hot-loop issue points: slot i issues at k-step DMA_PLACE[i][0], point DMA_PLACE[i][1] (0..3).

    def _slots_at(kk_, pos_):
        return tuple(i_ for i_ in range(len(DMA_SLOTS)) if DMA_PLACE[i_] == (kk_, pos_))

    def _vmem_at(kk_, pos_):
        return sum(DMA_SLOT_LENS[i_] for i_ in _slots_at(kk_, pos_))

    M_BLOCKS = M_PAD // BLOCK_M
    GRID_X = M_BLOCKS * N_BLOCKS
    XQ, XR = GRID_X // 8, GRID_X % 8
    GQ, GR = (GRID_X * SPLIT_K) // 8, (GRID_X * SPLIT_K) % 8
    XCD_REMAP = int(XCD_REMAP)
    # Two-phase split: SK_G workgroups. The first GRID_X each own one tile and run its
    # k-iterations [0, SK_A) in lockstep, as a data-parallel grid would; the other
    # SK_G - GRID_X run the tails [SK_A, KI) of tiles u, u + NTAIL, ... in lockstep rounds,
    # store fp32 partials and set a flag per tile. The owner adds its tail partial and
    # stores bf16, so every element is summed in one fixed order.
    if SK_G:
        assert SPLIT_K == 1
        SK_KI = BLOCK_K_LOOPS
        SK_NT = GRID_X
        SK_NTAIL = SK_G - SK_NT
        assert SK_NTAIL > 0
        SK_R = (SK_NT + SK_NTAIL - 1) // SK_NTAIL
        if not SK_A:
            SK_A = min(range(1, SK_KI), key=lambda a_: max(a_, SK_R * (SK_KI - a_)))
        assert SK_A >= STAGES - 1 and SK_KI - SK_A >= STAGES - 1
        SK_SLOT = BLOCK_M * BLOCK_N
        SK_FLAG_BASE = SK_NT * SK_SLOT
    # FUSED_RQ > 0: the split-K sum runs in the same launch. Every split stores its packed
    # plane, then one flag per (tile, row band); FUSED_RQ row bands per tile are summed by
    # reducer workgroups placed after every producer, so they only wait on workgroups
    # dispatched before them. Each reducer sums splits 0..S-1 in order and clears its flags.
    FUSED = FUSED_RQ > 0
    if FUSED:
        assert IS_SPLIT_K and XCD_REMAP == 2 and SPLIT_K <= 8
        PROD_GRID = GRID_X * SPLIT_K
        R_ROWS = BLOCK_M // FUSED_RQ
        assert R_ROWS * FUSED_RQ == BLOCK_M
        R_XT = BLOCK_N // 4
        R_CHUNKS = R_ROWS * R_XT
        assert R_CHUNKS % BLOCK_THREADS == 0
        R_ITERS = R_CHUNKS // BLOCK_THREADS
        F_BASE = SPLIT_K * M_PAD * n * 3 // 4
        F_MAGIC = _MAGIC ^ 0x00F00000
    # Epilogue vectors: bf16 tiles store 8 elements per thread-iteration, fp32
    # partial tiles 4 (16 B either way).
    OUT_VEC = 4 if IS_SPLIT_K else LDG_VEC_SIZE
    OUT_X_THREADS = BLOCK_N // OUT_VEC
    OUT_TOTAL = BLOCK_MN_SIZE // OUT_VEC
    OUT_ITERS = (OUT_TOTAL + BLOCK_THREADS - 1) // BLOCK_THREADS
    OUT_GUARD = OUT_TOTAL % BLOCK_THREADS != 0

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def hgemm_kernel(
        C: fx.Pointer,
        A: fx.Pointer,
        B: fx.Pointer,
        W: fx.Pointer,
        m: fx.Int32,
    ):
        dtype_ = T.bf16
        acc_init = arith.constant_vector(0.0, T.vec(C_FRAG, T.f32))

        a_rsrc = rsrc_from_ptr(A)
        b_rsrc = rsrc_from_ptr(B)
        c_rsrc = rsrc_from_ptr(C)
        lds = fx.SharedAllocator().allocate(SharedStorage)
        a_lds_ptr = lds.buf.peek().ptr
        b_lds_ptr = a_lds_ptr + AS_ELEMS
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = a_lds_i64 + fx.Int64(AS_ELEMS * DTYPE_BYTES)

        def _lds_a3_ptr(base_i64, elem_off):
            off_i64 = arith.index_cast(T.i64, fx.Index(elem_off) * fx.Index(DTYPE_BYTES))
            return create_llvm_ptr(base_i64 + fx.Int64(off_i64), address_space=3)

        def as_load(stage, row, col, vec_size):
            elem_off = fx.Int64(stage) * (BLOCK_M * BLOCK_K) + fx.Int64(row) * BLOCK_K + fx.Int64(col)
            return fx.ptr_load(a_lds_ptr + elem_off, result_type=fx.Vector.make_type(vec_size, fx_dtype))

        def bs_load(stage, row, col, vec_size):
            elem_off = fx.Int64(stage) * (BLOCK_N * BLOCK_K) + fx.Int64(row) * BLOCK_K + fx.Int64(col)
            return fx.ptr_load(b_lds_ptr + elem_off, result_type=fx.Vector.make_type(vec_size, fx_dtype))

        def cs_ptr(row, col):
            byte_off = (fx.Index(row) * BLOCK_N + fx.Index(col)) * (4 if IS_SPLIT_K else DTYPE_BYTES)
            return create_llvm_ptr(a_lds_i64 + fx.Int64(arith.index_cast(T.i64, byte_off)), address_space=3)

        tid = fx.thread_idx.x
        wid = tid // WARP_SIZE
        w_tid = tid % WARP_SIZE

        pid = fx.block_idx.x
        tile = pid
        if const_expr(XCD_REMAP == 2):
            # Joint (split, tile) -> XCD map over a 1-D grid: XCD x owns a contiguous
            # run of work items, so it touches one K split of a few M blocks.
            x_id = pid % 8
            if const_expr(GR == 0):
                w_lin = x_id * GQ + pid // 8
            else:
                w_lin = x_id * GQ + arith.select(
                    arith.cmpi(arith.CmpIPredicate.ult, fx.Index(x_id), fx.Index(GR)), fx.Index(x_id), fx.Index(GR)
                ) + pid // 8
            tile = fx.Index(w_lin) % GRID_X
        elif const_expr(XCD_REMAP == 1):
            # XCD x owns XQ (+1 when x < XR) contiguous tiles.
            x_id = pid % 8
            if const_expr(XR == 0):
                tile = x_id * XQ + pid // 8
            else:
                tile = x_id * XQ + arith.select(
                    arith.cmpi(arith.CmpIPredicate.ult, fx.Index(x_id), fx.Index(XR)), fx.Index(x_id), fx.Index(XR)
                ) + pid // 8
        if const_expr(GROUP_M > 1 and M_BLOCKS % GROUP_M == 0):
            group_id = tile // (GROUP_M * N_BLOCKS)
            in_group = tile % (GROUP_M * N_BLOCKS)
            block_m_idx = group_id * GROUP_M + in_group % GROUP_M
            block_n_idx = in_group // GROUP_M
        elif const_expr(GROUP_M > 1):
            # The last group holds the M_BLOCKS % GROUP_M leftover rows.
            group_id = fx.Index(tile) // (GROUP_M * N_BLOCKS)
            in_group = fx.Index(tile) % (GROUP_M * N_BLOCKS)
            first_m = group_id * GROUP_M
            is_tail = arith.cmpi(arith.CmpIPredicate.eq, group_id, fx.Index(M_BLOCKS // GROUP_M))
            gsz = arith.select(is_tail, fx.Index(M_BLOCKS % GROUP_M), fx.Index(GROUP_M))
            block_m_idx = first_m + in_group % gsz
            block_n_idx = in_group // gsz
        else:
            block_m_idx = tile // N_BLOCKS
            block_n_idx = tile % N_BLOCKS
        if const_expr(XCD_REMAP == 2):
            ks_idx = fx.Index(w_lin) // GRID_X
        else:
            ks_idx = fx.Index(fx.block_idx.y)
        ks_begin = arith.index_cast(T.i32, ks_idx * ks)

        m_offset = fx.Index(block_m_idx * BLOCK_M)
        n_offset = fx.Index(block_n_idx * BLOCK_N)
        k_blocks16 = fx.Int32(BLOCK_K_BYTES // 16)

        warp_m_idx = wid // BLOCK_N_WARPS * WARP_M
        warp_n_idx = wid % BLOCK_N_WARPS * WARP_N
        ldmatrix_a_m_idx = w_tid % WMMA_M
        ldmatrix_a_k_vec_idx = w_tid // WMMA_M * FRAG
        ldmatrix_b_n_idx = w_tid % WMMA_N
        ldmatrix_b_k_vec_idx = w_tid // WMMA_N * FRAG
        C_FRAGS_LEN = WARP_M_STEPS * WARP_N_STEPS
        c_frags = [acc_init] * C_FRAGS_LEN

        def __barrier(vmcnt=0):
            llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier", "", has_side_effects=True)

        def get_dma_copy_warp_offset():
            return rocdl.readfirstlane(
                T.i64,
                arith.index_cast(T.i64, fx.Index(wid) * arith.constant(WARP_SIZE * DMA_BYTES, index=True)),
            )

        def buffer_load_lds_inline(rsrc, lds_ptr, global_offset):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, global_offset, rsrc],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen sc0 lds",
                "s,v,s",
                has_side_effects=True,
            )

        def ldg_sts_a_async_one(ii, k_offset, write_stage, lds_ptr=None):
            global_tid = BLOCK_THREADS * ii + tid
            m_local_idx = global_tid // LDG_A_X_THREADS_AS
            k_local_idx = global_tid % LDG_A_X_THREADS_AS * LDG_ASYNC_VEC_SIZE
            col_in_bytes = swizzle_xor16(m_local_idx, k_local_idx * DTYPE_BYTES, k_blocks16)
            row_idx = m_offset + fx.Index(m_local_idx)
            safe_row_idx = arith.select(
                arith.cmpi(arith.CmpIPredicate.ult, row_idx, fx.Index(m)), row_idx, fx.Index(0)
            )
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = (safe_row_idx * k + col_idx) * DTYPE_BYTES
            global_offset = arith.index_cast(T.i32, global_offset)
            if const_expr(lds_ptr is None):
                lds_ptr_base = _lds_a3_ptr(a_lds_i64, fx.Index(write_stage) * (BLOCK_M * BLOCK_K))
                lds_ptr = get_element_ptr(lds_ptr_base, warp_offset)
            else:
                lds_ptr = get_element_ptr(lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES)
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
            col_in_bytes = swizzle_xor16(n_local_idx, k_local_idx * DTYPE_BYTES, k_blocks16)
            row_idx = n_offset + fx.Index(n_local_idx)
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = (row_idx * k + col_idx) * DTYPE_BYTES
            global_offset = arith.index_cast(T.i32, global_offset)
            if const_expr(lds_ptr is None):
                lds_ptr_base = _lds_a3_ptr(b_lds_i64, fx.Index(write_stage) * (BLOCK_N * BLOCK_K))
                lds_ptr = get_element_ptr(lds_ptr_base, warp_offset)
            else:
                lds_ptr = get_element_ptr(lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES)
            buffer_load_lds_inline(b_rsrc, lds_ptr, global_offset)
            return lds_ptr

        def ldg_sts_b_async(k_offset, lds_stage):
            lds_ptr = None
            for i in range_constexpr(LDG_REG_B_COUNT_AS):
                lds_ptr = ldg_sts_b_async_one(i, k_offset, lds_stage, lds_ptr if i > 0 else None)

        def load_a_frag(s, m_step, warp_atom_k_idx):
            row = warp_m_idx + m_step * WMMA_M + ldmatrix_a_m_idx
            col_in_bytes = (warp_atom_k_idx + ldmatrix_a_k_vec_idx) * DTYPE_BYTES
            col_in_bytes = swizzle_xor16(row, col_in_bytes, k_blocks16)
            return as_load(s, row, col_in_bytes // DTYPE_BYTES, FRAG)

        def load_b_frag(s, n_step, warp_atom_k_idx):
            row = warp_n_idx + n_step * WMMA_N + ldmatrix_b_n_idx
            col_in_bytes = (warp_atom_k_idx + ldmatrix_b_k_vec_idx) * DTYPE_BYTES
            col_in_bytes = swizzle_xor16(row, col_in_bytes, k_blocks16)
            return bs_load(s, row, col_in_bytes // DTYPE_BYTES, FRAG)

        def ldmatrix_compute_tile_streaming(lds_stage, c_frags, lds_stage_b=None):
            s = fx.Index(lds_stage)
            sbb = s if lds_stage_b is None else fx.Index(lds_stage_b)
            c_new = [cx for cx in c_frags]
            if const_expr(LOOKAHEAD):

                def _frags(kk):
                    wk = kk * WMMA_K
                    bf = [load_b_frag(s, ii, wk) for ii in range_constexpr(WARP_N_STEPS)]
                    af = [load_a_frag(s, ii, wk) for ii in range_constexpr(WARP_M_STEPS)]
                    return af, bf

                cur = _frags(0)
                for kk in range_constexpr(WARP_K_STEPS):
                    a_frags, b_frags = cur
                    if const_expr(kk + 1 < WARP_K_STEPS):
                        cur = _frags(kk + 1)
                    for ii in range_constexpr(WARP_M_STEPS):
                        for jj in range_constexpr(WARP_N_STEPS):
                            c_idx = ii * WARP_N_STEPS + jj
                            c_new[c_idx] = mfma_bf16_16x16x32(a_frags[ii], b_frags[jj], c_new[c_idx])
                return c_new
            for kk in range_constexpr(WARP_K_STEPS):
                warp_atom_k_idx = kk * WMMA_K
                b_frags = [load_b_frag(sbb, ii, warp_atom_k_idx) for ii in range_constexpr(WARP_N_STEPS)]
                a_frags = [load_a_frag(s, ii, warp_atom_k_idx) for ii in range_constexpr(WARP_M_STEPS)]
                rocdl.sched_barrier(0)
                for ii in range_constexpr(WARP_M_STEPS):
                    for jj in range_constexpr(WARP_N_STEPS):
                        c_idx = ii * WARP_N_STEPS + jj
                        c_new[c_idx] = mfma_bf16_16x16x32(a_frags[ii], b_frags[jj], c_new[c_idx])
            return c_new

        def async_copy_ldmatrix_compute_tile_streaming(
            lds_stage, c_frags, k_offset_next_tile, write_stage, lds_stage_b=None, k_off_b=None, write_stage_b=None
        ):
            M_HALF = WARP_M_STEPS // 2
            N_HALF = WARP_N_STEPS // 2
            s = fx.Index(lds_stage)
            sbb = s if lds_stage_b is None else fx.Index(lds_stage_b)
            c_new = [cx for cx in c_frags]
            ptrs = {"a": None, "b": None}
            kofs = {"a": k_offset_next_tile, "b": k_offset_next_tile if k_off_b is None else k_off_b}
            wst = {"a": write_stage, "b": write_stage if write_stage_b is None else write_stage_b}

            def issue_slot(slot):
                which, idxs = DMA_SLOTS[slot]
                fn = ldg_sts_a_async_one if which == "a" else ldg_sts_b_async_one
                for j in range_constexpr(len(idxs)):
                    ptrs[which] = fn(idxs[j], kofs[which], wst[which], ptrs[which])

            def issue_at(kk_, pos_):
                for sl_ in _slots_at(kk_, pos_):
                    issue_slot(sl_)

            for kk in range_constexpr(WARP_K_STEPS):
                wk = kk * WMMA_K
                issue_at(kk, 0)
                b0 = [load_b_frag(sbb, ni, wk) for ni in range_constexpr(N_HALF)]
                a0 = [load_a_frag(s, mi, wk) for mi in range_constexpr(M_HALF)]
                if const_expr(_prio_at(kk)):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_HALF):
                    for ni in range_constexpr(N_HALF):
                        c_idx = mi * WARP_N_STEPS + ni
                        c_new[c_idx] = mfma_bf16_16x16x32(a0[mi], b0[ni], c_new[c_idx])
                if const_expr(_prio_at(kk)):
                    rocdl.s_setprio(0)
                issue_at(kk, 1)
                b1 = [load_b_frag(sbb, N_HALF + ni, wk) for ni in range_constexpr(N_HALF)]
                if const_expr(_prio_at(kk)):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_HALF):
                    for ni in range_constexpr(N_HALF):
                        c_idx = mi * WARP_N_STEPS + N_HALF + ni
                        c_new[c_idx] = mfma_bf16_16x16x32(a0[mi], b1[ni], c_new[c_idx])
                if const_expr(_prio_at(kk)):
                    rocdl.s_setprio(0)
                issue_at(kk, 2)
                a1 = [load_a_frag(s, M_HALF + mi, wk) for mi in range_constexpr(M_HALF)]
                if const_expr(_prio_at(kk)):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_HALF):
                    for ni in range_constexpr(N_HALF):
                        c_idx = (M_HALF + mi) * WARP_N_STEPS + ni
                        c_new[c_idx] = mfma_bf16_16x16x32(a1[mi], b0[ni], c_new[c_idx])
                if const_expr(_prio_at(kk)):
                    rocdl.s_setprio(0)
                issue_at(kk, 3)
                if const_expr(_prio_at(kk)):
                    rocdl.s_setprio(1)
                for mi in range_constexpr(M_HALF):
                    for ni in range_constexpr(N_HALF):
                        c_idx = (M_HALF + mi) * WARP_N_STEPS + N_HALF + ni
                        c_new[c_idx] = mfma_bf16_16x16x32(a1[mi], b1[ni], c_new[c_idx])
                if const_expr(_prio_at(kk)):
                    rocdl.s_setprio(0)
            return c_new

        warp_offset = get_dma_copy_warp_offset()

        def hot_loop_scheduler():
            if const_expr(USE_8WAVE_PIPE):
                M_HALF_S = WARP_M_STEPS // 2
                N_HALF_S = WARP_N_STEPS // 2
                Q_S = M_HALF_S * N_HALF_S
                for ki in range_constexpr(WARP_K_STEPS):
                    if const_expr(_vmem_at(ki, 0) > 0):
                        rocdl.sched_vmem(_vmem_at(ki, 0))
                    rocdl.sched_dsrd(N_HALF_S)
                    rocdl.sched_dsrd(M_HALF_S)
                    rocdl.sched_mfma(Q_S)
                    if const_expr(_vmem_at(ki, 1) > 0):
                        rocdl.sched_vmem(_vmem_at(ki, 1))
                    rocdl.sched_dsrd(N_HALF_S)
                    rocdl.sched_mfma(Q_S)
                    if const_expr(_vmem_at(ki, 2) > 0):
                        rocdl.sched_vmem(_vmem_at(ki, 2))
                    rocdl.sched_dsrd(M_HALF_S)
                    rocdl.sched_mfma(Q_S)
                    if const_expr(_vmem_at(ki, 3) > 0):
                        rocdl.sched_vmem(_vmem_at(ki, 3))
                    rocdl.sched_mfma(Q_S)
            elif const_expr(LOOKAHEAD):
                NRD = WARP_N_STEPS + WARP_M_STEPS
                NMM = WARP_M_STEPS * WARP_N_STEPS
                for i in range_constexpr(LDG_REG_B_COUNT_AS + LDG_REG_A_COUNT_AS):
                    rocdl.sched_vmem(1)
                rocdl.sched_dsrd(NRD)
                for ki in range_constexpr(WARP_K_STEPS):
                    if const_expr(ki + 1 < WARP_K_STEPS):
                        for i in range_constexpr(NRD):
                            rocdl.sched_dsrd(1)
                            rocdl.sched_mfma(1)
                        if const_expr(NMM > NRD):
                            rocdl.sched_mfma(NMM - NRD)
                    else:
                        rocdl.sched_mfma(NMM)
            else:
                for i in range_constexpr(LDG_REG_B_COUNT_AS + LDG_REG_A_COUNT_AS):
                    rocdl.sched_vmem(1)
                for ki in range_constexpr(WARP_K_STEPS):
                    for i in range_constexpr(WARP_N_STEPS + WARP_M_STEPS):
                        rocdl.sched_dsrd(1)
                    for i in range_constexpr(WARP_M_STEPS):
                        rocdl.sched_mfma(WARP_N_STEPS)
            rocdl.sched_barrier(0)

        stmatrix_c_m_vec_idx = w_tid // WMMA_N * C_FRAG
        stmatrix_c_n_idx = w_tid % WMMA_N

        def store_c(c_frags):
            # Epilogue: fragments -> LDS tile (fp32 partials or bf16 result), then
            # 16 B row-major stores of the rows below m.
            if const_expr(DIRECT_EPI):
                row_base_d = ks_idx * fx.Index(m)
                for ii in range_constexpr(WARP_M_STEPS):
                    for kk in range_constexpr(C_FRAG):
                        m_global_idx = m_offset + fx.Index(warp_m_idx + ii * WMMA_M + stmatrix_c_m_vec_idx + kk)
                        cond = arith.cmpi(arith.CmpIPredicate.ult, m_global_idx, fx.Index(m))
                        cond_if = scf.IfOp(_unwrap(cond), results_=[], has_else=False)
                        with ir.InsertionPoint(cond_if.then_block):
                            for jj in range_constexpr(WARP_N_STEPS):
                                val = v_extract(c_frags[ii * WARP_N_STEPS + jj], kk)
                                off = (row_base_d + m_global_idx) * n + n_offset + fx.Index(
                                    warp_n_idx + jj * WMMA_N + stmatrix_c_n_idx
                                )
                                buffer_store(val, c_rsrc, off)
                            scf.YieldOp([])
                return
            gpu.barrier()
            for ii in range_constexpr(WARP_M_STEPS):
                for jj in range_constexpr(WARP_N_STEPS):
                    for kk in range_constexpr(C_FRAG):
                        lds_m_idx = warp_m_idx + ii * WMMA_M + stmatrix_c_m_vec_idx + kk
                        lds_n_idx = warp_n_idx + jj * WMMA_N + stmatrix_c_n_idx
                        val = v_extract(c_frags[ii * WARP_N_STEPS + jj], kk)
                        if const_expr(not IS_SPLIT_K):
                            val = std_arith.TruncFOp(T.bf16, _unwrap(val)).result
                        llvm.StoreOp(_unwrap(val), cs_ptr(lds_m_idx, lds_n_idx))
            gpu.barrier()
            if const_expr(IS_SPLIT_K):
                row_base = ks_idx * fx.Index(m)
            else:
                row_base = fx.Index(0)
            for i in range_constexpr(OUT_ITERS):
                e = BLOCK_THREADS * i + tid
                m_local_idx = e // OUT_X_THREADS
                n_local_idx = e % OUT_X_THREADS * OUT_VEC
                m_global_idx = m_offset + fx.Index(m_local_idx)
                cond = arith.cmpi(arith.CmpIPredicate.ult, m_global_idx, fx.Index(m))
                if const_expr(OUT_GUARD):
                    cond_part = arith.cmpi(arith.CmpIPredicate.ult, fx.Index(e), fx.Index(OUT_TOTAL))
                    cond = std_arith.AndIOp(_unwrap(cond), _unwrap(cond_part)).result
                cond_if = scf.IfOp(_unwrap(cond), results_=[], has_else=False)
                with ir.InsertionPoint(cond_if.then_block):
                    vec = llvm.LoadOp(T.vec(OUT_VEC, T.f32 if IS_SPLIT_K else T.bf16), cs_ptr(m_local_idx, n_local_idx), alignment=16).result
                    off = (row_base + m_global_idx) * n + n_offset + fx.Index(n_local_idx)
                    if const_expr(IS_SPLIT_K):
                        # Planes hold 24-bit packed partials: 3 dwords per 4 values.
                        buffer_store(_pack24(vec), c_rsrc, off // 4 * 3, cpol=_SC01 if FUSED else 0)
                    else:
                        buffer_store(vec, c_rsrc, off)
                    scf.YieldOp([])

        def poll_flag(flag_off, want, act):
            def ld():
                raw = buffer_load(w_rsrc, flag_off, 1, T.i32, cpol=_SC01)
                return fx.Int32(std_arith.SelectOp(_unwrap(act), raw, want).result)

            val = ld()
            polls = fx.Int32(0)
            while (val != fx.Int32(want)) & (polls < fx.Int32(_MAX_POLLS)):
                rocdl_d.s_sleep(1)
                val = ld()
                polls = polls + fx.Int32(1)
            return std_arith.CmpIOp(std_arith.CmpIPredicate.eq, _unwrap(val), want).result

        def sk_tile_mn(t):
            if const_expr(GROUP_M > 1):
                group_id = t // (GROUP_M * N_BLOCKS)
                in_group = t % (GROUP_M * N_BLOCKS)
                first_m = group_id * GROUP_M
                if const_expr(M_BLOCKS % GROUP_M == 0):
                    gsz = fx.Index(GROUP_M)
                else:
                    is_tail = arith.cmpi(arith.CmpIPredicate.eq, group_id, fx.Index(M_BLOCKS // GROUP_M))
                    gsz = fx.Index(arith.select(is_tail, fx.Index(M_BLOCKS % GROUP_M), fx.Index(GROUP_M)))
                return first_m + in_group % gsz, in_group // gsz
            return t // N_BLOCKS, t % N_BLOCKS

        def sk_epilogue(c_frags, owned, sk_tile):
            slot = sk_tile * SK_SLOT
            flag_off = fx.Index(SK_FLAG_BASE) + sk_tile
            want = std_arith.XOrIOp(_i32c(_MAGIC), _to_i32(_unwrap(sk_tile))).result
            # Tail: fp32 partial in fragment order into the tile's slot, then the tile's flag.
            not_owned = std_arith.XOrIOp(owned, _i1c(1)).result
            nown_if = scf.IfOp(not_owned, results_=[], has_else=False)
            with ir.InsertionPoint(nown_if.then_block):
                for f in range_constexpr(C_FRAGS_LEN):
                    buffer_store(_pack24(_unwrap(c_frags[f])), w_rsrc, slot + (fx.Index(tid) + f * BLOCK_THREADS) * 3, cpol=_SC01)
                # Coherent partial stores complete before the barrier ahead of the flag.
                llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "", has_side_effects=True)
                gpu.barrier()
                t0_if = scf.IfOp(_unwrap(arith.cmpi(arith.CmpIPredicate.eq, fx.Index(tid), fx.Index(0))), results_=[], has_else=False)
                with ir.InsertionPoint(t0_if.then_block):
                    buffer_store(want, w_rsrc, flag_off, cpol=_SC01)
                    scf.YieldOp([])
                scf.YieldOp([])
            own_if = scf.IfOp(owned, results_=[], has_else=False)
            with ir.InsertionPoint(own_if.then_block):
                ok = poll_flag(flag_off, want, _i1c(1))
                acc = []
                for f in range_constexpr(C_FRAGS_LEN):
                    part = _unpack24(buffer_load(w_rsrc, slot + (fx.Index(tid) + f * BLOCK_THREADS) * 3, 3, T.i32, cpol=_SC01))
                    acc.append(std_arith.AddFOp(_unwrap(c_frags[f]), part).result)
                gpu.barrier()
                clr_if = scf.IfOp(_unwrap(arith.cmpi(arith.CmpIPredicate.eq, fx.Index(tid), fx.Index(0))), results_=[], has_else=False)
                with ir.InsertionPoint(clr_if.then_block):
                    buffer_store(_i32c(0), w_rsrc, flag_off)
                    scf.YieldOp([])
                nan4 = _unwrap(arith.constant_vector(float("nan"), T.vec(C_FRAG, T.f32)))
                acc = [std_arith.SelectOp(ok, x, nan4).result for x in acc]
                store_c(acc)
                scf.YieldOp([])

        if const_expr(FUSED):
            prod_if = scf.IfOp(
                _unwrap(arith.cmpi(arith.CmpIPredicate.ult, fx.Index(pid), fx.Index(PROD_GRID))),
                results_=[],
                has_else=True,
            )
            prod_ctx = ir.InsertionPoint(prod_if.then_block)
        else:
            prod_ctx = ir.InsertionPoint.current
        with prod_ctx:
            if const_expr(SK_G > 0):
                w_rsrc = rsrc_from_ptr(W)
                # Tails take the lowest workgroup ids, so an owner only waits on workgroups
                # dispatched before it.
                v_i = (fx.Index(pid) + SK_NT) % SK_G
                is_main = _unwrap(arith.cmpi(arith.CmpIPredicate.ult, v_i, fx.Index(SK_NT)))
                u_i = fx.Index(arith.select(is_main, fx.Index(SK_NT), v_i)) - SK_NT
                n_tail = (fx.Index(SK_NT + SK_NTAIL - 1) - u_i) // SK_NTAIL
                npieces = arith.select(is_main, fx.Index(1), n_tail)
            else:
                n_main = BLOCK_K_LOOPS - (STAGES - 1)
            # Pieces are unrolled, each in its own region, so no per-thread address math is
            # hoisted across the main loop.
            for p_static in range_constexpr(SK_R if SK_G > 0 else 1):
              if const_expr(SK_G > 0):
                piece_if = scf.IfOp(
                    _unwrap(arith.cmpi(arith.CmpIPredicate.ult, fx.Index(p_static), npieces)), results_=[], has_else=False
                )
                piece_ctx = ir.InsertionPoint(piece_if.then_block)
              else:
                piece_ctx = ir.InsertionPoint.current
              with piece_ctx:
                if const_expr(SK_G > 0):
                    p_i = fx.Index(p_static)
                    sk_tile = fx.Index(arith.select(is_main, v_i, u_i + p_i * SK_NTAIL))
                    sk_owned = is_main
                    bm_i, bn_i = sk_tile_mn(sk_tile)
                    m_offset = fx.Index(bm_i * BLOCK_M)
                    n_offset = fx.Index(bn_i * BLOCK_N)
                    ks_begin = arith.index_cast(T.i32, fx.Index(arith.select(is_main, fx.Index(0), fx.Index(SK_A * BLOCK_K))))
                    n_main = fx.Index(arith.select(is_main, fx.Index(SK_A - (STAGES - 1)), fx.Index(SK_KI - SK_A - (STAGES - 1))))
                    gpu.barrier()
                if const_expr(DEEP):
                    assert USE_8WAVE_PIPE
                    # Shallow operand's tile i+1 issues before the deep operand's tile i+2, so a
                    # wait that leaves the deep operand's loads in flight sees both tiles i+1.
                    L_DEEP = LDG_REG_B_COUNT_AS if DEEP == "b" else LDG_REG_A_COUNT_AS
                    K_LAST = ks - BLOCK_K
                    ldg_sts_b_async(ks_begin, 0)
                    ldg_sts_a_async(ks_begin, 0)
                    if const_expr(DEEP == "b"):
                        ldg_sts_b_async(ks_begin + BLOCK_K, 1)
                    else:
                        ldg_sts_a_async(ks_begin + BLOCK_K, 1)
                    rocdl.sched_barrier(0)
                    c_frags = [acc_init] * C_FRAGS_LEN
                    zero_i = arith.constant(0, index=True)
                    init_state = [ks_begin, zero_i, zero_i] + c_frags
                    for bki, state in range(0, BLOCK_K_LOOPS - 1, 1, init=init_state):
                        k_offset = state[0]
                        sa = fx.Index(state[1])
                        sb = fx.Index(state[2])
                        c_frags = state[3:]
                        __barrier(L_DEEP)
                        k_next = k_offset + fx.Int32(BLOCK_K)
                        # The last iteration re-loads tile KI-1 into a stage nobody reads.
                        k_deep = fx.Int32(std_arith.MinSIOp(_unwrap(k_offset + fx.Int32(2 * BLOCK_K)), _i32c(K_LAST)).result)
                        if const_expr(DEEP == "b"):
                            c_frags_new = async_copy_ldmatrix_compute_tile_streaming(
                                sa, c_frags, k_next, (sa + 1) % 2, sb, k_deep, (sb + 2) % 3
                            )
                        else:
                            c_frags_new = async_copy_ldmatrix_compute_tile_streaming(
                                sa, c_frags, k_deep, (sa + 2) % 3, sb, k_next, (sb + 1) % 2
                            )
                        hot_loop_scheduler()
                        results = yield [k_next, (sa + 1) % STAGES_A, (sb + 1) % STAGES_B] + c_frags_new
                    sa = fx.Index(results[1])
                    sb = fx.Index(results[2])
                    c_frags = results[3:]
                    __barrier(0)
                    c_frags = ldmatrix_compute_tile_streaming(sa, c_frags, sb)
                    store_c(c_frags)
                else:
                    for s in range_constexpr(STAGES - 1):
                        ldg_sts_b_async(ks_begin + s * BLOCK_K, s)
                        ldg_sts_a_async(ks_begin + s * BLOCK_K, s)
                    rocdl.sched_barrier(0)
                    c_frags = [acc_init] * C_FRAGS_LEN
                    init_state = [ks_begin, arith.constant(0, index=True)] + c_frags
                    for bki, state in range(0, n_main, 1, init=init_state):
                        k_offset = state[0]
                        current_stage = fx.Index(state[1])
                        c_frags = state[2:]
                        next_stage = (current_stage + 1) % STAGES
                        write_stage = (current_stage + STAGES - 1) % STAGES
                        __barrier((STAGES - 2) * LDG_WAIT_COUNT)
                        if const_expr(USE_8WAVE_PIPE):
                            c_frags_new = async_copy_ldmatrix_compute_tile_streaming(
                                current_stage, c_frags, k_offset + (STAGES - 1) * BLOCK_K, write_stage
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
                        __barrier((STAGES - 2 - s) * LDG_WAIT_COUNT)
                        c_frags = ldmatrix_compute_tile_streaming(current_stage, c_frags)
                        current_stage = (current_stage + 1) % STAGES
                    if const_expr(SK_G > 0):
                        sk_epilogue(c_frags, sk_owned, sk_tile)
                        scf.YieldOp([])
                    else:
                        store_c(c_frags)
            if const_expr(FUSED):
                # Coherent plane stores complete before the barrier ahead of the flags.
                llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "", has_side_effects=True)
                gpu.barrier()
                fl_if = scf.IfOp(
                    _unwrap(arith.cmpi(arith.CmpIPredicate.ult, fx.Index(tid), fx.Index(FUSED_RQ))),
                    results_=[],
                    has_else=False,
                )
                with ir.InsertionPoint(fl_if.then_block):
                    site = (fx.Index(block_m_idx) * N_BLOCKS + fx.Index(block_n_idx)) * FUSED_RQ + fx.Index(tid)
                    tag = std_arith.XOrIOp(_i32c(F_MAGIC), _to_i32(_unwrap(ks_idx * _SPLIT_TAG + site))).result
                    buffer_store(tag, c_rsrc, fx.Index(F_BASE) + site * 8 + ks_idx, cpol=_SC01)
                    scf.YieldOp([])
                scf.YieldOp([])
        if const_expr(FUSED):
            with ir.InsertionPoint(prod_if.else_block):
                o_rsrc = rsrc_from_ptr(W)
                r_id = fx.Index(pid) - PROD_GRID
                r_tile = r_id // FUSED_RQ
                r_band = r_id % FUSED_RQ
                r_bm = r_tile // N_BLOCKS
                r_bn = r_tile % N_BLOCKS
                r_fl = fx.Index(F_BASE) + r_id * 8
                r_site = _to_i32(_unwrap(r_id))

                def r_count():
                    v = [buffer_load(c_rsrc, r_fl + h * 4, 4, T.i32, cpol=_SC01) for h in range_constexpr(2)]
                    cnt = None
                    for sp in range_constexpr(SPLIT_K):
                        want = std_arith.XOrIOp(_i32c(F_MAGIC), std_arith.AddIOp(r_site, _i32c(sp * _SPLIT_TAG)).result).result
                        eq = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, v_extract(v[sp // 4], sp % 4), want).result
                        c1 = std_arith.ExtUIOp(T.i32, eq).result
                        cnt = c1 if cnt is None else std_arith.AddIOp(cnt, c1).result
                    return fx.Int32(cnt)

                nready = r_count()
                polls = fx.Int32(0)
                while (nready != fx.Int32(SPLIT_K)) & (polls < fx.Int32(_MAX_POLLS)):
                    rocdl_d.s_sleep(1)
                    nready = r_count()
                    polls = polls + fx.Int32(1)
                r_ok = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, _unwrap(nready), _i32c(SPLIT_K)).result
                # Every wave has seen the flags before any is cleared.
                gpu.barrier()
                clr_if = scf.IfOp(
                    _unwrap(arith.cmpi(arith.CmpIPredicate.ult, fx.Index(tid), fx.Index(SPLIT_K))),
                    results_=[],
                    has_else=False,
                )
                with ir.InsertionPoint(clr_if.then_block):
                    buffer_store(_i32c(0), c_rsrc, r_fl + fx.Index(tid))
                    scf.YieldOp([])
                nan4 = _unwrap(arith.constant_vector(float("nan"), T.vec(4, T.f32)))
                for it in range_constexpr(R_ITERS):
                    ch = fx.Index(tid) + it * BLOCK_THREADS
                    row = r_bm * BLOCK_M + r_band * R_ROWS + ch // R_XT
                    col = r_bn * BLOCK_N + (ch % R_XT) * 4
                    r_if = scf.IfOp(
                        _unwrap(arith.cmpi(arith.CmpIPredicate.ult, row, fx.Index(m))), results_=[], has_else=False
                    )
                    with ir.InsertionPoint(r_if.then_block):
                        off = row * n + col
                        plane = fx.Index(m) * n
                        parts = [
                            _unpack24(buffer_load(c_rsrc, (off + plane * sp) // 4 * 3, 3, T.i32, cpol=_SC01))
                            for sp in range_constexpr(SPLIT_K)
                        ]
                        acc = parts[0]
                        for sp in range_constexpr(1, SPLIT_K):
                            acc = std_arith.AddFOp(_unwrap(acc), _unwrap(parts[sp])).result
                        acc = std_arith.SelectOp(r_ok, acc, nan4).result
                        outv = std_arith.TruncFOp(T.vec(4, T.bf16), _unwrap(acc)).result
                        buffer_store(outv, o_rsrc, off)
                        scf.YieldOp([])
                scf.YieldOp([])

    @flyc.jit
    def launch_hgemm(
        C: fx.Pointer,
        A: fx.Pointer,
        B: fx.Pointer,
        W: fx.Pointer,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        bm = (m + BLOCK_M - 1) // BLOCK_M
        if const_expr(USE_8WAVE_PIPE):
            value_attrs = {
                "rocdl.waves_per_eu": 2,
                "rocdl.flat_work_group_size": f"{BLOCK_THREADS},{BLOCK_THREADS}",
            }
        elif const_expr(WARP_M_STEPS * WARP_N_STEPS >= 32):
            value_attrs = {
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": f"{BLOCK_THREADS},{BLOCK_THREADS}",
            }
        else:
            value_attrs = None
        if const_expr(SK_G > 0):
            grid = (SK_G, 1, 1)
        elif const_expr(FUSED):
            grid = (PROD_GRID + GRID_X * FUSED_RQ, 1, 1)
        elif const_expr(XCD_REMAP == 2):
            grid = (bm * N_BLOCKS * SPLIT_K, 1, 1)
        else:
            grid = (bm * N_BLOCKS, SPLIT_K, 1)
        hgemm_kernel(C, A, B, W, m).launch(
            grid=grid,
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
            value_attrs=value_attrs,
        )

    return launch_hgemm


def _build_skw(W, TM, TN, MT, R, M_VALID=None):
    """Small M in one launch: a workgroup of W waves owns one TMxTN output tile
    and splits the whole K extent W ways. Each wave streams its K slice of A
    and B, whole 128 B lines, through a private R-slot LDS ring (DMA,
    XOR-swizzled 16 B chunks), accumulates in FP32, and the W partials are
    summed in wave order 0..W-1 through LDS before one BF16 rounding. A rows
    at or past m fall outside an m-row buffer descriptor and read as zero."""
    n = N_DIM
    k = K_DIM
    WARP = 64
    THREADS = WARP * W
    FRAG = 8
    LINE = 64
    FR = TM // 16
    assert TM in (16, 32) and TN in (8, 16)
    assert n % TN == 0 and k % (W * LINE) == 0
    NB = n // TN
    assert MT == 1 or NB % 8 == 0
    KW = k // W
    J = KW // LINE
    R = min(R, J)
    DA, DB = TM // 8, TN // 8
    # A row groups of 8 that hold a row below m; the rest are never loaded (their rows
    # feed only output rows that are not stored).
    DAI = DA if M_VALID is None or MT > 1 else min(DA, (M_VALID + 7) // 8)
    DL = DAI + DB
    LB = (TM + TN) * LINE * 2
    WAVE_BYTES = R * LB
    assert FR * WARP * 16 <= WAVE_BYTES
    assert W * WAVE_BYTES <= 160 * 1024

    @fx.struct
    class SkwStorage:
        ops: fx.Array[fx.BFloat16, W * WAVE_BYTES // 2, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def skw_kernel(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, m: fx.Int32):
        b_rsrc = rsrc_from_ptr(B)
        c_rsrc = rsrc_from_ptr(C)
        a_base = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), _unwrap(fx.Int64(fx.ptrtoint(A)))).result
        m_i64 = std_arith.ExtUIOp(T.i64, _to_i32(_unwrap(m))).result
        a_rsrc = rocdl_d.MakeBufferRsrcOp(
            ir.Type.parse("!llvm.ptr<8>"),
            a_base,
            std_arith.ConstantOp(T.i16, ir.IntegerAttr.get(T.i16, 0)).result,
            std_arith.MulIOp(m_i64, _i64c(k * 2)).result,
            _i32c((7 << 12) | (4 << 15)),
        ).result

        lds = fx.SharedAllocator().allocate(SkwStorage)
        ops_i64 = fx.Int64(fx.ptrtoint(lds.ops.peek().ptr))

        tid = fx.thread_idx.x
        wid = tid // WARP
        l = tid % WARP
        pid = fx.block_idx.x
        if const_expr(MT == 1):
            n_tile = pid
            m_tile = 0
        else:
            n_tile = (pid // (8 * MT)) * 8 + pid % 8
            m_tile = (pid // 8) % MT
        n0 = n_tile * TN
        m0 = m_tile * TM

        wave_off = rocdl.readfirstlane(T.i64, arith.index_cast(T.i64, fx.Index(wid) * WAVE_BYTES))
        wave_ptr = get_element_ptr(create_llvm_ptr(ops_i64, address_space=3), wave_off)

        drow = l // 8
        dchunk = (l % 8) ^ drow
        k_lane = fx.Index(wid * KW + dchunk * FRAG)
        a_goff = [arith.index_cast(T.i32, (fx.Index(m0 + d * 8 + drow) * k + k_lane) * 2) for d in range_constexpr(DA)]
        b_goff = [arith.index_cast(T.i32, (fx.Index(n0 + d * 8 + drow) * k + k_lane) * 2) for d in range_constexpr(DB)]

        def dma(rsrc, lds_ptr, goff, imm, pre=""):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, goff, rsrc],
                f"{pre}s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen offset:{imm} sc0 lds",
                "s,v,s",
                has_side_effects=True,
            )

        def issue_line(jj, pre=""):
            sl = jj % R
            for d in range_constexpr(DL):
                is_a = d < DAI
                dd = d if is_a else d - DAI
                lds_off = sl * LB + (0 if is_a else TM * LINE * 2) + dd * 1024
                goff = (a_goff if is_a else b_goff)[dd]
                imm = min(jj * LINE * 2, lds_off)
                rest = jj * LINE * 2 - imm
                if const_expr(rest != 0):
                    goff = std_arith.AddIOp(goff, _i32c(rest)).result
                dma(a_rsrc if is_a else b_rsrc, get_element_ptr(wave_ptr, static_byte_offset=lds_off - imm), goff,
                    imm, pre if d == 0 else "")

        for jj in range_constexpr(R):
            issue_line(jj)

        lr = l % 16
        g = l // 16
        rr = lr % 8
        sw = [(rr * 8 + ((g + 4 * h) ^ rr)) * 16 for h in range(2)]
        a_ptr = [get_element_ptr(wave_ptr, arith.index_cast(T.i64, fx.Index((lr // 8) * 1024 + sw[h])))
                 for h in range_constexpr(2)]
        if const_expr(TN == 16):
            b_ptr = [get_element_ptr(wave_ptr, arith.index_cast(T.i64, fx.Index((lr // 8) * 1024 + sw[h] + TM * LINE * 2)))
                     for h in range_constexpr(2)]
        else:
            b_ptr = [get_element_ptr(wave_ptr, arith.index_cast(T.i64, fx.Index(sw[h] + TM * LINE * 2)))
                     for h in range_constexpr(2)]
        frag_t = T.vec(FRAG, T.bf16)
        acc = [arith.constant_vector(0.0, T.vec(4, T.f32)) for _ in range_constexpr(FR)]
        for jj in range_constexpr(J):
            issued = min(J, jj + R)
            llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({DL * (issued - jj - 1)})", "", has_side_effects=True)
            rocdl.sched_barrier(0)
            sl_off = (jj % R) * LB
            bfs = []
            afs = []
            for h in range_constexpr(2):
                bfs.append(llvm.LoadOp(frag_t, get_element_ptr(b_ptr[h], static_byte_offset=sl_off), alignment=16).result)
                afs.append([
                    llvm.LoadOp(frag_t, get_element_ptr(a_ptr[h], static_byte_offset=sl_off + fr * 2048), alignment=16).result
                    for fr in range_constexpr(FR)
                ])
            if const_expr(jj + R < J):
                issue_line(jj + R, pre="s_waitcnt lgkmcnt(0)\n\t")
            for h in range_constexpr(2):
                for fr in range_constexpr(FR):
                    acc[fr] = mfma_bf16_16x16x32(bfs[h], afs[h][fr], acc[fr])

        def _red_ptr(w, fr):
            off = fx.Index(w) * WAVE_BYTES + fr * WARP * 16 + fx.Index(l) * 16
            return create_llvm_ptr(ops_i64 + fx.Int64(arith.index_cast(T.i64, off)), address_space=3)

        for fr in range_constexpr(FR):
            llvm.StoreOp(_unwrap(acc[fr]), _red_ptr(wid, fr), alignment=16)
        gpu.barrier()
        for fr in range_constexpr(FR):
            a_row = fx.Index(m0 + fr * 16 + lr)
            ok = arith.cmpi(arith.CmpIPredicate.eq, fx.Index(wid), fx.Index(fr % W))
            if const_expr(TN == 8):
                ok = arith.andi(ok, arith.cmpi(arith.CmpIPredicate.ult, fx.Index(g), fx.Index(TN // 4)))
            ok = arith.andi(ok, arith.cmpi(arith.CmpIPredicate.ult, a_row, fx.Index(m)))
            st_if = scf.IfOp(_unwrap(ok), results_=[], has_else=False)
            with ir.InsertionPoint(st_if.then_block):
                s = llvm.LoadOp(T.vec(4, T.f32), _red_ptr(0, fr), alignment=16).result
                for w in range_constexpr(1, W):
                    part = llvm.LoadOp(T.vec(4, T.f32), _red_ptr(w, fr), alignment=16).result
                    s = std_arith.AddFOp(s, part).result
                outv = std_arith.TruncFOp(T.vec(4, T.bf16), s).result
                buffer_store(outv, c_rsrc, a_row * n + fx.Index(n0 + g * 4))
                scf.YieldOp([])

    @flyc.jit
    def launch_skw(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, m: fx.Int32, stream: fx.Stream):
        skw_kernel(C, A, B, m).launch(
            grid=(MT * NB, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        )

    return launch_skw


def _build_reduce(SPLIT_K):
    n = N_DIM
    THREADS = 256
    VEC = 4

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def splitk_reduce_kernel(
        C: fx.Pointer,
        W: fx.Pointer,
        m: fx.Int32,
    ):
        w_rsrc = rsrc_from_ptr(W)
        c_rsrc = rsrc_from_ptr(C)
        e = fx.Index(fx.block_idx.x * THREADS + fx.thread_idx.x)
        total = fx.Index(m) * (n // VEC)
        plane = fx.Index(m) * n
        cond = arith.cmpi(arith.CmpIPredicate.ult, e, total)
        cond_if = scf.IfOp(_unwrap(cond), results_=[], has_else=False)
        with ir.InsertionPoint(cond_if.then_block):
            off = e * VEC
            parts = [_unpack24(buffer_load(w_rsrc, (e + plane // 4 * s) * 3, 3, T.i32)) for s in range_constexpr(SPLIT_K)]
            acc = parts[0]
            for s in range_constexpr(1, SPLIT_K):
                acc = std_arith.AddFOp(_unwrap(acc), _unwrap(parts[s])).result
            outv = std_arith.TruncFOp(T.vec(VEC, T.bf16), _unwrap(acc)).result
            buffer_store(outv, c_rsrc, off)
            scf.YieldOp([])

    @flyc.jit
    def launch_reduce(
        C: fx.Pointer,
        W: fx.Pointer,
        m: fx.Int32,
        stream: fx.Stream,
    ):
        blocks = (m * (n // VEC) + THREADS - 1) // THREADS
        splitk_reduce_kernel(C, W, m).launch(
            grid=(blocks, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch_reduce


_XCDS = 8
_MAGIC = 0x5A17C0DE
_SPLIT_TAG = 1 << 16
_SC01 = 17  # sc0 | sc1: device-coherent access that bypasses the non-coherent caches
# Far above a normal wait: a reducer not released by then writes NaN, so it terminates.
_MAX_POLLS = 1 << 16
_LDS_PAD_BYTES = 84 * 1024
_LDS_PAD_MAX_MA = 3
_LDS_CHUNK_BYTES = 150 * 1024


def _i1c(v):
    return std_arith.ConstantOp(ir.IntegerType.get_signless(1), ir.IntegerAttr.get(ir.IntegerType.get_signless(1), v)).result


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


def _byte_off(elem_off, elem_ty):
    return std_arith.MulIOp(_as_i32(elem_off), fx.arith.constant(elem_ty.width // 8)).result


def _aux32(v):
    return ir.IntegerAttr.get(T.i32, v)


def _bload(res_ty, rsrc, elem_off, aux=0):
    off = _byte_off(elem_off, res_ty.element_type)
    return rocdl_d.RawPtrBufferLoadOp(res_ty, rsrc, off, fx.arith.constant(0), aux=_aux32(aux)).result


def _bstore(data, rsrc, elem_off, aux=0):
    data = fx.arith.unwrap(data)
    dt = data.type
    off = _byte_off(elem_off, dt.element_type if hasattr(dt, "element_type") else dt)
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, off, fx.arith.constant(0), aux=_aux32(aux))


def _pack24(v4f):
    """Round four fp32 values to their top 24 bits (16-bit significand, nearest) and
    pack them into three dwords."""
    vi = _vector.BitCastOp(T.vec(4, T.i32), v4f).result
    x = [std_arith.AddIOp(v_extract(vi, e), _i32c(0x80)).result for e in range(4)]
    shr = lambda a, c: std_arith.ShRUIOp(a, _i32c(c)).result
    shl = lambda a, c: std_arith.ShLIOp(a, _i32c(c)).result
    band = lambda a, c: std_arith.AndIOp(a, _i32c(c)).result
    bor = lambda a, b_: std_arith.OrIOp(a, b_).result
    w0 = bor(shr(x[0], 8), band(shl(x[1], 16), 0xFF000000))
    w1 = bor(shr(x[1], 16), band(shl(x[2], 8), 0xFFFF0000))
    w2 = bor(shr(x[2], 24), band(x[3], 0xFFFFFF00))
    return _vector.FromElementsOp(T.vec(3, T.i32), [w0, w1, w2]).result


def _unpack24(v3i):
    shr = lambda a, c: std_arith.ShRUIOp(a, _i32c(c)).result
    shl = lambda a, c: std_arith.ShLIOp(a, _i32c(c)).result
    band = lambda a, c: std_arith.AndIOp(a, _i32c(c)).result
    bor = lambda a, b_: std_arith.OrIOp(a, b_).result
    w0, w1, w2 = (v_extract(v3i, e) for e in range(3))
    v = [
        shl(w0, 8),
        bor(band(shr(w0, 16), 0xFF00), shl(w1, 16)),
        bor(band(shr(w1, 8), 0xFFFF00), shl(w2, 24)),
        band(w2, 0xFFFFFF00),
    ]
    vi = _vector.FromElementsOp(T.vec(4, T.i32), v).result
    return _vector.BitCastOp(T.vec(4, T.f32), vi).result


def _count_ready_line(rsrc, flag_base, t, splits):
    """Count the set flags of sub-tile t, which share one cache line. Split sp is set
    when its flag holds MAGIC ^ sp * SPLIT_TAG ^ t: unique to that site, so a stale word
    from another site never matches."""
    line = flag_base + t * splits
    loads = [_bload(T.i32x4, rsrc, line + q * 4, _SC01) for q in range(splits // 4)]
    magic_t = std_arith.XOrIOp(fx.arith.constant(_MAGIC), _as_i32(t)).result
    cnt = None
    for sp in range(splits):
        v = _as_i32(Vector(loads[sp // 4])[sp % 4])
        want = std_arith.XOrIOp(magic_t, fx.arith.constant(sp * _SPLIT_TAG)).result
        eq = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, v, want).result
        c = std_arith.ExtUIOp(T.i32, eq).result
        cnt = c if cnt is None else std_arith.AddIOp(cnt, c).result
    return cnt


def _build_sk1l(m, ma, ns, waves, splits, window, red_k):
    """Split-K in one launch: the first `grid` workgroups each own a 16*ma x 16*ns tile and
    one K split, their waves split it again and sum through LDS in wave order, write the
    fp32 partial, then a flag per 16x16 sub-tile. Later workgroups, dispatched once every
    producer is, give `red_k` waves a sub-tile each: await its flags, sum splits 0..S-1 in
    order, round once to bf16, store, clear the flags."""
    n, k = N_DIM, K_DIM
    bm = 16 * ma
    bn = 16 * ns
    assert n % bn == 0
    n_tiles = n // bn
    assert m <= bm
    grid = n_tiles * splits
    kpart = k // splits
    kslice = kpart // waves
    atoms = kslice // 32
    assert atoms * 32 * waves * splits == k
    assert splits % _XCDS == 0 and grid % _XCDS == 0
    depth = min(window, atoms)
    threads = waves * 64
    groups = ma * ns
    n16 = n // 16
    sub = ma * n16
    # From ma 4 up the fp32 partials travel as 24-bit words, 3 dwords per 4 values;
    # below, the packing costs more than the bytes it saves (raced per ma).
    p24 = ma >= 4
    part_numel = splits * sub * (192 if p24 else 256)
    flag_base = part_numel
    ws_numel = part_numel + splits * sub
    red_wgs = (sub + red_k - 1) // red_k
    total_grid = grid + red_wgs

    # Groups summed through LDS per pass, so the wave partials fit.
    gchunk = min(groups, _LDS_CHUNK_BYTES // (waves * 1024))
    chunks = tuple((c0, min(gchunk, groups - c0)) for c0 in range(0, groups, gchunk))
    lds_numel = waves * gchunk * 256
    if ma <= _LDS_PAD_MAX_MA:
        lds_numel = max(lds_numel, _LDS_PAD_BYTES // 4)
    Partials = fx.Array[fx.Float32, lds_numel, 16]

    @flyc.kernel
    def gemm_n1280_k7168_sk1l(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor):
        tid = fx.thread_idx.x
        lane = tid % 64
        wave = tid // 64
        bid = fx.block_idx.x
        w_rsrc = _rsrc(W, ws_numel * 4)
        c_rsrc = _rsrc(C, m * n * 2)
        if bid < fx.Int32(grid):
            xcd_id = bid % _XCDS
            local = bid // _XCDS
            n_tile = local % n_tiles
            s = xcd_id * (splits // _XCDS) + local // n_tiles
            r = lane % 16
            kq = lane // 16
            a_rsrc = _rsrc(A, m * k * 2)
            b_rsrc = _rsrc(B, n * k * 2)
            kbase = s * kpart + wave * kslice + kq * 8
            a_off = [(i * 16 + r) * k + kbase for i in range(ma)]
            b_off = [(n_tile * bn + j * 16 + r) * k + kbase for j in range(ns)]

            def load(s_idx):
                # Issue order raced per ma: A first is faster except at ma 5 and 6.
                if const_expr(ma in (5, 6)):
                    bv = [_bload(T.bf16x8, b_rsrc, b_off[j] + s_idx * 32) for j in range(ns)]
                    av = [_bload(T.bf16x8, a_rsrc, a_off[i] + s_idx * 32) for i in range(ma)]
                else:
                    av = [_bload(T.bf16x8, a_rsrc, a_off[i] + s_idx * 32) for i in range(ma)]
                    bv = [_bload(T.bf16x8, b_rsrc, b_off[j] + s_idx * 32) for j in range(ns)]
                return av, bv

            blgp = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
            acc = [fx.arith.unwrap(fx.constant_vector(0.0, T.f32x4)) for _ in range(groups)]
            win = [load(j) for j in range(depth)]
            if const_expr(ma <= 3):
                # Keep every producer load ahead of the first wait; measured faster only for ma <= 3.
                rocdl.sched_barrier(0)
            for s_idx in range_constexpr(atoms):
                av, bv = win[0]
                if const_expr(s_idx + depth < atoms):
                    win = win[1:] + [load(s_idx + depth)]
                else:
                    win = win[1:]
                for i in range_constexpr(ma):
                    for j in range_constexpr(ns):
                        acc[i * ns + j] = rocdl_d.mfma_f32_16x16x32_bf16(
                            T.f32x4, av[i], bv[j], acc[i * ns + j], 0, 0, blgp
                        ).res

            vec4f = fx.Vector.make_type(4, fx.Float32)
            smem = fx.SharedAllocator()
            part = smem.allocate(Partials).peek().ptr
            for ci in range_constexpr(len(chunks)):
                c0, csz = chunks[ci]
                ctasks = csz * 64
                if const_expr(ci > 0):
                    fx.gpu.barrier()
                for g in range_constexpr(csz):
                    fx.ptr_store(Vector(acc[c0 + g]), part + (wave * csz + g) * 256 + lane * 4)
                fx.gpu.barrier()
                for it in range_constexpr((ctasks + threads - 1) // threads):
                    task = tid + it * threads
                    if task < fx.Int32(ctasks):
                        total = fx.ptr_load(part + task * 4, result_type=vec4f)
                        for w in range_constexpr(1, waves):
                            total = total + fx.ptr_load(part + w * csz * 256 + task * 4, result_type=vec4f)
                        g = task // 64 + c0
                        t = (g // ns) * n16 + n_tile * ns + g % ns
                        if const_expr(p24):
                            _bstore(_pack24(fx.arith.unwrap(total)), w_rsrc, ((s * sub + t) * 64 + task % 64) * 3, _SC01)
                        else:
                            _bstore(total, w_rsrc, ((s * sub + t) * 64 + task % 64) * 4, _SC01)
            # Coherent partial stores must finish before the barrier ahead of the flags.
            rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            if tid < fx.Int32(groups):
                tf = (tid // ns) * n16 + n_tile * ns + tid % ns
                tag = std_arith.XOrIOp(fx.arith.constant(_MAGIC), _as_i32(s * _SPLIT_TAG + tf)).result
                _bstore(tag, w_rsrc, flag_base + tf * splits + s, _SC01)
        else:
            # Waves >= red_k get t >= sub and skip the reduction below.
            t = (bid - grid) * red_k + wave + (wave // red_k) * sub
            if t < fx.Int32(sub):
                nready = fx.Int32(_count_ready_line(w_rsrc, flag_base, t, splits))
                polls = fx.Int32(0)
                while (nready != fx.Int32(splits)) & (polls < fx.Int32(_MAX_POLLS)):
                    # The sleep also keeps the flag loads inside the loop.
                    rocdl_d.s_sleep(1)
                    nready = fx.Int32(_count_ready_line(w_rsrc, flag_base, t, splits))
                    polls = polls + fx.Int32(1)
                idx = t * 64 + lane
                v3 = ir.VectorType.get([3], T.i32)

                def plane(sp):
                    if const_expr(p24):
                        return Vector(_unpack24(_bload(v3, w_rsrc, (sp * sub * 64 + idx) * 3, _SC01)))
                    return Vector(_bload(T.f32x4, w_rsrc, (sp * sub * 64 + idx) * 4, _SC01))

                total = plane(0)
                for sp in range_constexpr(1, splits):
                    total = total + plane(sp)
                ready = std_arith.CmpIOp(
                    std_arith.CmpIPredicate.eq, _as_i32(nready), fx.arith.constant(splits)
                ).result
                nan4 = fx.arith.unwrap(fx.constant_vector(float("nan"), T.f32x4))
                total = Vector(std_arith.SelectOp(ready, fx.arith.unwrap(total), nan4).result)
                cast = total.to(fx.BFloat16)
                row = (t // n16) * 16 + (lane // 16) * 4
                col = (t % n16) * 16 + lane % 16
                for e in range_constexpr(4):
                    _bstore(cast[e], c_rsrc, (row + e) * n + col)
                if lane < fx.Int32(splits):
                    _bstore(0, w_rsrc, flag_base + t * splits + lane)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, W: fx.Tensor, stream: fx.Stream):
        gemm_n1280_k7168_sk1l(A, B, C, W).launch(grid=(total_grid, 1, 1), block=(threads, 1, 1), stream=stream)

    return launch, ws_numel


# (TILE_M, TILE_N, TILE_K, STAGES, SPLIT_K, BM_WARPS, BN_WARPS, XCD_REMAP, GROUP_M, LOOKAHEAD
#  [, SK_G, SK_A[, FUSED_RQ[, DEEP[, DMA_PLACE]]]]); DEEP "a"/"b" gives that operand a third LDS
# stage (prefetch two k-tiles ahead); DMA_PLACE sets each hot-loop DMA slot's (k-step, point); XCD_REMAP 1 permutes tiles over XCDs, 2 maps (split, tile) jointly
# over a 1-D grid; SK_G > 0 runs the two-phase split: one workgroup per tile for k-iterations
# [0, SK_A), the rest for the tails, summed by the tile's owner in a fixed order; FUSED_RQ > 0
# sums the split-K planes in the same launch, FUSED_RQ reducer workgroups per tile
# or ("skw", WAVES, TILE_M, TILE_N, RING)
# or ("sk1l", MA, NS, WAVES, SPLITS, WINDOW, RED_K) keyed by the largest m a row serves;
# raced on MI355X with a cold L2 per call.
_CONFIGS = (
    (8, ("skw", 7, 16, 8, 6)),
    (16, ("sk1l", 1, 5, 7, 16, 7, 2)),
    (32, ("sk1l", 2, 5, 7, 16, 7, 2)),
    (48, ("sk1l", 3, 5, 7, 16, 7, 2)),
    (64, ("sk1l", 4, 5, 7, 16, 7, 2)),
    (80, ("sk1l", 5, 5, 7, 16, 7, 2)),
    (96, ("sk1l", 6, 5, 7, 16, 7, 2)),
    (112, ("sk1l", 7, 5, 7, 16, 7, 4)),
    (1024, (128, 256, 64, 3, 7, 2, 4, 2, 7, False, 0, 0, 4, 0, ((0, 0), (0, 1), (1, 1), (1, 2)))),
    (4096, (128, 256, 64, 3, 1, 2, 4, False, 8, False, 256, 58, 0, 0, ((0, 0), (0, 1), (1, 1), (1, 2)))),
    (12288, (192, 256, 64, 2, 1, 2, 4, False, 8, False, 0, 0, 0, "a", ((0, 0), (0, 1), (1, 1), (1, 2)))),
    (1 << 30, (256, 320, 64, 2, 1, 4, 2, False, 8, False)),
)


def _select(m):
    for limit, cfg in _CONFIGS:
        if m <= limit:
            return cfg
    return _CONFIGS[-1][1]


def _make_launch(m, cfg):
    if cfg[0] == "sk1l":
        _, ma, ns, waves, splits, window, red_k = cfg
        sk1l, ws_numel = _build_sk1l(m, ma, ns, waves, splits, window, red_k)

        def launch_sk1l(a, b, out, ws):
            stream = fx.Stream(torch.cuda.current_stream(a.device).cuda_stream)
            sk1l(a, b, out, ws, stream)

        return launch_sk1l, ws_numel
    if cfg[0] == "skw":
        _, w, tm_s, tn_s, r = cfg
        skw = _build_skw(w, tm_s, tn_s, (m + tm_s - 1) // tm_s, r, m)

        def launch_skw(a, b, out, ws):
            stream = fx.Stream(torch.cuda.current_stream(a.device).cuda_stream)
            skw(ptr_arg(out), ptr_arg(a), ptr_arg(b), m, stream)

        return launch_skw, 0
    tm, tn, tk, stages, split, bmw, bnw, xcd, group_m, lookahead = cfg[:10]
    sk_g = cfg[10] if len(cfg) > 10 else 0
    sk_a = cfg[11] if len(cfg) > 11 else 0
    fused_rq = cfg[12] if len(cfg) > 12 else 0
    deep = cfg[13] if len(cfg) > 13 else 0
    extra = {"DMA_PLACE": cfg[14]} if len(cfg) > 14 else {}
    m_pad = (m + tm - 1) // tm * tm
    gemm = _build_gemm(
        tm, tn, tk, stages, split, bmw, bnw, m_pad, xcd, group_m, lookahead, sk_g, sk_a, fused_rq, deep, **extra
    )
    if fused_rq:

        def launch_fused(a, b, out, ws):
            stream = fx.Stream(torch.cuda.current_stream(a.device).cuda_stream)
            gemm(ptr_arg(ws), ptr_arg(a), ptr_arg(b), ptr_arg(out), m, stream)

        return launch_fused, split * m_pad * N_DIM * 3 // 4 + (m_pad // tm) * (N_DIM // tn) * fused_rq * 8
    if sk_g:

        def launch_sk(a, b, out, ws):
            stream = fx.Stream(torch.cuda.current_stream(a.device).cuda_stream)
            gemm(ptr_arg(out), ptr_arg(a), ptr_arg(b), ptr_arg(ws), m, stream)

        return launch_sk, (m_pad // tm) * (N_DIM // tn) * (tm * tn + 1)
    if split == 1:

        def launch(a, b, out, ws):
            stream = fx.Stream(torch.cuda.current_stream(a.device).cuda_stream)
            gemm(ptr_arg(out), ptr_arg(a), ptr_arg(b), ptr_arg(out), m, stream)

        return launch, 0
    reduce = _build_reduce(split)

    def launch_split(a, b, out, ws):
        stream = fx.Stream(torch.cuda.current_stream(a.device).cuda_stream)
        gemm(ptr_arg(ws), ptr_arg(a), ptr_arg(b), ptr_arg(ws), m, stream)
        reduce(ptr_arg(out), ptr_arg(ws), m, stream)

    return launch_split, split * m * N_DIM * 3 // 4


@functools.cache
def _compile(shape, device):
    m = shape[0]
    assert shape[1] == K_DIM
    return _make_launch(m, _select(m))


def run(*, a, b, trans_b, bias, out_dtype, out):
    assert trans_b and bias is None
    launch, ws_elems = _compile(tuple(a.shape), a.device)
    ws = torch.empty(ws_elems, dtype=torch.float32, device=a.device) if ws_elems else out
    launch(a, b, out, ws)
