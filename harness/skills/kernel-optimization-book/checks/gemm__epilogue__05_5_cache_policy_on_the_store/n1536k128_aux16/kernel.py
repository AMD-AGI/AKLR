# VARIANT of /exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1536_k128/d04dde8be68a2a26.json: C-store / plane aux set to 16, nothing else changed
"""FlyDSL bf16 GEMM out = a @ b^T: aiter's async-LDS FlyDSL HGEMM at split-K 1, so every output
element is summed in one fixed order. The whole K fits one tile; the tile and warp layout are per m.
"""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.compiler import from_c_void_p
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 1536
_K = 128
_XCDS = 8
_C_STORE_SC1 = 16

# m upper bound -> _build_tiled's arguments after m: group_m remaps workgroups to
# tiles per XCD and b_nt loads B non-temporally. Tiles are sized so the grid fills whole rounds of
# workgroups without a mostly idle last one.
_CONFIGS = types.MappingProxyType(
    {
        16: (16, 16, 1, 1, 0, True),
        32: (32, 16, 1, 1, 0, True),
        48: (48, 16, 1, 1, 0, True),
        64: (64, 16, 1, 1, 0, True),
        80: (80, 16, 1, 1, 0, True),
        96: (96, 16, 1, 1, 0, True),
        128: (112, 16, 1, 1, 0, True),
        1024: (32, 192, 1, 4, 4, False),
        2731: (64, 96, 2, 2, 4, False),
        4096: (64, 96, 2, 2, 8, False),
        12288: (128, 128, 2, 2, 16, False, True),
        1 << 30: (128, 192, 2, 2, 8, False, True),
    }
)


def _rsrc(ptr, nbytes):
    addr = fx.Int64(fx.ptrtoint(ptr))
    base = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr"), fx.arith.unwrap(addr)).result
    return rocdl.MakeBufferRsrcOp(
        ir.Type.parse("!llvm.ptr<8>"),
        base,
        fx.arith.unwrap(arith.constant(0, type=T.i16)),
        fx.arith.unwrap(arith.constant(nbytes, type=T.i64)),
        fx.arith.unwrap(arith.constant((7 << 12) | (4 << 15), type=T.i32)),
    ).result


def _ptr(tensor):
    return from_c_void_p(fx.BFloat16, tensor.data_ptr(), assumed_align=16)


def _bstore(data, rsrc, byte_off):
    rocdl_d.RawPtrBufferStoreOp(
        fx.arith.unwrap(data),
        rsrc,
        fx.arith.unwrap(byte_off),
        fx.arith.constant(0),
        aux=ir.IntegerAttr.get(T.i32, _C_STORE_SC1),
    )


@functools.cache
def _launcher(shape, device):
    m = shape[0]
    bound = min(bound for bound in _CONFIGS if m <= bound)
    kernel = _build_tiled(m, *_CONFIGS[bound])
    a_example = torch.empty((m, _K), device=device, dtype=torch.bfloat16)
    b_example = torch.empty((_N, _K), device=device, dtype=torch.bfloat16)
    c_example = torch.empty((m, _N), device=device, dtype=torch.bfloat16)
    # Preload the pointer arguments into SGPRs so the first DMA need not wait on kernarg loads.
    return flyc.compile[{"llvm_options": {"amdgpu-kernarg-preload-count": 6}}](
        kernel,
        _ptr(c_example),
        _ptr(a_example),
        _ptr(b_example),
        fx.Stream(torch.cuda.current_stream(device)),
    )


def _swizzle_xor16(row, col_in_bytes, k_blocks16):
    return col_in_bytes ^ ((row % k_blocks16) * 16)


def _gep(base_ptr, byte_offset=None, static_byte_offset=0):
    base_ptr = fx.arith.unwrap(base_ptr)
    if byte_offset is None:
        dyn, raw = [], [int(static_byte_offset)]
    else:
        dyn, raw = [fx.arith.unwrap(byte_offset)], [-(2**31)]
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, raw, T.i8, None).result


def _build_tiled(
    m, TILE_M, TILE_N, BLOCK_M_WARPS, BLOCK_N_WARPS, GROUP_M, B_NT, C_DIRECT=False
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
    PAIR_N = 2 * WMMA_N
    WARP_K_STEPS = k // WMMA_K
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
    AS_ELEMS = BLOCK_M * k
    # The MFMA operands are swapped so a lane holds consecutive n of one m row; C is staged in LDS
    # at a row stride padded by one store vector, which keeps the vector reads aligned.
    C_STRIDE = BLOCK_N + LDG_VEC_SIZE
    LDS_ELEMS = max(AS_ELEMS + BLOCK_N * k, BLOCK_M * C_STRIDE)
    LDG_ASYNC_VEC_SIZE = DMA_BYTES // DTYPE_BYTES
    LDG_X_THREADS = k // LDG_ASYNC_VEC_SIZE
    assert BLOCK_M * k % (LDG_ASYNC_VEC_SIZE * BLOCK_THREADS) == 0
    assert BLOCK_N * k % (LDG_ASYNC_VEC_SIZE * BLOCK_THREADS) == 0
    LDG_REG_A_COUNT = BLOCK_M * k // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    LDG_REG_B_COUNT = BLOCK_N * k // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    if C_DIRECT:
        # B rows come permuted so a lane's two adjacent n fragments hold contiguous output columns.
        assert WARP_N % PAIR_N == 0 and LDG_VEC_SIZE == 2 * WMMA_C_FRAG_VALUES
        LDS_ELEMS = AS_ELEMS + BLOCK_N * k
    LdsArr = fx.Array[fx.BFloat16, LDS_ELEMS, 16]

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def gemm_n1536_k128_tiled(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer):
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

        def lds_load(base_ptr, row, col):
            elem_off = fx.Int64(row) * k + fx.Int64(col)
            return fx.ptr_load(base_ptr + elem_off, result_type=bf16x8_ty)

        tid = fx.thread_idx.x
        wid = tid // WARP_SIZE
        w_tid = tid % WARP_SIZE
        pid = fx.block_idx.x
        if const_expr(GROUP_M > 0):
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
        else:
            block_m_idx = pid // N_BLOCKS
            block_n_idx = pid % N_BLOCKS
        m_offset = fx.Index(block_m_idx * BLOCK_M)
        n_offset = fx.Index(block_n_idx * BLOCK_N)
        k_blocks16 = fx.Int32(k * DTYPE_BYTES // 16)
        warp_m_idx = wid // BLOCK_N_WARPS * WARP_M
        warp_n_idx = wid % BLOCK_N_WARPS * WARP_N
        ldmatrix_m_idx = w_tid % WMMA_M
        ldmatrix_k_vec_idx = w_tid // WMMA_M * WMMA_FRAG_VALUES
        c_frags = [acc_init] * (WARP_M_STEPS * WARP_N_STEPS)

        def mfma(a_frag, b_frag, c_frag):
            return rocdl.mfma_f32_16x16x32_bf16(
                T.vec(WMMA_C_FRAG_VALUES, T.f32), [b_frag, a_frag, c_frag, 0, 0, 0]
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

        def ldg_sts_async(rsrc, lds_i64, row_offset, loads, bits, permute=False):
            lds_ptr = _gep(
                llvm.IntToPtrOp(
                    ir.Type.parse("!llvm.ptr<3>"), fx.arith.unwrap(lds_i64)
                ).result,
                warp_offset,
            )
            for ii in range_constexpr(loads):
                global_tid = BLOCK_THREADS * ii + tid
                row_local_idx = global_tid // LDG_X_THREADS
                k_local_idx = global_tid % LDG_X_THREADS * LDG_ASYNC_VEC_SIZE
                col_in_bytes = k_local_idx * DTYPE_BYTES
                col_in_bytes = _swizzle_xor16(row_local_idx, col_in_bytes, k_blocks16)
                if const_expr(permute):
                    row_src = (
                        row_local_idx // PAIR_N * PAIR_N
                        + row_local_idx % WMMA_N // WMMA_C_FRAG_VALUES * LDG_VEC_SIZE
                        + row_local_idx % PAIR_N // WMMA_N * WMMA_C_FRAG_VALUES
                        + row_local_idx % WMMA_C_FRAG_VALUES
                    )
                else:
                    row_src = row_local_idx
                row_idx = row_offset + fx.Index(row_src)
                col_idx = fx.Index(col_in_bytes // DTYPE_BYTES)
                global_offset = (row_idx * k + col_idx) * DTYPE_BYTES
                global_offset = arith.index_cast(T.i32, global_offset)
                if const_expr(ii > 0):
                    lds_ptr = _gep(
                        lds_ptr, static_byte_offset=BLOCK_THREADS * DMA_BYTES
                    )
                buffer_load_lds_inline(rsrc, lds_ptr, global_offset, bits)

        def load_frag(base_ptr, row, warp_atom_k_idx):
            col_in_bytes = (warp_atom_k_idx + ldmatrix_k_vec_idx) * DTYPE_BYTES
            col_in_bytes = _swizzle_xor16(row, col_in_bytes, k_blocks16)
            return lds_load(base_ptr, row, col_in_bytes // DTYPE_BYTES)

        # A rows past m fall outside the buffer bound and read zero without memory traffic;
        # they only feed output rows that are never stored.
        ldg_sts_async(a_rsrc, a_lds_i64, m_offset, LDG_REG_A_COUNT, A_BITS)
        ldg_sts_async(b_rsrc, b_lds_i64, n_offset, LDG_REG_B_COUNT, B_BITS, C_DIRECT)
        llvm.InlineAsmOp(
            None, [], "s_waitcnt vmcnt(0)\n\ts_barrier", "", has_side_effects=True
        )
        for kk in range_constexpr(WARP_K_STEPS):
            wk = kk * WMMA_K
            b_frags = [
                load_frag(b_lds_ptr, warp_n_idx + ii * WMMA_N + ldmatrix_m_idx, wk)
                for ii in range_constexpr(WARP_N_STEPS)
            ]
            a_frags = [
                load_frag(a_lds_ptr, warp_m_idx + ii * WMMA_M + ldmatrix_m_idx, wk)
                for ii in range_constexpr(WARP_M_STEPS)
            ]
            rocdl.sched_barrier(0)
            for ii in range_constexpr(WARP_M_STEPS):
                for jj in range_constexpr(WARP_N_STEPS):
                    c_idx = ii * WARP_N_STEPS + jj
                    c_frags[c_idx] = mfma(a_frags[ii], b_frags[jj], c_frags[c_idx])

        if const_expr(C_DIRECT):
            lane_col = w_tid // WMMA_N * LDG_VEC_SIZE
            for ii in range_constexpr(WARP_M_STEPS):
                row = block_m_idx * BLOCK_M + warp_m_idx + ii * WMMA_M + w_tid % WMMA_N
                for p in range_constexpr(WARP_N_STEPS // 2):
                    x = Vector(c_frags[ii * WARP_N_STEPS + 2 * p])
                    y = c_frags[ii * WARP_N_STEPS + 2 * p + 1]
                    cast = x.shuffle(y, list(range(LDG_VEC_SIZE))).to(fx.BFloat16)
                    col = block_n_idx * BLOCK_N + warp_n_idx + p * PAIR_N + lane_col
                    _bstore(cast, c_rsrc, (row * n + col) * DTYPE_BYTES)
        else:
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
                    c_off = m_global * n + block_n_idx * BLOCK_N + n_local
                    _bstore(vec, c_rsrc, c_off * DTYPE_BYTES)

    @flyc.jit
    def launch(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, stream: fx.Stream):
        gemm_n1536_k128_tiled(C, A, B).launch(
            grid=(M_BLOCKS * N_BLOCKS, 1, 1),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
            value_attrs={
                "rocdl.flat_work_group_size": f"{BLOCK_THREADS},{BLOCK_THREADS}"
            },
        )

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("gemm_n1536_k128 expects trans_b=True and no bias")
    launch = _launcher(tuple(a.shape), a.device)
    launch(_ptr(out), _ptr(a), _ptr(b), fx.Stream(torch.cuda.current_stream(a.device)))
