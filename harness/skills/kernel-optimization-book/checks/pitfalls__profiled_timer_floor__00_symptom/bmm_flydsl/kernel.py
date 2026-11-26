"""FlyDSL batched bf16 GEMM out[i] = a[i] @ b[i]^T, each output summed in one fixed order. A workgroup DMAs
its tile's whole K into LDS in K panels, waited on in two groups so the first half's MFMAs overlap the rest.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as arith_d
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.compiler import from_c_void_p
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 128
_K = 512
_C_STORE_SC1 = 16

_K_PANELS = 8
_WAIT_PANELS = (_K_PANELS // 2, _K_PANELS)
_SCHED_MFMA = 0x008
_SCHED_DS_READ = 0x100

# (TILE_M, TILE_N, BLOCK_M_WARPS, BLOCK_N_WARPS, B_NT, DMA waves, LDS-read schedule); waves past the compute
# waves only issue DMAs. Four waves sharing LDS read bandwidth "pipe" their reads instead of hoisting them.
_TINY = (16, 16, 1, 1, False, 2, "hoist")
_SMALL = (16, 32, 1, 2, False, 2, "hoist")
_LARGE = (32, 32, 2, 2, False, 4, "pipe")
_ROUND_WGS = 256


def _pick(batch, m):
    for tier in (_TINY, _SMALL):
        if batch * -(-m // tier[0]) * (_N // tier[1]) <= _ROUND_WGS:
            return tier
    return _LARGE


def _rsrc(ptr, byte_off, nbytes):
    addr = fx.Int64(fx.ptrtoint(ptr)) + byte_off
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
def _launcher(batch, m, device):
    kernel = _build_tiled(batch, m, *_pick(batch, m))
    a_example = torch.empty((batch, m, _K), device=device, dtype=torch.bfloat16)
    b_example = torch.empty((batch, _N, _K), device=device, dtype=torch.bfloat16)
    c_example = torch.empty((batch, m, _N), device=device, dtype=torch.bfloat16)
    # Preload the pointer arguments into SGPRs so the first DMA need not wait on kernarg loads.
    return flyc.compile[{"llvm_options": {"amdgpu-kernarg-preload-count": 6}}](
        kernel,
        _ptr(c_example),
        _ptr(a_example),
        _ptr(b_example),
        fx.Stream(torch.cuda.current_stream(device)),
    )


def _gep(base_ptr, byte_offset):
    base_ptr = fx.arith.unwrap(base_ptr)
    dyn, raw = [fx.arith.unwrap(byte_offset)], [-(2**31)]
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, raw, T.i8, None).result


def _build_tiled(
    batch, m, TILE_M, TILE_N, BLOCK_M_WARPS, BLOCK_N_WARPS, B_NT, DMA_WAVES, SCHED
):
    n, k = _N, _K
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
    WARP_K_STEPS = k // WMMA_K
    COMPUTE_WAVES = BLOCK_M_WARPS * BLOCK_N_WARPS
    assert DMA_WAVES >= COMPUTE_WAVES
    BLOCK_THREADS = DMA_WAVES * WARP_SIZE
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
    AS_ELEMS = BLOCK_M * k
    LDS_ELEMS = AS_ELEMS + BLOCK_N * k
    LDG_ASYNC_VEC_SIZE = DMA_BYTES // DTYPE_BYTES
    assert BLOCK_M * k % (LDG_ASYNC_VEC_SIZE * BLOCK_THREADS) == 0
    assert BLOCK_N * k % (LDG_ASYNC_VEC_SIZE * BLOCK_THREADS) == 0
    LDG_REG_A_COUNT = BLOCK_M * k // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    LDG_REG_B_COUNT = BLOCK_N * k // LDG_ASYNC_VEC_SIZE // BLOCK_THREADS
    assert WARP_K_STEPS % _K_PANELS == 0
    K_STEPS_PER_STAGE = WARP_K_STEPS // _K_PANELS
    RB = k * DTYPE_BYTES // _K_PANELS
    CH = RB // DMA_BYTES
    assert WMMA_M % CH == 0
    rounds = []
    for kind, rows, count in (
        (0, BLOCK_M, LDG_REG_A_COUNT),
        (1, BLOCK_N, LDG_REG_B_COUNT),
    ):
        stage_chunks = rows * CH
        for r in range(count):
            first = r * BLOCK_THREADS // stage_chunks
            last = ((r + 1) * BLOCK_THREADS - 1) // stage_chunks
            rounds.append((first, kind, r, last))
    rounds.sort()
    ROUND_ORDER = [(kind, r) for _, kind, r, _ in rounds]
    for p_hi in _WAIT_PANELS:
        assert all(
            not (first < p_hi <= last) for first, _, _, last in rounds
        ), "a DMA round straddles a wait"
    WAIT_COUNT = {
        p_hi: sum(1 for first, _, _, _ in rounds if first >= p_hi)
        for p_hi in _WAIT_PANELS
    }
    LdsArr = fx.Array[fx.BFloat16, LDS_ELEMS, 16]
    A_BATCH_BYTES = m * k * DTYPE_BYTES
    B_BATCH_BYTES = n * k * DTYPE_BYTES
    C_BATCH_BYTES = m * n * DTYPE_BYTES
    assert batch * max(A_BATCH_BYTES, B_BATCH_BYTES, C_BATCH_BYTES) < 2**31

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def bmm_n128_k512_tiled(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer):
        acc_init = arith.constant_vector(0.0, T.vec(WMMA_C_FRAG_VALUES, T.f32))
        bf16x8_ty = fx.Vector.make_type(LDG_VEC_SIZE, fx.BFloat16)
        block_n_idx = fx.block_idx.x
        block_m_idx = fx.block_idx.y
        batch_idx = fx.block_idx.z

        def batch_off(nbytes):
            # Batch offsets fit in 32 bits (asserted above); zero-extend them to the 64-bit base.
            prod = fx.arith.unwrap(batch_idx * nbytes)
            return fx.Int64(arith_d.ExtUIOp(T.i64, prod).result)

        a_rsrc = _rsrc(A, batch_off(A_BATCH_BYTES), A_BATCH_BYTES)
        b_rsrc = _rsrc(B, batch_off(B_BATCH_BYTES), B_BATCH_BYTES)
        c_rsrc = _rsrc(C, batch_off(C_BATCH_BYTES), C_BATCH_BYTES)
        lds_base = fx.SharedAllocator().allocate(LdsArr).peek().ptr
        a_lds_ptr = lds_base
        b_lds_ptr = lds_base + AS_ELEMS
        a_lds_i64 = fx.Int64(fx.ptrtoint(a_lds_ptr))
        b_lds_i64 = a_lds_i64 + fx.Int64(AS_ELEMS * DTYPE_BYTES)

        tid = fx.thread_idx.x
        wid = tid // WARP_SIZE
        w_tid = tid % WARP_SIZE
        m_offset = fx.Index(block_m_idx * BLOCK_M)
        n_offset = fx.Index(block_n_idx * BLOCK_N)
        warp_m_idx = wid // BLOCK_N_WARPS * WARP_M
        warp_n_idx = wid % BLOCK_N_WARPS * WARP_N
        ldmatrix_m_idx = w_tid % WMMA_M
        ldmatrix_k_vec_idx = w_tid // WMMA_M * WMMA_FRAG_VALUES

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

        def swz_key(row):
            # Chunk XOR key: spreads the rows of one fragment read over distinct bank slots.
            return (row // (WMMA_M // CH)) % CH

        def dma_round(rsrc, lds_i64, rows, row_offset, r, bits):
            # Thread t moves chunk r*BLOCK_THREADS + t of the [panel][row][chunk] region: contiguous LDS.
            f = BLOCK_THREADS * r + tid
            st = f // (rows * CH)
            row_local_idx = f // CH % rows
            chunk = f % CH
            g_chunk = chunk ^ swz_key(row_local_idx)
            global_offset = (
                (row_offset + fx.Index(row_local_idx)) * (k * DTYPE_BYTES)
                + fx.Index(g_chunk * DMA_BYTES)
                + fx.Index(st * RB)
            )
            global_offset = arith.index_cast(T.i32, global_offset)
            lds_ptr = _gep(
                llvm.IntToPtrOp(
                    ir.Type.parse("!llvm.ptr<3>"),
                    fx.arith.unwrap(lds_i64 + fx.Int64(r * BLOCK_THREADS * DMA_BYTES)),
                ).result,
                warp_offset,
            )
            buffer_load_lds_inline(rsrc, lds_ptr, global_offset, bits)

        def load_frag(region_ptr, rows, row, kk):
            stage = kk // K_STEPS_PER_STAGE
            kin = kk % K_STEPS_PER_STAGE * WMMA_K + ldmatrix_k_vec_idx
            q = kin * DTYPE_BYTES // DMA_BYTES
            byte_off = stage * rows * RB + row * RB + (q ^ swz_key(row)) * DMA_BYTES
            return fx.ptr_load(
                region_ptr + fx.Int64(byte_off // DTYPE_BYTES), result_type=bf16x8_ty
            )

        # A rows past m fall outside this batch's buffer bound and read zero; they only feed
        # output rows that are never stored.
        for kind, r in ROUND_ORDER:
            if const_expr(kind == 0):
                dma_round(a_rsrc, a_lds_i64, BLOCK_M, m_offset, r, A_BITS)
            else:
                dma_round(b_rsrc, b_lds_i64, BLOCK_N, n_offset, r, B_BITS)

        def wait_group(p_hi):
            rocdl.sched_barrier(0)
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt vmcnt({WAIT_COUNT[p_hi]})\n\ts_barrier",
                "",
                has_side_effects=True,
            )
            rocdl.sched_barrier(0)

        def compute_path():
            c_frags = [acc_init] * (WARP_M_STEPS * WARP_N_STEPS)
            p_lo = 0
            for p_hi in _WAIT_PANELS:
                wait_group(p_hi)
                frags = []
                for kk in range_constexpr(
                    p_lo * K_STEPS_PER_STAGE, p_hi * K_STEPS_PER_STAGE
                ):
                    b_frags = [
                        load_frag(
                            b_lds_ptr,
                            BLOCK_N,
                            warp_n_idx + ii * WMMA_N + ldmatrix_m_idx,
                            kk,
                        )
                        for ii in range_constexpr(WARP_N_STEPS)
                    ]
                    a_frags = [
                        load_frag(
                            a_lds_ptr,
                            BLOCK_M,
                            warp_m_idx + ii * WMMA_M + ldmatrix_m_idx,
                            kk,
                        )
                        for ii in range_constexpr(WARP_M_STEPS)
                    ]
                    frags.append((a_frags, b_frags))
                if const_expr(SCHED == "hoist"):
                    rocdl.sched_barrier(0)
                for a_frags, b_frags in frags:
                    for ii in range_constexpr(WARP_M_STEPS):
                        for jj in range_constexpr(WARP_N_STEPS):
                            c_idx = ii * WARP_N_STEPS + jj
                            c_frags[c_idx] = mfma(
                                a_frags[ii], b_frags[jj], c_frags[c_idx]
                            )
                if const_expr(SCHED == "pipe"):
                    # Keep a fixed lead of half the group's LDS reads without queueing them all at once.
                    n_reads = len(frags) * (WARP_M_STEPS + WARP_N_STEPS)
                    n_mfma = len(frags) * WARP_M_STEPS * WARP_N_STEPS
                    rocdl.sched_group_barrier(_SCHED_DS_READ, n_reads // 2, 0)
                    for _ in range_constexpr(n_mfma // 2):
                        rocdl.sched_group_barrier(_SCHED_MFMA, 1, 0)
                        rocdl.sched_group_barrier(_SCHED_DS_READ, n_reads // n_mfma, 0)
                    rocdl.sched_group_barrier(_SCHED_MFMA, n_mfma // 2, 0)
                    rocdl.sched_barrier(0)
                p_lo = p_hi
            # The operands are swapped, so each lane holds consecutive n of one row m: one vector store.
            c_m_idx = w_tid % WMMA_N
            c_n_vec_idx = w_tid // WMMA_N * WMMA_C_FRAG_VALUES
            for ii in range_constexpr(WARP_M_STEPS):
                m_global = block_m_idx * BLOCK_M + warp_m_idx + ii * WMMA_M + c_m_idx
                if m_global < fx.Int32(m):
                    for jj in range_constexpr(WARP_N_STEPS):
                        cast = Vector(c_frags[ii * WARP_N_STEPS + jj]).to(fx.BFloat16)
                        n_global = (
                            block_n_idx * BLOCK_N
                            + warp_n_idx
                            + jj * WMMA_N
                            + c_n_vec_idx
                        )
                        _bstore(cast, c_rsrc, (m_global * n + n_global) * DTYPE_BYTES)

        def dma_only_path():
            for p_hi in _WAIT_PANELS:
                wait_group(p_hi)

        if const_expr(DMA_WAVES == COMPUTE_WAVES):
            compute_path()
        else:
            wid_u = rocdl.readfirstlane(T.i32, arith.index_cast(T.i32, fx.Index(wid)))
            if fx.Int32(wid_u) < fx.Int32(COMPUTE_WAVES):
                compute_path()
            else:
                dma_only_path()

    @flyc.jit
    def launch(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, stream: fx.Stream):
        bmm_n128_k512_tiled(C, A, B).launch(
            grid=(N_BLOCKS, M_BLOCKS, batch),
            block=(BLOCK_THREADS, 1, 1),
            stream=stream,
            value_attrs={
                "rocdl.flat_work_group_size": f"{BLOCK_THREADS},{BLOCK_THREADS}"
            },
        )

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("bmm_n128_k512 expects trans_b=True and no bias")
    launch = _launcher(a.shape[0], a.shape[1], a.device)
    launch(_ptr(out), _ptr(a), _ptr(b), fx.Stream(torch.cuda.current_stream(a.device)))
