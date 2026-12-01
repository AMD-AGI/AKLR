# VARIANT of /exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n28672_k512/9849ffb29977d6f1.json: C-store / plane aux set to 16, nothing else changed
"""FlyDSL bf16 GEMM out = a @ b^T (trans_b, no bias), one launch per call. Each workgroup DMAs K chunk
by chunk into a ring of XOR-swizzled LDS slots while its waves run MFMAs on the chunks already landed, so
every output sums in one fixed order. Shapes without a configuration fall back to torch.matmul."""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.compiler import from_c_void_p
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 28672
_K = 512
_ELEM_BYTES = 2  # bf16
_TILE_K = 64  # K per LDS chunk: one async DMA group and one wait each
_SLOT_BYTES = 16  # one buffer_load_dwordx4 or ds_read_b128
_SLOT_ELEMS = _SLOT_BYTES // _ELEM_BYTES
_ROW_SLOTS = _TILE_K // _SLOT_ELEMS
_LDS_BYTES = 163840
_VMCNT_MAX = 63
_SC1 = 16  # C store cache policy sc1

_CONFIGS = types.MappingProxyType(
    {
        1: (16, 64, 1, 2, 5, 0),
        2: (16, 64, 1, 2, 5, 0),
        4: (16, 64, 1, 2, 5, 0),
        8: (16, 64, 1, 2, 5, 0),
        16: (16, 64, 1, 2, 5, 0),
        32: (32, 64, 2, 1, 5, 0),
        64: (64, 128, 4, 2, 4, 0),
        128: (128, 128, 4, 2, 4, _SC1),
    }
)


def _rsrc(ptr, nbytes):
    """Buffer resource whose accesses past nbytes read 0 and drop stores."""
    return rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(ptr, nbytes))


def _bstore(data, rsrc, elem_off, aux=0):
    data = fx.arith.unwrap(data)
    off = fx.arith.unwrap(elem_off * (data.type.element_type.width // 8))
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, off, fx.arith.constant(0), aux=ir.IntegerAttr.get(T.i32, aux))


def _ptr(tensor):
    return from_c_void_p(fx.BFloat16, tensor.data_ptr(), assumed_align=16)


@functools.cache
def _launcher(m, device):
    cfg = _CONFIGS.get(m)
    if cfg is None:
        return None
    launch = _build_tile(m, *cfg)
    c_ex = torch.empty((m, _N), device=device, dtype=torch.bfloat16)
    a_ex = torch.empty((m, _K), device=device, dtype=torch.bfloat16)
    b_ex = torch.empty((_N, _K), device=device, dtype=torch.bfloat16)
    compiled = flyc.compile(
        launch, _ptr(c_ex), _ptr(a_ex), _ptr(b_ex), fx.Stream(torch.cuda.current_stream(device))
    )

    def call(a, b, out):
        compiled(_ptr(out), _ptr(a), _ptr(b), fx.Stream(torch.cuda.current_stream(a.device)))

    return call


def _gep(base_ptr, byte_offset):
    if isinstance(byte_offset, int):
        return llvm.GEPOp(base_ptr.type, base_ptr, [], [byte_offset], T.i8, None).result
    off = fx.arith.unwrap(byte_offset)
    return llvm.GEPOp(base_ptr.type, base_ptr, [off], [-(2**31)], T.i8, None).result


def _swz(row):
    """XOR key of a tile row's 16 B slots: row pairs share a key, so one ds_read_b128 pass spans all banks."""
    return (row // 2) % _ROW_SLOTS


def _build_tile(m, TILE_M, TILE_N, WAVES_M, WAVES_N, STAGES, C_AUX):
    """Ring of STAGES LDS chunk slots; a slot is refilled once a barrier follows its chunk's last read."""
    n, k = _N, _K
    CHUNKS = k // _TILE_K
    assert STAGES < CHUNKS
    THREADS = WAVES_M * WAVES_N * 64
    WARP_M = TILE_M // WAVES_M
    WARP_N = TILE_N // WAVES_N
    M_STEPS = WARP_M // 16
    N_STEPS = WARP_N // 16
    assert M_STEPS >= 1 and N_STEPS % 2 == 0 and WARP_N % 32 == 0 and n % TILE_N == 0
    assert m <= TILE_M
    ROW_BYTES = _TILE_K * _ELEM_BYTES
    A_BYTES = TILE_M * ROW_BYTES
    B_BYTES = TILE_N * ROW_BYTES
    CHUNK_BYTES = A_BYTES + B_BYTES
    LDS_TOTAL = STAGES * CHUNK_BYTES
    assert LDS_TOTAL <= _LDS_BYTES
    DMA_PER_WAVE = 64 * _SLOT_BYTES
    DMA_PER_PASS = WAVES_M * WAVES_N * DMA_PER_WAVE
    A_DMAS = A_BYTES // DMA_PER_PASS
    B_DMAS = B_BYTES // DMA_PER_PASS
    assert A_DMAS * DMA_PER_PASS == A_BYTES and B_DMAS * DMA_PER_PASS == B_BYTES
    PER_CHUNK = A_DMAS + B_DMAS
    assert (STAGES - 1) * PER_CHUNK <= _VMCNT_MAX
    Lds = fx.Array[fx.Float32, LDS_TOTAL // 4, 16]
    ROWS_PER_PASS = THREADS // _ROW_SLOTS

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n28672_k512_tile(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer):
        tid = fx.thread_idx.x
        lane = tid % 64
        wid = tid // 64
        bn = fx.block_idx.x
        a_rsrc = fx.arith.unwrap(_rsrc(A, m * k * _ELEM_BYTES))
        b_rsrc = fx.arith.unwrap(_rsrc(B, n * k * _ELEM_BYTES))
        c_rsrc = _rsrc(C, m * n * _ELEM_BYTES)

        lds = fx.SharedAllocator().allocate(Lds).peek().ptr
        lds_base = fx.to_llvm_ptr(lds)
        wave_base = _gep(lds_base, rocdl.readfirstlane(T.i64, fx.Int64(wid * DMA_PER_WAVE)))
        asm_a = "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen sc0 lds"
        asm_b = "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen nt lds"  # B is streamed once

        r = lane % 16
        kq = lane // 16
        wm = wid // WAVES_N * WARP_M
        wn = wid % WAVES_N * WARP_N

        drow = tid // _ROW_SLOTS
        dslot = tid % _ROW_SLOTS
        a_goff = []
        for p in range_constexpr(A_DMAS):
            lrow = p * ROWS_PER_PASS + drow
            row = lrow
            if const_expr(TILE_M > m):
                row = (row < fx.Int32(m)).select(row, fx.Int32(0))
            a_goff.append((row * k + (dslot ^ _swz(lrow)) * _SLOT_ELEMS) * _ELEM_BYTES)
        b_goff = []
        for p in range_constexpr(B_DMAS):
            lrow = p * ROWS_PER_PASS + drow
            # B rows are permuted so a lane's results of an MFMA pair are 8 adjacent columns: one 16 B store.
            x = lrow % 32
            tcol = (lrow - x) + ((x // 4) % 4) * 8 + (x // 16) * 4 + x % 4
            b_goff.append(((bn * TILE_N + tcol) * k + (dslot ^ _swz(lrow)) * _SLOT_ELEMS) * _ELEM_BYTES)

        def issue(rsrc, sb, goff, asm):
            args = [_gep(wave_base, sb), fx.arith.unwrap(goff), rsrc]
            llvm.InlineAsmOp(None, args, asm, "s,v,s", has_side_effects=True)

        def issue_chunk(c):
            base = (c % STAGES) * CHUNK_BYTES
            for p in range_constexpr(A_DMAS):
                issue(a_rsrc, base + p * DMA_PER_PASS, a_goff[p] + c * ROW_BYTES, asm_a)
            for p in range_constexpr(B_DMAS):
                issue(b_rsrc, base + A_BYTES + p * DMA_PER_PASS, b_goff[p] + c * ROW_BYTES, asm_b)

        for c in range_constexpr(STAGES - 1):
            issue_chunk(c)

        a_fo = []
        b_fo = []
        for h in range_constexpr(2):
            a_fo.append(
                [
                    fx.Int64(
                        (wm + i * 16 + r) * ROW_BYTES + ((h * 4 + kq) ^ _swz(wm + i * 16 + r)) * _SLOT_BYTES
                    )
                    for i in range(M_STEPS)
                ]
            )
            b_fo.append(
                [
                    fx.Int64(
                        A_BYTES
                        + (wn + j * 16 + r) * ROW_BYTES
                        + ((h * 4 + kq) ^ _swz(wn + j * 16 + r)) * _SLOT_BYTES
                    )
                    for j in range(N_STEPS)
                ]
            )

        def frag(off, c):
            p = _gep(lds_base, off + (c % STAGES) * CHUNK_BYTES)
            return llvm.LoadOp(T.bf16x8, p, alignment=16).result

        def wait_barrier(cnt):  # lgkmcnt(0): a ring slot is rewritten after this barrier
            llvm.InlineAsmOp(
                None,
                [],
                f"s_waitcnt lgkmcnt(0)\n\ts_waitcnt vmcnt({cnt})\n\ts_barrier",
                "~{memory}",
                has_side_effects=True,
            )

        blgp = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
        acc = [fx.arith.unwrap(fx.constant_vector(0.0, T.f32x4)) for _ in range(M_STEPS * N_STEPS)]

        def reads(c, h):
            bf = [frag(b_fo[h][j], c) for j in range(N_STEPS)]
            return bf, [frag(a_fo[h][i], c) for i in range(M_STEPS)]

        def mma(fr):
            bf, af = fr
            for i in range_constexpr(M_STEPS):
                for j in range_constexpr(N_STEPS):
                    acc[i * N_STEPS + j] = rocdl_d.mfma_f32_16x16x32_bf16(
                        T.f32x4, bf[j], af[i], acc[i * N_STEPS + j], 0, 0, blgp
                    ).res

        def barrier_for(c):
            rocdl.sched_barrier(0)
            # Chunks c..min(c+STAGES-2, last) are in flight; chunk c+STAGES-1 reuses chunk c-1's slot.
            wait_barrier((min(c + STAGES - 2, CHUNKS - 1) - c) * PER_CHUNK)
            if const_expr(c + STAGES - 1 < CHUNKS):
                issue_chunk(c + STAGES - 1)
            rocdl.sched_barrier(0)

        for c in range_constexpr(CHUNKS):
            barrier_for(c)
            fr = [reads(c, h) for h in range(2)]
            for h in range_constexpr(2):
                mma(fr[h])

        # Rows >= m fall past the C descriptor's num_records, so the store drops them.
        for i in range_constexpr(M_STEPS):
            for p in range_constexpr(N_STEPS // 2):
                lo = Vector(acc[i * N_STEPS + 2 * p]).to(fx.BFloat16)
                v8 = lo.shuffle(Vector(acc[i * N_STEPS + 2 * p + 1]).to(fx.BFloat16), list(range(8)))
                row = wm + i * 16 + r
                col = bn * TILE_N + wn + p * 32 + kq * 8
                _bstore(v8, c_rsrc, row * n + col, 16)

    @flyc.jit
    def launch(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, stream: fx.Stream):
        gemm_n28672_k512_tile(C, A, B).launch(
            grid=(n // TILE_N, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        )

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    call = None
    if (
        trans_b
        and bias is None
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and a.is_contiguous()
        and b.is_contiguous()
        and out.is_contiguous()
        and tuple(b.shape) == (_N, _K)
    ):
        call = _launcher(a.shape[0], a.device)
    if call is None:
        torch.matmul(a, b.t() if trans_b else b, out=out)
        if bias is not None:
            out.add_(bias)
        return
    call(a, b, out)
