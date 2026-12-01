# VARIANT of /exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n7168_k512/862651698bc1ad5b.json: C-store / plane aux set to 16, nothing else changed
"""FlyDSL bf16 GEMM out = a @ b^T, one deterministic launch per call: each workgroup DMAs the whole of K
for its tile into XOR-swizzled LDS up front, then its waves run MFMAs chunk by chunk as each chunk lands."""

import functools
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 7168
_K = 512
_TILE_K = 64  # K per LDS chunk: one async DMA group and one wait each
_LDS_BYTES = 163840
_VMCNT_MAX = 63

# m upper bound -> (TILE_M, TILE_N, waves along M, waves along N, paired 16 B C stores)
_CONFIGS = types.MappingProxyType(
    {
        16: (16, 64, 1, 2, True),
        32: (32, 32, 2, 2, False),
        64: (32, 64, 1, 2, True),
        128: (64, 64, 4, 2, True),
    }
)
_C_AUX = 16  # sc1 (gfx950 CPol bit 4) on C stores shortens the store tail at the end of the kernel


def _bstore(data, rsrc, elem_off):
    data = fx.arith.unwrap(data)
    off = fx.arith.unwrap(elem_off * (data.type.element_type.width // 8))
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, off, fx.arith.constant(0), aux=ir.IntegerAttr.get(T.i32, _C_AUX))


def _gep(base_ptr, byte_offset):
    if isinstance(byte_offset, int):
        return llvm.GEPOp(base_ptr.type, base_ptr, [], [byte_offset], T.i8, None).result
    off = fx.arith.unwrap(byte_offset)
    return llvm.GEPOp(base_ptr.type, base_ptr, [off], [-(2**31)], T.i8, None).result


def _ptr_rsrc_t(tensor, num_records_bytes):
    buf = rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=num_records_bytes)
    return fx.arith.unwrap(rocdl.get_buffer_rsrc(fx.get_iter(buf)))


def _swz(row):
    """XOR key of a tile row's 16 B slots: row pairs share a key, so one ds_read_b128 pass spans all banks."""
    return (row // 2) % 8


@functools.cache
def _launcher(m):
    cfg = _CONFIGS[min(bound for bound in _CONFIGS if m <= bound)]
    return _build_whole(m, *cfg)


def _build_whole(m, TILE_M, TILE_N, WAVES_M, WAVES_N, PAIR):
    n, k = _N, _K
    BK = _TILE_K
    CHUNKS = k // BK
    THREADS = WAVES_M * WAVES_N * 64
    WARP_M = TILE_M // WAVES_M
    WARP_N = TILE_N // WAVES_N
    M_STEPS = WARP_M // 16
    N_STEPS = WARP_N // 16
    assert M_STEPS >= 1 and N_STEPS >= 1 and n % TILE_N == 0
    assert not PAIR or (N_STEPS == 2 and TILE_N % 32 == 0)
    N_BLOCKS = n // TILE_N
    M_BLOCKS = (m + TILE_M - 1) // TILE_M
    ROW_BYTES = BK * 2
    A_BYTES = TILE_M * ROW_BYTES
    B_BYTES = TILE_N * ROW_BYTES
    CHUNK_BYTES = A_BYTES + B_BYTES
    LDS_TOTAL = CHUNKS * CHUNK_BYTES
    assert LDS_TOTAL <= _LDS_BYTES
    DMA_PER_WAVE = 64 * 16
    DMA_PER_PASS = WAVES_M * WAVES_N * DMA_PER_WAVE
    A_DMAS = A_BYTES // DMA_PER_PASS
    B_DMAS = B_BYTES // DMA_PER_PASS
    assert A_DMAS * DMA_PER_PASS == A_BYTES and B_DMAS * DMA_PER_PASS == B_BYTES
    PER_CHUNK = A_DMAS + B_DMAS
    assert (CHUNKS - 1) * PER_CHUNK <= _VMCNT_MAX
    Lds = fx.Array[fx.Float32, LDS_TOTAL // 4, 16]
    ROWS_PER_PASS = THREADS // 8

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm_n7168_k512_whole(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        lane = tid % 64
        wid = tid // 64
        pid = fx.block_idx.x
        if const_expr(M_BLOCKS == 1):
            bm = 0
            bn = pid
        else:
            bm = pid // N_BLOCKS
            bn = pid % N_BLOCKS
        a_rsrc = _ptr_rsrc_t(A, m * k * 2)
        b_rsrc = _ptr_rsrc_t(B, n * k * 2)
        c_rsrc = _ptr_rsrc_t(C, m * n * 2)

        lds = fx.SharedAllocator().allocate(Lds).peek().ptr
        lds_base = fx.to_llvm_ptr(lds)
        wave_base = _gep(lds_base, rocdl.readfirstlane(T.i64, fx.Int64(wid * DMA_PER_WAVE)))
        asm = "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen sc0 lds"

        # DMA pass p: thread t fills row p*ROWS_PER_PASS + t//8, physical slot t%8 = logical ^ _swz(row).
        drow = tid // 8
        dslot = tid % 8
        a_goff = []
        for p in range_constexpr(A_DMAS):
            lrow = p * ROWS_PER_PASS + drow
            row = bm * TILE_M + lrow
            if const_expr(M_BLOCKS * TILE_M > m):
                row = (row < fx.Int32(m)).select(row, fx.Int32(0))
            a_goff.append((row * k + (dslot ^ _swz(lrow)) * 8) * 2)
        b_goff = []
        for p in range_constexpr(B_DMAS):
            lrow = p * ROWS_PER_PASS + drow
            if const_expr(PAIR):
                # Within each 32-row block, LDS row 16j+4q+v holds column 8q+4j+v, so a lane's two
                # N fragments hold 8 adjacent C columns.
                x = lrow % 32
                tcol = (lrow - x) + ((x // 4) % 4) * 8 + (x // 16) * 4 + x % 4
            else:
                tcol = lrow
            b_goff.append(((bn * TILE_N + tcol) * k + (dslot ^ _swz(lrow)) * 8) * 2)

        def issue(rsrc, sb, goff):
            args = [_gep(wave_base, sb), fx.arith.unwrap(goff), rsrc]
            llvm.InlineAsmOp(None, args, asm, "s,v,s", has_side_effects=True)

        for c in range_constexpr(CHUNKS):
            base = c * CHUNK_BYTES
            for p in range_constexpr(A_DMAS):
                issue(a_rsrc, base + p * DMA_PER_PASS, a_goff[p] + c * ROW_BYTES)
            for p in range_constexpr(B_DMAS):
                issue(b_rsrc, base + A_BYTES + p * DMA_PER_PASS, b_goff[p] + c * ROW_BYTES)

        r = lane % 16
        kq = lane // 16
        wm = wid // WAVES_N * WARP_M
        wn = wid % WAVES_N * WARP_N
        a_fo = []
        b_fo = []
        for h in range_constexpr(2):
            a_fo.append(
                [
                    fx.Int64((wm + i * 16 + r) * ROW_BYTES + ((h * 4 + kq) ^ _swz(wm + i * 16 + r)) * 16)
                    for i in range(M_STEPS)
                ]
            )
            b_fo.append(
                [
                    fx.Int64(
                        A_BYTES + (wn + j * 16 + r) * ROW_BYTES + ((h * 4 + kq) ^ _swz(wn + j * 16 + r)) * 16
                    )
                    for j in range(N_STEPS)
                ]
            )

        def frag(off, c):
            p = _gep(lds_base, off + c * CHUNK_BYTES)
            return llvm.LoadOp(T.bf16x8, p, alignment=16).result

        def wait_barrier(cnt):
            llvm.InlineAsmOp(
                None, [], f"s_waitcnt vmcnt({cnt})\n\ts_barrier", "~{memory}", has_side_effects=True
            )

        blgp = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
        acc = [fx.arith.unwrap(fx.constant_vector(0.0, T.f32x4)) for _ in range(M_STEPS * N_STEPS)]
        for c in range_constexpr(CHUNKS):
            rocdl.sched_barrier(0)
            wait_barrier((CHUNKS - 1 - c) * PER_CHUNK)
            rocdl.sched_barrier(0)
            fr = [
                ([frag(b_fo[h][j], c) for j in range(N_STEPS)], [frag(a_fo[h][i], c) for i in range(M_STEPS)])
                for h in range(2)
            ]
            for h in range_constexpr(2):
                bf, af = fr[h]
                for i in range_constexpr(M_STEPS):
                    for j in range_constexpr(N_STEPS):
                        acc[i * N_STEPS + j] = rocdl_d.mfma_f32_16x16x32_bf16(
                            T.f32x4, bf[j], af[i], acc[i * N_STEPS + j], 0, 0, blgp
                        ).res

        # Rows >= m fall past the C descriptor's num_records, so the store drops them.
        if const_expr(PAIR):
            for i in range_constexpr(M_STEPS):
                lo = Vector(acc[i * 2 + 0]).to(fx.BFloat16)
                v8 = lo.shuffle(Vector(acc[i * 2 + 1]).to(fx.BFloat16), list(range(8)))
                row = bm * TILE_M + wm + i * 16 + r
                col = bn * TILE_N + wn + kq * 8
                _bstore(v8, c_rsrc, row * n + col)
        else:
            for i in range_constexpr(M_STEPS):
                for j in range_constexpr(N_STEPS):
                    cast = Vector(acc[i * N_STEPS + j]).to(fx.BFloat16)
                    row = bm * TILE_M + wm + i * 16 + r
                    col = bn * TILE_N + wn + j * 16 + kq * 4
                    _bstore(cast, c_rsrc, row * n + col)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream):
        gemm_n7168_k512_whole(A, B, C).launch(
            grid=(M_BLOCKS * N_BLOCKS, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            value_attrs={"rocdl.flat_work_group_size": f"{THREADS},{THREADS}"},
        )

    return launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("gemm_n7168_k512 expects trans_b=True and no bias")
    launch = _launcher(a.shape[0])
    launch(a, b, out, stream=fx.Stream(torch.cuda.current_stream(a.device)))
