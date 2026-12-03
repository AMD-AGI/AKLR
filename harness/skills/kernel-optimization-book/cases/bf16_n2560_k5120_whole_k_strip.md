---
title: "bf16 GEMM, N 2560 × K 5120 at m 1–16384 — one tiled kernel with a per-m table; at m ≤ 8 a 10-column strip of B per workgroup (256 workgroups, one round), whole K per workgroup through a four-stage LDS ring, one wave each, no K split"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-16", "M 32-1024", "M 2048-16384"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.5.0
basis: measured N=1
measured:
  - {metric: "speedup over hipBLASLt (torch.matmul), each kept kernel timed beside the baseline in one process on the graph timer with the cache flushed, 8 paired rounds, per size", value: "1.61–1.66 at m 1–8; 1.29–1.44 at m 16–128; 1.05–1.20 at m 256–2048; 0.95–1.03 at m 4096–16384", gpu: MI355X, workload: "N 2560 × K 5120, m 1, 2, 4, …, 16384", date: "2026-11-29"}
---

# bf16 GEMM at N 2560, K 5120: a column strip per workgroup and whole K at small m

A forge run with no book wrote this kernel from scratch, in FlyDSL, for `out = a @ b.T` at N 2560, K 5120 and every
m from 1 to 16384. It is one tiled builder with a table indexed by m. Its small-m rows are the point of this page:
they are the fastest kernel any run reached at m 1–8 on this shape, ahead of every run that started from a delivered
split-K kernel (§ Unverified records).

## Applies when

- A bf16 GEMM whose call at small m streams B once and is bound by how fast the workgroups pull B, not by MFMAs.
- N divides into a column strip per workgroup that gives a whole number of 256-CU rounds (N 2560 / 10 = 256).
- K is long enough that one wave per workgroup can keep a four-stage ring of 512-element K blocks in flight.
- m ≤ 2048: the table's rows up to there are the ones to port (§ Counter-signals for the last row).

## Counter-signals

- Large m (≥ 4096 here): the table's large tiles only tie the baseline; at m 16384 the kernel is 5% slower. Route
  those sizes to another kernel: do not port the table's last row (one 256×160 tile a workgroup on 2 × 2 waves, a
  three-stage ring) to an m above 2048. `../gemm/mainloop.md` §1 has the two designs measured there on bf16 at N 3072
  and N 6144, aiter's 8-wave two-stage half-tile ping-pong and a four-wave one-tile ring kernel with K-start rotation,
  on 256-row tiles that fill whole rounds. That section times the two against each other, not against hipBLASLt:
  time both beside the baseline at your shape.
- A strip width that leaves a partial last round: see `../gemm/small_m.md` §3 on counting workgroups.

## Mechanism

- **m ≤ 8:** each workgroup owns `N_ROWS = 10` output columns of a 16-wide tile, so 2560 / 10 = 256 workgroups cover
  every CU once. One wave per workgroup walks all of K in 512-element blocks through a four-stage LDS ring filled by
  16-byte global-to-LDS DMAs (XOR-swizzled rows), reads fragments up to four K slices ahead (`PF_D = 4`), and loads
  B non-temporal. There is no K split and no reduction across workgroups: each output has one fixed summation
  order, so the result is bitwise deterministic and nothing is kept between calls.
- **m 9–64:** the same builder with 10- or 20-column strips and 16–32-row tiles; **m 65–128:** whole 32×32 tiles,
  no strip; **m 129–256:** a 40-column strip of a 64×48 tile on two waves; **m ≥ 257:** whole tiles (64×80 up to
  256×160) on four waves. The interleaved schedule (`SCHED` 2) is in two rows only, m 513–1024 and m > 2048; every
  other row runs the fenced one.
- A table row is a configuration shared by every m up to its bound, not a binary: `_compiled(m)` builds for the
  exact m, and the buffer bounds of `a` and `out`, the grid, the number of A DMAs and the rows stored are computed
  from it, so a build for one m launched at a smaller one would read and store rows the tensors do not have.
  Within a build, a row past m that a DMA covers is out of the buffer bound: it reads zero and stores nothing.
  Where m is one partial tile, the A DMAs that reach no row below m are not issued (`A_LOADS`), and the columns
  of a strip past `N_ROWS` get no B DMA: those LDS rows hold whatever was there, not zero, and feed only outputs
  that are never stored.

## Code

### 1. The whole kernel (N 2560, K 5120; `_CONFIGS` is the per-m table, `_build` the builder, `run` the entry)

Copied from the kept kernel of round 6 of that run, which passed the driver's correctness check and its stress
check (streams limited to 16 and 64 CUs, and beside a second call on another stream). Port it with the table's
strip width changed so that N / `N_ROWS` is a whole number of 256-CU rounds, and time it at your shape. Port the
rows for m ≤ 2048 only (§ Counter-signals).

```python
"""bf16 GEMM out = a @ b.T for N=2560, K=5120 on gfx950, written in FlyDSL.

One tiled kernel serves every m, with a per-m configuration table. Each workgroup owns a BLOCK_M x BLOCK_N output
tile (for small m, only its first N_ROWS columns, so that N / N_ROWS workgroups cover every CU) and walks K in BLOCK_K steps through a STAGES-deep LDS ring filled by global->LDS buffer DMAs (16 bytes per lane,
XOR-swizzled rows). Waves read 16-byte fragments from the ring one K slice ahead and issue 16x16x32 bf16 MFMAs with
fp32 accumulation. Two schedules exist: a fenced one that issues a slice's DMAs and the next slice's fragment reads
ahead of the slice's MFMA burst (reading fragments up to a per-m number of slices ahead), and an interleaved one that places each DMA and fragment read (in consumption order)
between individual MFMAs. Where the table asks for it, the K loop is unrolled by STAGES so every ring stage index and
LDS offset is a compile-time constant. Each output keeps one fixed summation order, with no split-K and no
cross-workgroup reduction, so results are bitwise deterministic. The fp32 tile is rounded to bf16, staged through
LDS and written with 16-byte buffer stores; rows past m are out of the buffer bound, read zero and store nothing.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as std_arith
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_d
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector

_N = 2560
_K = 5120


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


def _rsrc(ptr, nbytes):
    return rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(ptr, num_records_bytes=nbytes))


def _bstore(data, rsrc, elem_off, aux):
    data = fx.arith.unwrap(data)
    off = std_arith.MulIOp(_as_i32(elem_off), fx.arith.constant(data.type.element_type.width // 8)).result
    rocdl_d.RawPtrBufferStoreOp(data, rsrc, off, fx.arith.constant(0), aux=ir.IntegerAttr.get(T.i32, aux))


def _swizzle_xor16(row, col_in_bytes, k_blocks16):
    return col_in_bytes ^ ((row % k_blocks16) * 16)


def _lds_ptr3(base_i64, byte_off_i64):
    v = fx.arith.unwrap(base_i64 + byte_off_i64)
    return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), v).result


def _gep(base_ptr, byte_offset):
    if isinstance(byte_offset, int):
        dyn, raw = [], [byte_offset]
    else:
        dyn, raw = [fx.arith.unwrap(byte_offset)], [-(2**31)]
    return llvm.GEPOp(base_ptr.type, base_ptr, dyn, raw, T.i8, None).result


# m upper bound -> (BLOCK_M, BLOCK_N, BLOCK_K, STAGES, M waves, N waves, GROUP_M, B non-temporal, unroll by STAGES,
# schedule: 0 = per-slice fenced burst, 2 = DMAs and next-slice reads spread over the MFMAs,
# optional: fenced-schedule fragment prefetch depth in K slices, default 1;
# optional: output columns per workgroup when fewer than BLOCK_N, default BLOCK_N)
_CONFIGS = (
    (8, 16, 16, 512, 4, 1, 1, 1, True, True, 0, 4, 10),
    (16, 16, 16, 512, 3, 1, 1, 1, True, False, 0, 4, 10),
    (32, 16, 32, 512, 3, 1, 1, 1, True, True, 0, 4, 20),
    (64, 32, 32, 256, 4, 2, 1, 1, True, False, 0, 4, 20),
    (128, 32, 32, 128, 5, 1, 1, 1, False, True, 0, 2),
    (256, 64, 48, 128, 4, 2, 1, 1, False, False, 0, 2, 40),
    (512, 64, 80, 128, 4, 4, 1, 1, False, False, 0, 2),
    (1024, 128, 80, 128, 3, 4, 1, 4, False, True, 2),
    (2048, 128, 160, 64, 3, 2, 2, 2, False, True, 0),
    (1 << 62, 256, 160, 64, 3, 2, 2, 4, False, True, 2),
)


def _config(m):
    return next(row[1:] for row in _CONFIGS if m <= row[0])


def _slots(kk, k_steps, m_steps, n_steps, bounds):
    """For each MFMA of slice kk, the DMAs and next-slice fragment reads issued just before it."""
    others = []
    if bounds is not None:
        others += [("d", j) for j in range(bounds[kk], bounds[kk + 1])]
    if kk + 1 < k_steps:
        others += [("a", 0)] + [("b", j) for j in range(n_steps)] + [("a", j) for j in range(1, m_steps)]
    n_mfma = m_steps * n_steps
    slots = [[] for _ in range(n_mfma)]
    for j in range(len(others)):
        slots[j * n_mfma // len(others)].append(others[j])
    return slots


@functools.cache
def _build(m, n, k, TILE_M, TILE_N, BLOCK_K, STAGES, BLOCK_M_WARPS, BLOCK_N_WARPS, GROUP_M, B_NT, UNROLL=False, SCHED=0, PF_D=1, N_ROWS=0):
    WARP_SIZE = 64
    VMCNT_MAX = 63
    DTYPE_BYTES = 2
    LDG_VEC_SIZE = 8
    DMA_BYTES = 16
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 32
    WMMA_FRAG_VALUES = 8
    WMMA_C_FRAG_VALUES = 4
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
    assert BLOCK_M == TILE_M and BLOCK_N == TILE_N
    # N_ROWS < BLOCK_N: a workgroup owns only N_ROWS output columns, so more workgroups share the B stream. The MFMA
    # columns past N_ROWS read LDS rows that no DMA fills; they feed only output columns that are never stored.
    N_ROWS = N_ROWS or BLOCK_N
    assert N_ROWS == BLOCK_N or (BLOCK_N_WARPS == 1 and N_ROWS % 2 == 0 and N_ROWS < BLOCK_N)
    assert n % N_ROWS == 0
    N_BLOCKS = n // N_ROWS
    M_BLOCKS = (m + BLOCK_M - 1) // BLOCK_M
    if M_BLOCKS % GROUP_M != 0:
        GROUP_M = 1
    BLOCK_K_BYTES = BLOCK_K * DTYPE_BYTES
    A_STAGE = BLOCK_M * BLOCK_K
    B_STAGE = BLOCK_N * BLOCK_K
    AS_ELEMS = STAGES * A_STAGE
    BS_ELEMS = STAGES * B_STAGE
    LDS_ELEMS = AS_ELEMS + BS_ELEMS
    C_STRIDE = BLOCK_N + LDG_VEC_SIZE
    CMN_ELEMS = BLOCK_M * C_STRIDE
    LDS_ALLOC = max(LDS_ELEMS, CMN_ELEMS)
    assert LDS_ALLOC * DTYPE_BYTES <= 160 * 1024
    LDG_X_THREADS = BLOCK_K // LDG_VEC_SIZE
    ROWS_PER_LOAD = BLOCK_THREADS // LDG_X_THREADS
    assert BLOCK_THREADS % LDG_X_THREADS == 0
    assert (N_ROWS * BLOCK_K // LDG_VEC_SIZE) % BLOCK_THREADS == 0
    assert (BLOCK_M * BLOCK_K // LDG_VEC_SIZE) % BLOCK_THREADS == 0
    B_LOADS = N_ROWS * BLOCK_K // LDG_VEC_SIZE // BLOCK_THREADS
    A_ITERS = BLOCK_M * BLOCK_K // LDG_VEC_SIZE // BLOCK_THREADS
    # With one partial m tile, only the DMAs that reach a row below m are issued; MFMA rows past them feed rows
    # that are never stored.
    A_LOADS = min(A_ITERS, (m + ROWS_PER_LOAD - 1) // ROWS_PER_LOAD) if M_BLOCKS == 1 else A_ITERS
    LDG_WAIT_COUNT = B_LOADS + A_LOADS
    assert (STAGES - 2) * LDG_WAIT_COUNT < VMCNT_MAX
    STORE_ROWS = min(m, BLOCK_M)
    LdsArr = fx.Array[fx.BFloat16, LDS_ALLOC, 16]
    PIPE_ITEMS = [("a", i) for i in range(A_LOADS)] + [("b", i) for i in range(B_LOADS)]
    _nd = len(PIPE_ITEMS)
    if WARP_K_STEPS >= 2:
        PIPE_BOUNDS = [0, (_nd + 1) // 2, _nd] + [_nd] * (WARP_K_STEPS - 2)
    else:
        PIPE_BOUNDS = [0, _nd]
    B_BITS = "sc0 nt" if B_NT else "sc0"
    GROUP_SIZE = GROUP_M * N_BLOCKS

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def fg_n2560_k5120_tile(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer):
        acc_init = arith.constant_vector(0.0, T.vec(WMMA_C_FRAG_VALUES, T.f32))
        bf16x8_ty = fx.Vector.make_type(LDG_VEC_SIZE, fx.BFloat16)
        a_rsrc = _rsrc(A, m * k * DTYPE_BYTES)
        b_rsrc = _rsrc(B, n * k * DTYPE_BYTES)
        c_rsrc = _rsrc(C, m * n * DTYPE_BYTES)
        lds_base = fx.SharedAllocator().allocate(LdsArr).peek().ptr
        b_lds_ptr = lds_base + AS_ELEMS
        a_lds_i64 = fx.Int64(fx.ptrtoint(lds_base))
        b_lds_i64 = a_lds_i64 + fx.Int64(AS_ELEMS * DTYPE_BYTES)

        def as_load(stage, row, col):
            elem_off = fx.Int64(stage) * A_STAGE + fx.Int64(row) * BLOCK_K + fx.Int64(col)
            return fx.ptr_load(lds_base + elem_off, result_type=bf16x8_ty)

        def bs_load(stage, row, col):
            elem_off = fx.Int64(stage) * B_STAGE + fx.Int64(row) * BLOCK_K + fx.Int64(col)
            return fx.ptr_load(b_lds_ptr + elem_off, result_type=bf16x8_ty)

        tid = fx.thread_idx.x
        wid = tid // WARP_SIZE
        w_tid = tid % WARP_SIZE
        pid = fx.block_idx.x
        if const_expr(M_BLOCKS == 1):
            pid_m = 0
            pid_n = pid
        else:
            group_id = pid // GROUP_SIZE
            in_group = pid % GROUP_SIZE
            pid_m = group_id * GROUP_M + in_group % GROUP_M
            pid_n = in_group // GROUP_M
        m_base = fx.Index(pid_m * BLOCK_M)
        n_base = fx.Index(pid_n * N_ROWS)
        k_blocks16 = fx.Int32(BLOCK_K_BYTES // 16)
        warp_m_idx = wid // BLOCK_N_WARPS * WARP_M
        warp_n_idx = wid % BLOCK_N_WARPS * WARP_N
        ldmatrix_m_idx = w_tid % WMMA_M
        ldmatrix_k_vec_idx = w_tid // WMMA_M * WMMA_FRAG_VALUES
        c_frags = [acc_init] * (WARP_M_STEPS * WARP_N_STEPS)

        def mfma(a_frag, b_frag, c_frag):
            return rocdl.mfma_f32_16x16x32_bf16(T.vec(WMMA_C_FRAG_VALUES, T.f32), [b_frag, a_frag, c_frag, 0, 0, 0])

        def wait_barrier(vmcnt):
            llvm.InlineAsmOp(None, [], f"s_waitcnt vmcnt({vmcnt})\n\ts_barrier", "", has_side_effects=True)

        warp_offset = rocdl.readfirstlane(
            T.i64,
            arith.index_cast(T.i64, fx.Index(wid) * arith.constant(WARP_SIZE * DMA_BYTES, index=True)),
        )

        def buffer_load_lds_inline(rsrc, lds_ptr, global_offset, bits):
            llvm.InlineAsmOp(
                None,
                [lds_ptr, global_offset, rsrc],
                "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, 0 offen " + bits + " lds",
                "s,v,s",
                has_side_effects=True,
            )

        def ldg_a_one(ii, k_offset, write_stage, lds_ptr=None):
            global_tid = BLOCK_THREADS * ii + tid
            m_local_idx = global_tid // LDG_X_THREADS
            k_local_idx = global_tid % LDG_X_THREADS * LDG_VEC_SIZE
            col_in_bytes = _swizzle_xor16(m_local_idx, k_local_idx * DTYPE_BYTES, k_blocks16)
            row_idx = m_base + fx.Index(m_local_idx)
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = arith.index_cast(T.i32, (row_idx * k + col_idx) * DTYPE_BYTES)
            if const_expr(lds_ptr is None):
                stage_off = arith.index_cast(T.i64, fx.Index(write_stage) * (A_STAGE * DTYPE_BYTES))
                lds_ptr = _gep(_lds_ptr3(a_lds_i64, fx.Int64(stage_off)), warp_offset)
            else:
                lds_ptr = _gep(lds_ptr, BLOCK_THREADS * DMA_BYTES)
            buffer_load_lds_inline(a_rsrc, lds_ptr, global_offset, bits="sc0")
            return lds_ptr

        def ldg_b_one(ii, k_offset, write_stage, lds_ptr=None):
            global_tid = BLOCK_THREADS * ii + tid
            n_local_idx = global_tid // LDG_X_THREADS
            k_local_idx = global_tid % LDG_X_THREADS * LDG_VEC_SIZE
            col_in_bytes = _swizzle_xor16(n_local_idx, k_local_idx * DTYPE_BYTES, k_blocks16)
            row_idx = n_base + fx.Index(n_local_idx)
            col_idx = fx.Index(k_offset + col_in_bytes // DTYPE_BYTES)
            global_offset = arith.index_cast(T.i32, (row_idx * k + col_idx) * DTYPE_BYTES)
            if const_expr(lds_ptr is None):
                stage_off = arith.index_cast(T.i64, fx.Index(write_stage) * (B_STAGE * DTYPE_BYTES))
                lds_ptr = _gep(_lds_ptr3(b_lds_i64, fx.Int64(stage_off)), warp_offset)
            else:
                lds_ptr = _gep(lds_ptr, BLOCK_THREADS * DMA_BYTES)
            buffer_load_lds_inline(b_rsrc, lds_ptr, global_offset, bits=B_BITS)
            return lds_ptr

        def ldg_stage(k_offset, lds_stage):
            pa = None
            for i in range_constexpr(A_LOADS):
                pa = ldg_a_one(i, k_offset, lds_stage, pa)
            pb = None
            for i in range_constexpr(B_LOADS):
                pb = ldg_b_one(i, k_offset, lds_stage, pb)

        def load_b_frag(s, n_step, wk):
            row = warp_n_idx + n_step * WMMA_N + ldmatrix_m_idx
            col_in_bytes = _swizzle_xor16(row, (wk + ldmatrix_k_vec_idx) * DTYPE_BYTES, k_blocks16)
            return bs_load(s, row, col_in_bytes // DTYPE_BYTES)

        def load_a_frag(s, m_step, wk):
            row = warp_m_idx + m_step * WMMA_M + ldmatrix_m_idx
            col_in_bytes = _swizzle_xor16(row, (wk + ldmatrix_k_vec_idx) * DTYPE_BYTES, k_blocks16)
            return as_load(s, row, col_in_bytes // DTYPE_BYTES)

        def frag_loads(s, kk):
            wk = kk * WMMA_K
            a_f = [load_a_frag(s, ii, wk) for ii in range_constexpr(WARP_M_STEPS)]
            b_f = [load_b_frag(s, ii, wk) for ii in range_constexpr(WARP_N_STEPS)]
            return a_f, b_f

        def pipe_compute(lds_stage, c_frags, dma=None):
            s = fx.Index(lds_stage)
            c_new = list(c_frags)
            ptrs = {"a": None, "b": None}
            if const_expr(SCHED == 2):
                # Consumption order: the first MFMA waits on A0 and B0 only.
                a0 = [load_a_frag(s, 0, 0)]
                b0 = [load_b_frag(s, jj, 0) for jj in range_constexpr(WARP_N_STEPS)]
                a0 += [load_a_frag(s, ii, 0) for ii in range_constexpr(1, WARP_M_STEPS)]
                cur = (a0, b0)
            else:
                ring = [frag_loads(s, d) for d in range_constexpr(min(PF_D, WARP_K_STEPS))]

            def dma_item(j):
                kind, i = PIPE_ITEMS[j]
                if const_expr(kind == "a"):
                    ptrs["a"] = ldg_a_one(i, dma[0], dma[1], ptrs["a"])
                else:
                    ptrs["b"] = ldg_b_one(i, dma[0], dma[1], ptrs["b"])

            for kk in range_constexpr(WARP_K_STEPS):
                if const_expr(SCHED == 2):
                    # Spread this slice's DMAs and the next slice's fragment reads over its MFMAs.
                    slots = _slots(kk, WARP_K_STEPS, WARP_M_STEPS, WARP_N_STEPS, PIPE_BOUNDS if dma is not None else None)
                    nxt_a = [None] * WARP_M_STEPS
                    nxt_b = [None] * WARP_N_STEPS
                    wk1 = (kk + 1) * WMMA_K
                    a_f, b_f = cur
                    t = 0
                    for ii in range_constexpr(WARP_M_STEPS):
                        for jj in range_constexpr(WARP_N_STEPS):
                            for kind, j in slots[t]:
                                if const_expr(kind == "d"):
                                    dma_item(j)
                                elif const_expr(kind == "a"):
                                    nxt_a[j] = load_a_frag(s, j, wk1)
                                else:
                                    nxt_b[j] = load_b_frag(s, j, wk1)
                            c_idx = ii * WARP_N_STEPS + jj
                            c_new[c_idx] = mfma(a_f[ii], b_f[jj], c_new[c_idx])
                            rocdl.sched_barrier(0)
                            t += 1
                    cur = (nxt_a, nxt_b)
                    continue
                if const_expr(dma is not None):
                    for j in range_constexpr(PIPE_BOUNDS[kk], PIPE_BOUNDS[kk + 1]):
                        dma_item(j)
                if const_expr(kk + PF_D < WARP_K_STEPS):
                    ring.append(frag_loads(s, kk + PF_D))
                rocdl.sched_barrier(0)
                a_f, b_f = ring.pop(0)
                for ii in range_constexpr(WARP_M_STEPS):
                    for jj in range_constexpr(WARP_N_STEPS):
                        c_idx = ii * WARP_N_STEPS + jj
                        c_new[c_idx] = mfma(a_f[ii], b_f[jj], c_new[c_idx])
                rocdl.sched_barrier(0)
            return c_new

        for s in range_constexpr(STAGES - 1):
            ldg_stage(fx.Int32(s * BLOCK_K), s)
        rocdl.sched_barrier(0)

        MAIN_STEPS = BLOCK_K_LOOPS - (STAGES - 1)
        if const_expr(UNROLL):
            # The loop body covers STAGES steps, so every stage index is a compile-time constant.
            def step_const(k_offset, stage, c_frags):
                wait_barrier((STAGES - 2) * LDG_WAIT_COUNT)
                k_load = k_offset + fx.Int32((STAGES - 1) * BLOCK_K)
                c_frags = pipe_compute(stage, c_frags, (k_load, (stage + STAGES - 1) % STAGES))
                return k_offset + fx.Int32(BLOCK_K), c_frags

            ITERS = MAIN_STEPS // STAGES
            REM = MAIN_STEPS % STAGES
            k_offset = fx.Int32(0)
            if const_expr(ITERS > 0):
                init_state = [fx.Int32(0)] + c_frags
                for bki, state in range(0, ITERS, 1, init=init_state):
                    k_off = state[0]
                    cf = state[1:]
                    for j in range_constexpr(STAGES):
                        k_off, cf = step_const(k_off, j, cf)
                    results = yield [k_off] + cf
                k_offset = results[0]
                c_frags = results[1:]
            for j in range_constexpr(REM):
                k_offset, c_frags = step_const(k_offset, j, c_frags)
            for s in range_constexpr(0, STAGES - 1):
                wait_barrier((STAGES - 2 - s) * LDG_WAIT_COUNT)
                c_frags = pipe_compute((REM + s) % STAGES, c_frags)
        else:
            init_state = [fx.Int32(0), arith.constant(0, index=True)] + c_frags
            for bki, state in range(0, MAIN_STEPS, 1, init=init_state):
                k_offset = state[0]
                current_stage = fx.Index(state[1])
                c_frags = state[2:]
                next_stage = (current_stage + 1) % STAGES
                write_stage = (current_stage + STAGES - 1) % STAGES
                wait_barrier((STAGES - 2) * LDG_WAIT_COUNT)
                k_load = k_offset + fx.Int32((STAGES - 1) * BLOCK_K)
                c_frags_new = pipe_compute(current_stage, c_frags, (k_load, write_stage))
                k_offset_next = k_offset + fx.Int32(BLOCK_K)
                results = yield [k_offset_next, next_stage] + c_frags_new
            current_stage = fx.Index(results[1])
            c_frags = results[2:]
            for s in range_constexpr(0, STAGES - 1):
                wait_barrier((STAGES - 2 - s) * LDG_WAIT_COUNT)
                c_frags = pipe_compute(current_stage, c_frags)
                current_stage = (current_stage + 1) % STAGES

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

        # Narrow tiles store the widest vector (16, 8 or 4 bytes) that divides N_ROWS columns.
        SV = 8 if N_ROWS % 8 == 0 else 4 if N_ROWS % 4 == 0 else 2
        xt = N_ROWS // SV
        nv = STORE_ROWS * xt
        for i in range_constexpr((nv + BLOCK_THREADS - 1) // BLOCK_THREADS):
            global_tid = BLOCK_THREADS * i + tid
            m_local = global_tid // xt
            n_local = global_tid % xt * SV

            def store_c():
                vec = fx.ptr_load(
                    lds_base + (fx.Int64(m_local) * C_STRIDE + fx.Int64(n_local)),
                    result_type=fx.Vector.make_type(SV, fx.BFloat16),
                )
                _bstore(vec, c_rsrc, (fx.Int32(m_base) + m_local) * n + fx.Int32(n_base) + n_local, 0)

            if const_expr(nv % BLOCK_THREADS != 0 and i == nv // BLOCK_THREADS):
                if fx.Int32(global_tid) < fx.Int32(nv):
                    store_c()
            else:
                store_c()

    GRID = N_BLOCKS * M_BLOCKS

    @flyc.jit
    def launch(C: fx.Pointer, A: fx.Pointer, B: fx.Pointer, stream: fx.Stream):
        fg_n2560_k5120_tile(C, A, B).launch(grid=(GRID, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)

    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": True,
            "amdgpu-kernarg-preload-count": 6,
        }
    }
    return launch


@functools.cache
def _compiled(m):
    return _build(m, _N, _K, *_config(m))


def _ptr(t):
    return flyc.from_c_void_p(fx.BFloat16, t.data_ptr())


def run(*, a, b, trans_b, bias, out_dtype, out):
    m = a.shape[0]
    launch = _compiled(m)
    launch(_ptr(out), _ptr(a), _ptr(b), fx.Stream(torch.cuda.current_stream()))
```

## Result

At m 1–8 this kernel read 5.74–6.37 µs against hipBLASLt's 9.50–10.24 µs at N 2560, K 5120 (§ Unverified records).

## Unverified records

These were measured once, in one process, with no test case; do not act on them without measuring.

- **The fastest small-m kernel any run reached at this shape.** *(field, E1)* m 1, 2, 4, 8: 5.74, 5.86, 5.98, 6.37 µs
  against 9.50, 9.61, 9.79, 10.24 µs for hipBLASLt (1.61–1.66×). Two runs with this book that started from the
  delivered split-K kernel of N 2112 × K 7168 ended at 1.29–1.57× on the same four sizes; one of them built a
  direct-to-register skinny kernel and a 256-workgroup grid in later rounds, both slower than its split-K kernel,
  and reverted them.
- **The rest of the table.** *(field, E1)* m 16–1024: 7.93, 9.17, 11.71, 14.46, 20.50, 26.38, 38.26 µs (1.05–1.44×);
  m 2048–16384: 54.59, 82.01, 162.80, 325.51 µs (0.95–1.09×).

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=1, one forge run of 6.5 h without this book, every kept kernel timed beside hipBLASLt in one process on the graph timer with the cache flushed, 8 paired rounds, driver stress check PASS; no test case] N=2560 K=5120 bf16, m 1–16384 (FlyDSL bf16 GEMM)
