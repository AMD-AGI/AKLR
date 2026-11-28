"""bf16 GEMM out[M, N] = A[M, K] @ B[N, K]^T (Triton), one M x N tile per program, with a separate tail body for the
last, ragged M tile. The main body loads A without a row mask; the tail body loads it with one. Variants:

  TAIL = 0  no tail body: every tile takes the masked loads (correct at every m)
  TAIL = 1  tail body behind the real predicate (row_end > M): it runs only on a ragged last tile
  TAIL = 2  tail body behind a run-time false predicate (M < 0): never runs, but is compiled; main path unmasked
  TAIL = 3  tail body behind a compile-time false predicate (constexpr): dead-code elimination removes it
  TAIL = 4  no tail body, the unmasked main path only (what TAIL 3 should compile to)
POISON = 1 shifts the tail body's A row offset by one tile (an address only that body uses).
The unmasked paths clamp A's row index to M - 1 (no mask, no read past the end); the clamped rows only feed output
rows that are not stored, so TAIL 2, 3 and 4 are right at every m too."""

import torch
import triton
import triton.language as tl

BM, BN, BK = 64, 64, 64


@triton.jit
def _gemm(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, TAIL: tl.constexpr,
          POISON: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    b_ptr = B + rn[None, :] * K + rk[:, None]
    if TAIL == 4:
        a_ptr = A + tl.minimum(rm, M - 1)[:, None] * K + rk[None, :]
        for k in range(0, K, BK):
            acc += tl.dot(tl.load(a_ptr), tl.load(b_ptr))
            a_ptr += BK
            b_ptr += BK
    elif TAIL == 0:
        a_ptr = A + rm[:, None] * K + rk[None, :]
        for k in range(0, K, BK):
            a = tl.load(a_ptr, mask=rm[:, None] < M, other=0.0)
            acc += tl.dot(a, tl.load(b_ptr))
            a_ptr += BK
            b_ptr += BK
    else:
        if TAIL == 1:
            tail = pid_m * BM + BM > M
        elif TAIL == 2:
            tail = M < 0
        else:
            tail = False
        if tail:
            rt = rm + POISON * BM
            a_ptr = A + rt[:, None] * K + rk[None, :]
            for k in range(0, K, BK):
                a = tl.load(a_ptr, mask=rt[:, None] < M, other=0.0)
                acc += tl.dot(a, tl.load(b_ptr))
                a_ptr += BK
                b_ptr += BK
        else:
            a_ptr = A + tl.minimum(rm, M - 1)[:, None] * K + rk[None, :]
            for k in range(0, K, BK):
                acc += tl.dot(tl.load(a_ptr), tl.load(b_ptr))
                a_ptr += BK
                b_ptr += BK
    c_ptr = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptr, acc.to(tl.bfloat16), mask=rm[:, None] < M)


LAST = {}


def make_run(tail, poison=0):
    def run(*, a, b, trans_b, bias, out_dtype, out):
        m, k = a.shape
        n = b.shape[0]
        grid = (triton.cdiv(m, BM), triton.cdiv(n, BN))
        h = _gemm[grid](a, b, out, m, n, k, BM=BM, BN=BN, BK=BK, TAIL=tail, POISON=poison, num_warps=4)
        LAST[(tail, poison)] = h
        return out
    return run
