"""Minimal tensorwise-fp8 grouped wgrad, C[g] = A[g]^T B[g] * sa * sb, A[g]: [K_g, M] and B[g]: [K_g, N] fp8 with
the free dim contiguous (row pitch lda / ldb bytes), C bf16 [G, M, ldc]. The arms of check_1 differ only in the row
pitch of the operands and of C and in whether the M / N bounds are compiled in (EVEN_M / EVEN_N)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _wgrad(a_ptr, b_ptr, c_ptr, offs_ptr, sa, sb, M, N, lda, ldb, ldc, c_rows,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
           EVEN_M: tl.constexpr, EVEN_N: tl.constexpr):
    pid = tl.program_id(0)
    g = tl.program_id(1)
    tiles_n = tl.cdiv(N, BN)
    pm = pid // tiles_n
    pn = pid % tiles_n
    k0 = tl.load(offs_ptr + g)
    k1 = tl.load(offs_ptr + g + 1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(k0, k1, BK):
        pa = a_ptr + (k + rk)[:, None].to(tl.int64) * lda + rm[None, :]
        pb = b_ptr + (k + rk)[:, None].to(tl.int64) * ldb + rn[None, :]
        if EVEN_M:
            a = tl.load(pa)
        else:
            a = tl.load(pa, mask=rm[None, :] < M, other=0.0)
        if EVEN_N:
            b = tl.load(pb)
        else:
            b = tl.load(pb, mask=rn[None, :] < N, other=0.0)
        acc = tl.dot(tl.trans(a), b, acc)
    acc = acc * (sa * sb)
    pc = c_ptr + (g * c_rows + rm)[:, None].to(tl.int64) * ldc + rn[None, :]
    if EVEN_M and EVEN_N:
        tl.store(pc, acc.to(tl.bfloat16))
    else:
        tl.store(pc, acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def launch(a, b, c, offs, sa, sb, M, N, c_rows, BM=128, BN=128, BK=64, num_warps=8, num_stages=2, **kw):
    """a: [sum K, lda] fp8, b: [sum K, ldb] fp8, c: [G * c_rows, ldc] bf16; M, N: the extents computed."""
    G = offs.numel() - 1
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), G)
    _wgrad[grid](a, b, c, offs, sa, sb, M, N, a.stride(0), b.stride(0), c.stride(0), c_rows,
                 BM=BM, BN=BN, BK=BK, EVEN_M=(M % BM == 0), EVEN_N=(N % BN == 0),
                 num_warps=num_warps, num_stages=num_stages, **kw)
    return c
