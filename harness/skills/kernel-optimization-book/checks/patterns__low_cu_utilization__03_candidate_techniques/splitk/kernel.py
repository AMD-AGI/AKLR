"""Triton bf16 split-K GEMM (out = a @ b^T), the structure of the book's E2: one launch of (m-tile, n-tile, split)
workgroups, each reducing K / split. Reduce modes: 'fixed' writes fp32 partials and folds them in split order in a
second launch (bitwise reproducible); 'atomic' zeroes an fp32 buffer, atomically adds, then casts (three launches).
split == 1 writes bf16 directly (one launch)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gemm(a_ptr, b_ptr, c_ptr, M, N, K, k_chunk, sbk, sbn,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MODE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    k0 = pid_s * k_chunk
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(0, k_chunk, BK):
        ks = k0 + kk + rk
        a = tl.load(a_ptr + rm[:, None] * K + ks[None, :], mask=(rm[:, None] < M) & (ks[None, :] < K), other=0.0)
        b = tl.load(b_ptr + ks[:, None] * sbk + rn[None, :] * sbn, mask=(ks[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    if MODE == 0:
        tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=mask)
    elif MODE == 1:
        tl.store(c_ptr + pid_s * M * N + rm[:, None] * N + rn[None, :], acc, mask=mask)
    else:
        tl.atomic_add(c_ptr + rm[:, None] * N + rn[None, :], acc, mask=mask, sem="relaxed")


@triton.jit
def _fold(ws_ptr, out_ptr, MN, S: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(S):
        acc += tl.load(ws_ptr + s * MN + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=mask)


def tiles(m):
    return (16, 64, 128) if m <= 16 else (64, 64, 64)


def make_run(split=1, mode="fixed"):
    def run(*, a, b, trans_b=True, bias=None, out_dtype=None, out, **_):
        M, K = a.shape
        N = out.shape[1]
        if b.shape[0] == N and b.shape[1] == K:   # b is [N, K]
            sbk, sbn = b.stride(1), b.stride(0)
        else:                                       # b is [K, N]
            sbk, sbn = b.stride(0), b.stride(1)
        BM, BN, BK = tiles(M)
        k_chunk = triton.cdiv(triton.cdiv(K, split), BK) * BK
        s = triton.cdiv(K, k_chunk)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), s)
        if s == 1:
            _gemm[grid](a, b, out, M, N, K, k_chunk, sbk, sbn, BM=BM, BN=BN, BK=BK, MODE=0, num_warps=4)
        elif mode == "fixed":
            ws = torch.empty((s, M, N), dtype=torch.float32, device=a.device)
            _gemm[grid](a, b, ws, M, N, K, k_chunk, sbk, sbn, BM=BM, BN=BN, BK=BK, MODE=1, num_warps=4)
            _fold[(triton.cdiv(M * N, 1024),)](ws, out, M * N, S=s, BLOCK=1024, num_warps=4)
        else:
            acc = torch.zeros((M, N), dtype=torch.float32, device=a.device)
            _gemm[grid](a, b, acc, M, N, K, k_chunk, sbk, sbn, BM=BM, BN=BN, BK=BK, MODE=2, num_warps=4)
            out.copy_(acc)
        if bias is not None:
            out.add_(bias)
        return out
    return run
