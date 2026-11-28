"""Triton bf16 GEMM out = a @ b.T (+ beta * acc, acc fp32 [m, n]) with a fixed tile config per arm.
A stand-in for a wgrad tile race: the same kernel at beta=0 (acc not read) and beta=1 (acc read back in the
epilogue). acc is a persistent zero buffer per shape, so beta=1 output equals the beta=0 output."""
import torch
import triton
import triton.language as tl

CONFIGS = {  # name: (BM, BN, BK, warps, stages)
    "256x256": (256, 256, 64, 8, 2),
    "256x128": (256, 128, 64, 8, 2),
    "128x256": (128, 256, 64, 8, 2),
    "128x128": (128, 128, 64, 4, 2),
    "64x128": (64, 128, 64, 4, 2),
}


@triton.jit
def _gemm(a_ptr, b_ptr, c_ptr, acc_ptr, M, N, K, BETA: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
          BK: tl.constexpr, GROUP: tl.constexpr):
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GROUP * npn
    gid = pid // width
    first = gid * GROUP
    gsz = tl.minimum(npm - first, GROUP)
    pm = first + (pid % width) % gsz
    pn = (pid % width) // gsz
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_p = a_ptr + rm[:, None] * K + rk[None, :]
    b_p = b_ptr + rn[None, :] * K + rk[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        kk = k * BK + rk
        a = tl.load(a_p, mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
        b = tl.load(b_p, mask=(rn[None, :] < N) & (kk[:, None] < K), other=0.0)
        acc += tl.dot(a, b)
        a_p += BK
        b_p += BK
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    if BETA:
        acc += tl.load(acc_ptr + rm[:, None] * N + rn[None, :], mask=mask, other=0.0)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=mask)


_ACC = {}


def make(config, beta):
    bm, bn, bk, warps, stages = CONFIGS[config]

    def run(*, a, b, trans_b=True, bias=None, out_dtype=None, out=None):
        m, k = a.shape
        n = b.shape[0]
        key = (m, n, a.device)
        if key not in _ACC:
            _ACC[key] = torch.zeros((m, n), dtype=torch.float32, device=a.device)
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _gemm[grid](a, b, out, _ACC[key], m, n, k, BETA=beta, BM=bm, BN=bn, BK=bk, GROUP=8,
                    num_warps=warps, num_stages=stages)
        return out

    return run


def run(*, a, b, trans_b=True, bias=None, out_dtype=None, out=None):
    return make("128x128", 0)(a=a, b=b, out=out)
