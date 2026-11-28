"""Minimal bf16 M-split grouped GEMM in Triton whose knob is BLOCK_M (BLOCK_N = 256, BLOCK_K = 64): Y[rows of g] =
X[rows of g] @ W[g]^T, W[g] is N x K. One tile per workgroup, tiles listed group-major (per group: M blocks, inside
each the N blocks). The launch grid is computed from the BLOCK_M actually used (ceil(pm / BM) * ceil(N / BN) per
group), unless `grid_bm` names another row count to size it with (the E15 harness bug: a grid bound hard-coded for
256-row tiles launched with 128-row tiles covers only part of the output).
"""
import math

import torch
import triton
import triton.language as tl

BN = 256
BK = 64


@triton.jit
def _msplit(X, W, Y, TG, TM0, TM1, TN0, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    t = tl.program_id(0)
    g = tl.load(TG + t).to(tl.int64)
    m0 = tl.load(TM0 + t)
    m1 = tl.load(TM1 + t)
    n0 = tl.load(TN0 + t)
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm = rm < m1
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    wbase = W + g * N * K
    for k in range(0, K, BK):
        a = tl.load(X + rm[:, None].to(tl.int64) * K + (k + rk)[None, :], mask=mm[:, None], other=0.0)
        b = tl.load(wbase + rn[None, :] * K + (k + rk)[:, None])
        acc += tl.dot(a, b)
    tl.store(Y + rm[:, None].to(tl.int64) * N + rn[None, :], acc.to(tl.bfloat16), mask=mm[:, None])


class Problem:
    def __init__(self, G, pm, N, K, seed=0, device="cuda"):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.G, self.pm, self.N, self.K = G, pm, N, K
        total = G * pm
        self.x = (torch.randn(total, K, generator=gen) * 0.1).to(torch.bfloat16).to(device)
        self.w = (torch.randn(G, N, K, generator=gen) * 0.1).to(torch.bfloat16).to(device)
        self.offs = [g * pm for g in range(G + 1)]
        self.device = device

    def tiles(self, bm):
        return self.G * math.ceil(self.pm / bm) * math.ceil(self.N / BN)

    def arm(self, bm, grid_bm=None, num_warps=8, bk=None):
        bk = bk or (BK if bm <= 128 else 32)   # 256x256 at BK 64 spills (256 VGPRs, 51 spills); at 32 it does not
        tg, tm0, tm1, tn0 = [], [], [], []
        for g in range(self.G):
            a, b = self.offs[g], self.offs[g + 1]
            for m in range(math.ceil((b - a) / bm)):
                for n in range(math.ceil(self.N / BN)):
                    tg.append(g); tm0.append(a + m * bm); tm1.append(b); tn0.append(n * BN)
        dev = lambda v: torch.tensor(v, dtype=torch.int32, device=self.device)
        TG, TM0, TM1, TN0 = dev(tg), dev(tm0), dev(tm1), dev(tn0)
        grid = len(tg) if grid_bm is None else self.tiles(grid_bm)
        y = torch.zeros(self.G * self.pm, self.N, dtype=torch.bfloat16, device=self.device)

        def call():
            _msplit[(grid,)](self.x, self.w, y, TG, TM0, TM1, TN0, self.N, self.K,
                             BM=bm, BN=BN, BK=bk, num_warps=num_warps, num_stages=2)
            return y
        call.grid = grid
        call.y = y
        return call

    def reference(self):
        return torch.cat([self.x[a:b].float() @ self.w[g].float().T
                          for g, (a, b) in enumerate(zip(self.offs[:-1], self.offs[1:]))])


def snr_db(ref, out):
    ref, out = ref.float(), out.float()
    err = (ref - out).pow(2).sum().item()
    return math.inf if err == 0 else 10 * math.log10(ref.pow(2).sum().item() / err)
