"""A minimal M-split grouped GEMM (NT: C[rows of g] = A[rows of g] @ B[g].T) in Triton, to put the order of
"exit" and "XCD remap" under a test. The grid is the static upper bound (ceil(M_total/BM) + G) * n_blocks; the
live tile count and a (group, first row, rows) table per live M tile are built on the device beforehand (the
same for both arms, outside the timed call).

ORDER = 0: exit on the raw block id (bid >= live), then remap over live      (the page's prescribed order)
ORDER = 1: remap over the grid bound, then exit on the remapped id (>= live) (the order line 120 warns about)
ORDER = 2: remap over live, then exit on the remapped id                     (line 126's order)

The remap is FlyDSL MOE1's (aiter moe_2stage_a16wmix/gemm1.py `_xcd`, without its M-group swizzle):
xc = pid % 8; wgid = xc * (bound // 8) + min(xc, bound % 8) + pid // 8 -- a bijection of [0, bound).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _remap(pid, bound):
    q = bound // 8
    r = bound % 8
    xc = pid % 8
    return xc * q + tl.minimum(xc, r) + pid // 8


@triton.jit
def grouped_kernel(A, B, C, tab_g, tab_row, tab_rows, live, grid_bound, N, K, count,
                   ORDER: tl.constexpr, COUNT: tl.constexpr, NB: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    bid = tl.program_id(0)
    if ORDER == 0:
        if bid >= live:
            return
        pid = _remap(bid, live)
    elif ORDER == 1:
        pid = _remap(bid, grid_bound)
        if pid >= live:
            return
    else:
        pid = _remap(bid, live)
        if pid >= live:
            return
    if COUNT:
        tl.atomic_add(count + pid, 1)
    mt = pid // NB
    nt = pid % NB
    g = tl.load(tab_g + mt)
    row0 = tl.load(tab_row + mt)
    rows = tl.load(tab_rows + mt)
    offs_m = tl.arange(0, BM)
    offs_n = nt * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_ok = offs_m < rows
    n_ok = offs_n < N
    a_ptr = A + (row0 + offs_m)[:, None].to(tl.int64) * K + offs_k[None, :]
    b_ptr = B + g.to(tl.int64) * N * K + offs_n[None, :].to(tl.int64) * K + offs_k[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        k_ok = (k + offs_k) < K
        a = tl.load(a_ptr, mask=m_ok[:, None] & k_ok[None, :], other=0.0)
        b = tl.load(b_ptr, mask=n_ok[None, :] & k_ok[:, None], other=0.0)
        acc += tl.dot(a, b)
        a_ptr += BK
        b_ptr += BK
    c_ptr = C + (row0 + offs_m)[:, None].to(tl.int64) * N + offs_n[None, :]
    tl.store(c_ptr, acc.to(tl.bfloat16), mask=m_ok[:, None] & n_ok[None, :])


class Problem:
    """Inputs, tile table and grid of one grouped GEMM place."""

    def __init__(self, lens, N, K, BM=256, BN=256, BK=64, seed=0):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.lens = [int(x) for x in lens]
        self.G, self.N, self.K, self.BM, self.BN, self.BK = len(lens), N, K, BM, BN, BK
        self.M = sum(self.lens)
        self.A = (torch.randn(self.M, K, device="cuda", generator=gen) * 0.1).to(torch.bfloat16)
        self.B = (torch.randn(self.G, N, K, device="cuda", generator=gen) * 0.1).to(torch.bfloat16)
        self.C = torch.empty(self.M, N, device="cuda", dtype=torch.bfloat16)
        self.NB = triton.cdiv(N, BN)
        # device-built tile table (cumsum + searchsorted, as Turbo's bf16 kernels): one row per live M tile
        lens_t = torch.tensor(self.lens, device="cuda", dtype=torch.int64)
        offs = torch.cumsum(lens_t, 0) - lens_t
        mt = (lens_t + BM - 1) // BM
        tstart = torch.cumsum(mt, 0) - mt
        n_live_m = int(mt.sum().item())
        idx = torch.arange(n_live_m, device="cuda")
        g = torch.searchsorted(torch.cumsum(mt, 0), idx, right=True)
        local = idx - tstart[g]
        self.tab_g = g.to(torch.int32).contiguous()
        self.tab_row = (offs[g] + local * BM).to(torch.int32).contiguous()
        self.tab_rows = torch.clamp(lens_t[g] - local * BM, max=BM).to(torch.int32).contiguous()
        self.live = n_live_m * self.NB
        self.grid = (triton.cdiv(self.M, BM) + self.G) * self.NB
        self.count = torch.zeros(self.live, device="cuda", dtype=torch.int32)

    def launch(self, order, count=False):
        grouped_kernel[(self.grid,)](
            self.A, self.B, self.C, self.tab_g, self.tab_row, self.tab_rows, self.live, self.grid,
            self.N, self.K, self.count, ORDER=order, COUNT=count, NB=self.NB,
            BM=self.BM, BN=self.BN, BK=self.BK, num_warps=8, num_stages=2)
        return self.C

    def reference(self):
        out = torch.empty_like(self.C)
        r = 0
        for g, L in enumerate(self.lens):
            if L:
                out[r:r + L] = (self.A[r:r + L].float() @ self.B[g].float().T).to(torch.bfloat16)
            r += L
        return out

    def tile_counts(self, order):
        self.count.zero_()
        self.launch(order, count=True)
        torch.cuda.synchronize()
        return self.count.clone()


def snr_db(out, ref):
    out, ref = out.float(), ref.float()
    noise = (out - ref).pow(2).sum().item()
    return float("inf") if noise == 0 else 10 * torch.log10(ref.pow(2).sum() / noise).item()


def simulate_xcd_tiles(live, grid, order):
    """Live tiles each XCD (bid % 8) runs, from the arm's index arithmetic, in Python."""
    def remap(pid, bound):
        q, r = divmod(bound, 8)
        xc = pid % 8
        return xc * q + min(xc, r) + pid // 8
    per = [0] * 8
    for bid in range(grid):
        if order == 0:
            ok = bid < live
        elif order == 1:
            ok = remap(bid, grid) < live
        else:
            ok = remap(bid, live) < live
        per[bid % 8] += ok
    return per
