"""Minimal bf16 (grouped) M-split GEMM in Triton whose knobs are the tile ORDER only: GROUP_M (band width in M
blocks; tiles column-major inside a band, bands of one group in turn, groups in turn) and the XCD placement of that
order. Every arm runs the same tile code on the same tiles, so outputs are bit-identical across GROUP_M / placement.

    Y[rows of g] = X[rows of g] @ W[g]^T   (layout "nt": W[g] is N x K, K contiguous)
    Y[rows of g] = X[rows of g] @ W[g]     (layout "nn": W[g] is K x N, N contiguous)

Placements (bid -> position in the band order; the hardware sends bid to XCD bid % 8):
    slices   eight contiguous slices of the order, one per XCD (Triton remap_xcd style): each XCD walks its own bands
    deal(R)  runs of R consecutive tiles of the order dealt to the XCDs in turn (band-cyclic deal)
    identity bid = position (consecutive tiles of a band spread over the 8 XCDs)
G = 1 is a dense GEMM.
"""
import math
import torch
import triton
import triton.language as tl

XCDS = 8


@triton.jit
def _gemm(X, W, Y, PERM, TG, TM0, TM1, TN0, N, K,
          NN: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    bid = tl.program_id(0)
    t = tl.load(PERM + bid)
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
        if NN:
            b = tl.load(wbase + (k + rk)[:, None].to(tl.int64) * N + rn[None, :])
        else:
            b = tl.load(wbase + rn[None, :].to(tl.int64) * K + (k + rk)[:, None])
        acc += tl.dot(a, b)
    tl.store(Y + rm[:, None].to(tl.int64) * N + rn[None, :], acc.to(tl.bfloat16), mask=mm[:, None])


def _slots(T):
    return [list(range(x, T, XCDS)) for x in range(XCDS)]


def _place(lists, T):
    perm = [-1] * T
    over, free = [], []
    slots = _slots(T)
    for x in range(XCDS):
        n = min(len(slots[x]), len(lists[x]))
        for s, t in zip(slots[x][:n], lists[x][:n]):
            perm[s] = t
        over += lists[x][n:]
        free += slots[x][n:]
    free.sort()
    for s, t in zip(free, over):
        perm[s] = t
    assert sorted(perm) == list(range(T))
    return perm


def slices(T):
    counts = [len(s) for s in _slots(T)]
    lists, start = [], 0
    for c in counts:
        lists.append(list(range(start, start + c)))
        start += c
    return _place(lists, T)


def deal(T, run):
    runs = [list(range(i, min(i + run, T))) for i in range(0, T, run)]
    return _place([sum(runs[x::XCDS], []) for x in range(XCDS)], T)


def identity(T):
    return list(range(T))


class Problem:
    def __init__(self, tokens, N, K, layout="nt", BM=128, BN=128, BK=64, seed=0, device="cuda"):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.G, self.N, self.K, self.layout = len(tokens), N, K, layout
        self.BM, self.BN, self.BK = BM, BN, BK
        assert N % BN == 0 and K % BK == 0
        total = sum(tokens)
        self.x = (torch.randn(total, K, generator=gen) * 0.1).to(torch.bfloat16).to(device)
        shape = (self.G, N, K) if layout == "nt" else (self.G, K, N)
        self.w = (torch.randn(*shape, generator=gen) * 0.1).to(torch.bfloat16).to(device)
        self.offs = [0]
        for t in tokens:
            self.offs.append(self.offs[-1] + t)
        self.y = torch.empty(total, N, dtype=torch.bfloat16, device=device)
        self.mblocks = [(b - a + BM - 1) // BM for a, b in zip(self.offs[:-1], self.offs[1:])]
        self.T = sum(self.mblocks) * (N // BN)
        self.device = device

    def arm(self, group_m, placement="slices", run=None):
        """A launch with band width group_m and the given XCD placement (run in tiles for 'deal')."""
        BM, BN = self.BM, self.BN
        tg, tm0, tm1, tn0 = [], [], [], []
        for g in range(self.G):
            a, b = self.offs[g], self.offs[g + 1]
            for band in range(0, self.mblocks[g], group_m):
                size = min(group_m, self.mblocks[g] - band)
                for n in range(self.N // BN):
                    for m in range(band, band + size):
                        tg.append(g); tm0.append(a + m * BM); tm1.append(b); tn0.append(n * BN)
        T = len(tg)
        perm = {"slices": lambda: slices(T), "identity": lambda: identity(T),
                "deal": lambda: deal(T, run)}[placement]()
        dev = lambda v: torch.tensor(v, dtype=torch.int32, device=self.device)
        p, tg, tm0, tm1, tn0 = dev(perm), dev(tg), dev(tm0), dev(tm1), dev(tn0)
        nn = self.layout == "nn"
        def call():
            _gemm[(T,)](self.x, self.w, self.y, p, tg, tm0, tm1, tn0, self.N, self.K,
                        NN=nn, BM=BM, BN=BN, BK=self.BK, num_warps=8, num_stages=2)
            return self.y
        return call

    def reference(self, rows=4096):
        """fp32 reference on the first `rows` rows of every group (enough to check the tile code)."""
        outs, idx = [], []
        for g, (a, b) in enumerate(zip(self.offs[:-1], self.offs[1:])):
            b = min(b, a + rows)
            w = self.w[g].float()
            outs.append(self.x[a:b].float() @ (w.T if self.layout == "nt" else w))
            idx.append((a, b))
        return outs, idx


def snr_db(prob, out):
    refs, idx = prob.reference()
    err = sig = 0.0
    for r, (a, b) in zip(refs, idx):
        o = out[a:b].float()
        err += (r - o).pow(2).sum().item()
        sig += r.pow(2).sum().item()
    return math.inf if err == 0 else 10 * math.log10(sig / err)
