"""Minimal bf16 grouped GEMMs in Triton whose only knob is a permutation of the workgroup id: workgroup `bid`
computes tile `perm[bid]` of a group-major tile list. Every arm runs the same code on the same tiles, so outputs are
bit-identical; only which XCD (hardware: bid % 8) runs a tile, and when it is dispatched, changes.

    msplit:  M split per group (MoE expert forward, NT): Y[rows of g] = X[rows of g] @ W[g]^T, W[g] is N x K.
             Tiles of a group are listed in GROUP_M = 2 bands (column-major inside a band), groups in order.
    wgrad:   variable K: dW[g] = X_g^T @ dY_g (M x N), K = tokens of group g; every group has the same tiles,
             listed row-major per group, groups in order.

Permutations (all bijections on 0..T-1):
    identity            tile = bid (hardware round-robin of consecutive tiles over the 8 XCDs)
    deal(run)           XCD band deal: runs of `run` consecutive tiles; XCD x gets runs x, x+8, ... (GH:2694 style)
    slices8             eight contiguous slices: XCD x gets tiles [start_x, start_x + count_x)
    interleave(band)    dispatch order band 0 of every group, then band 1, ... (FP8:2024 style); band in tiles
    then optionally slices8 on top of an interleaved order (the E17 collapse arm).
"""
import torch
import triton
import triton.language as tl

BM = BN = 128
BK = 64
XCDS = 8


@triton.jit
def _msplit(X, W, Y, PERM, TG, TM0, TM1, TN0, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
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
        b = tl.load(wbase + rn[None, :] * K + (k + rk)[:, None])
        acc += tl.dot(a, b)
    tl.store(Y + rm[:, None].to(tl.int64) * N + rn[None, :], acc.to(tl.bfloat16), mask=mm[:, None])


@triton.jit
def _wgrad(X, DY, W, PERM, OFFS, M, N, TPG, TN, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    bid = tl.program_id(0)
    tile = tl.load(PERM + bid)
    g = tile // TPG
    t = tile % TPG
    tm = t // TN
    tn = t % TN
    k0 = tl.load(OFFS + g)
    k1 = tl.load(OFFS + g + 1)
    rm = tm * BM + tl.arange(0, BM)
    rn = tn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(k0, k1, BK):
        kk = k + rk
        km = kk < k1
        a = tl.load(X + kk[:, None].to(tl.int64) * M + rm[None, :], mask=km[:, None], other=0.0)
        b = tl.load(DY + kk[:, None].to(tl.int64) * N + rn[None, :], mask=km[:, None], other=0.0)
        acc += tl.dot(tl.trans(a), b)
    tl.store(W + g.to(tl.int64) * M * N + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16))


# ---- permutations ---------------------------------------------------------------------------------------------

def _slots(T):
    """Hardware slots per XCD: the bids b with b % 8 == x, ascending."""
    return [list(range(x, T, XCDS)) for x in range(XCDS)]


def _place(lists, T):
    """perm[bid] from per-XCD tile lists (their union is 0..T-1); overflow goes to free slots in order."""
    perm = [-1] * T
    over = []
    slots = _slots(T)
    free = []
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


def identity(order):
    return list(order)


def deal(order, run):
    T = len(order)
    runs = [order[i:i + run] for i in range(0, T, run)]
    lists = [sum(runs[x::XCDS], []) for x in range(XCDS)]
    return _place(lists, T)


def slices8(order):
    T = len(order)
    counts = [len(s) for s in _slots(T)]
    lists, start = [], 0
    for c in counts:
        lists.append(list(order[start:start + c]))
        start += c
    return _place(lists, T)


def interleave(G, tpg, band):
    """Group-major tile ids in dispatch order: band 0 of all groups, band 1 of all groups, ..."""
    out = []
    for b0 in range(0, tpg, band):
        for g in range(G):
            out += [g * tpg + t for t in range(b0, min(b0 + band, tpg))]
    return out


# ---- inputs and launches ----------------------------------------------------------------------------------------

def _gen(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


class MSplit:
    def __init__(self, tokens, N, K, seed=0, device="cuda"):
        gen = _gen(seed)
        self.G, self.N, self.K = len(tokens), N, K
        total = sum(tokens)
        self.x = (torch.randn(total, K, generator=gen) * 0.1).to(torch.bfloat16).to(device)
        self.w = (torch.randn(self.G, N, K, generator=gen) * 0.1).to(torch.bfloat16).to(device)
        self.offs = [0]
        for t in tokens:
            self.offs.append(self.offs[-1] + t)
        tg, tm0, tm1, tn0 = [], [], [], []
        for g in range(self.G):
            a, b = self.offs[g], self.offs[g + 1]
            mblocks = (b - a + BM - 1) // BM
            for band in range(0, mblocks, 2):          # GROUP_M = 2, column-major inside a band
                size = min(2, mblocks - band)
                for n in range(N // BN):
                    for m in range(band, band + size):
                        tg.append(g); tm0.append(a + m * BM); tm1.append(b); tn0.append(n * BN)
        dev = lambda v: torch.tensor(v, dtype=torch.int32, device=device)
        self.tg, self.tm0, self.tm1, self.tn0 = dev(tg), dev(tm0), dev(tm1), dev(tn0)
        self.T = len(tg)
        self.tiles_per_mblock = N // BN
        self.y = torch.empty(total, N, dtype=torch.bfloat16, device=device)

    def arm(self, perm):
        p = torch.tensor(perm, dtype=torch.int32, device=self.x.device)
        def call():
            _msplit[(self.T,)](self.x, self.w, self.y, p, self.tg, self.tm0, self.tm1, self.tn0, self.N, self.K,
                               BM=BM, BN=BN, BK=BK, num_warps=8, num_stages=2)
            return self.y
        return call

    def reference(self):
        return torch.cat([self.x[a:b].float() @ self.w[g].float().T
                          for g, (a, b) in enumerate(zip(self.offs[:-1], self.offs[1:]))])


class WGrad:
    def __init__(self, tokens, M, N, seed=0, device="cuda"):
        gen = _gen(seed)
        self.G, self.M, self.N = len(tokens), M, N
        total = sum(tokens)
        self.x = (torch.randn(total, M, generator=gen) * 0.1).to(torch.bfloat16).to(device)
        self.dy = (torch.randn(total, N, generator=gen) * 0.1).to(torch.bfloat16).to(device)
        offs = [0]
        for t in tokens:
            offs.append(offs[-1] + t)
        self.offs_list = offs
        self.offs = torch.tensor(offs, dtype=torch.int32, device=device)
        self.tn = N // BN
        self.tpg = (M // BM) * self.tn
        self.T = self.G * self.tpg
        self.w = torch.empty(self.G, M, N, dtype=torch.bfloat16, device=device)

    def arm(self, perm):
        p = torch.tensor(perm, dtype=torch.int32, device=self.x.device)
        def call():
            _wgrad[(self.T,)](self.x, self.dy, self.w, p, self.offs, self.M, self.N, self.tpg, self.tn,
                              BM=BM, BN=BN, BK=BK, num_warps=8, num_stages=2)
            return self.w
        return call

    def reference(self):
        o = self.offs_list
        return torch.stack([self.x[o[i]:o[i + 1]].float().T @ self.dy[o[i]:o[i + 1]].float()
                            for i in range(self.G)])


def snr_db(ref, out):
    import math
    ref, out = ref.float(), out.float()
    err = (ref - out).pow(2).sum().item()
    return math.inf if err == 0 else 10 * math.log10(ref.pow(2).sum().item() / err)
