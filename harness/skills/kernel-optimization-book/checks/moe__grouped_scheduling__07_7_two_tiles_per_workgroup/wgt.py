"""Minimal bf16 grouped GEMMs in Triton whose only knob is the table of tiles each workgroup runs: workgroup b runs
entries b*WGT .. b*WGT+WGT-1 of a slot table back to back (an entry with g = -1 is an empty slot). Every arm runs
the same tile body on the same tiles; only how many tiles a workgroup runs, which ones, and the tail body change.

    wgrad (variable K): dW[g] = X_g^T @ dY_g (M x N), K = tokens of group g. With M % 128 == 64 (gpt-oss 2880) the
          last tile row of every group is half height: an entry's H = 1 runs a 64-row body (half the MFMAs, 0.75x
          the bytes, the same K walk), H = 0 the 128-row body with masked rows.
    msplit (forward, NT): Y[rows of g] = X[rows of g] @ W[g]^T, tiles of a group's M tail masked (cheap rows).

Tile lists are group-major (row-major inside a group). Slot tables:
    wgt(k)          consecutive: workgroup b runs tiles k*b .. k*b+k-1
    ends2           workgroup b runs tile b and tile T-1-b (opposite ends of the stream)
    pair_halves     one tile per workgroup, except the half-height tail tiles, two adjacent ones per workgroup
"""
import math
import torch
import triton
import triton.language as tl

BN = 128
BK = 64


@triton.jit
def _wg_body(X, DY, W, OFFS, g, m0, n0, M, N, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    k0 = tl.load(OFFS + g)
    k1 = tl.load(OFFS + g + 1)
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm = rm < M
    nm = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(k0, k1, BK):
        kk = k + rk
        km = kk < k1
        a = tl.load(X + kk[:, None].to(tl.int64) * M + rm[None, :], mask=km[:, None] & mm[None, :], other=0.0)
        b = tl.load(DY + kk[:, None].to(tl.int64) * N + rn[None, :], mask=km[:, None] & nm[None, :], other=0.0)
        acc += tl.dot(tl.trans(a), b)
    tl.store(W + g.to(tl.int64) * M * N + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16),
             mask=mm[:, None] & nm[None, :])


@triton.jit
def _wgrad(X, DY, W, OFFS, SG, SM, SN, SH, M, N, WGT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    bid = tl.program_id(0)
    for j in tl.static_range(WGT):
        e = bid * WGT + j
        g = tl.load(SG + e)
        if g >= 0:
            m0 = tl.load(SM + e)
            n0 = tl.load(SN + e)
            h = tl.load(SH + e)
            if h == 1:
                _wg_body(X, DY, W, OFFS, g, m0, n0, M, N, 64, BN, BK)
            else:
                _wg_body(X, DY, W, OFFS, g, m0, n0, M, N, 128, BN, BK)


@triton.jit
def _ms_body(X, W, Y, g, m0, m1, n0, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm = rm < m1
    nm = rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    wbase = W + g.to(tl.int64) * N * K
    for k in range(0, K, BK):
        a = tl.load(X + rm[:, None].to(tl.int64) * K + (k + rk)[None, :], mask=mm[:, None], other=0.0)
        b = tl.load(wbase + rn[None, :] * K + (k + rk)[:, None], mask=nm[None, :], other=0.0)
        acc += tl.dot(a, b)
    tl.store(Y + rm[:, None].to(tl.int64) * N + rn[None, :], acc.to(tl.bfloat16), mask=mm[:, None] & nm[None, :])


@triton.jit
def _msplit(X, W, Y, SG, SM0, SM1, SN, N, K, WGT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    bid = tl.program_id(0)
    for j in tl.static_range(WGT):
        e = bid * WGT + j
        g = tl.load(SG + e)
        if g >= 0:
            _ms_body(X, W, Y, g, tl.load(SM0 + e), tl.load(SM1 + e), tl.load(SN + e), N, K, 128, BN, BK)


# ---- slot tables (lists of tile indices or None, length = grid * WGT) -------------------------------------------

def wgt(T, k):
    s = list(range(T))
    return s + [None] * ((-T) % k), k


def ends2(T):
    s = []
    for b in range((T + 1) // 2):
        s += [b, T - 1 - b] if b != T - 1 - b else [b, None]
    return s, 2


def pair_halves(tiles):
    """tiles: list of dicts with 'h'. Full tiles one per workgroup, half tiles two adjacent per workgroup."""
    s, halves = [], [i for i, t in enumerate(tiles) if t["h"] == 1]
    for i, t in enumerate(tiles):
        if t["h"] == 0:
            s += [i, None]
    for j in range(0, len(halves), 2):
        s += [halves[j], halves[j + 1] if j + 1 < len(halves) else None]
    return s, 2


def _gen(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def _offs(tokens):
    o = [0]
    for t in tokens:
        o.append(o[-1] + t)
    return o


class WGrad:
    def __init__(self, tokens, M, N, seed=0, device="cuda", half_tail=True):
        gen = _gen(seed)
        self.G, self.M, self.N = len(tokens), M, N
        total = sum(tokens)
        self.x = (torch.randn(total, M, generator=gen) * 0.1).to(torch.bfloat16).to(device)
        self.dy = (torch.randn(total, N, generator=gen) * 0.1).to(torch.bfloat16).to(device)
        self.offs_list = _offs(tokens)
        self.offs = torch.tensor(self.offs_list, dtype=torch.int32, device=device)
        self.w = torch.empty(self.G, M, N, dtype=torch.bfloat16, device=device)
        self.tiles = []
        for g in range(self.G):
            for m0 in range(0, M, 128):
                h = 1 if (half_tail and M - m0 <= 64) else 0
                for n0 in range(0, N, BN):
                    self.tiles.append({"g": g, "m0": m0, "n0": n0, "h": h})
        self.T = len(self.tiles)

    def arm(self, slots, full_tail=False):
        slots, k = slots
        dev = self.x.device
        get = lambda f, d: torch.tensor([self.tiles[i][f] if i is not None else d for i in slots],
                                        dtype=torch.int32, device=dev)
        sg, sm, sn = get("g", -1), get("m0", 0), get("n0", 0)
        sh = get("h", 0) if not full_tail else torch.zeros_like(sg)
        grid = len(slots) // k

        def call():
            _wgrad[(grid,)](self.x, self.dy, self.w, self.offs, sg, sm, sn, sh, self.M, self.N,
                            WGT=k, BN=BN, BK=BK, num_warps=8, num_stages=2)
            return self.w
        return call

    def reference(self):
        o = self.offs_list
        return torch.stack([self.x[o[i]:o[i + 1]].float().T @ self.dy[o[i]:o[i + 1]].float()
                            for i in range(self.G)])


class MSplit:
    def __init__(self, tokens, N, K, seed=0, device="cuda"):
        gen = _gen(seed)
        self.G, self.N, self.K = len(tokens), N, K
        total = sum(tokens)
        self.x = (torch.randn(total, K, generator=gen) * 0.1).to(torch.bfloat16).to(device)
        self.w = (torch.randn(self.G, N, K, generator=gen) * 0.1).to(torch.bfloat16).to(device)
        self.offs = _offs(tokens)
        self.tiles = []
        for g in range(self.G):
            a, b = self.offs[g], self.offs[g + 1]
            for m0 in range(a, b, 128):
                for n0 in range(0, N, BN):
                    self.tiles.append({"g": g, "m0": m0, "m1": b, "n0": n0})
        self.T = len(self.tiles)
        self.y = torch.empty(total, N, dtype=torch.bfloat16, device=device)

    def arm(self, slots):
        slots, k = slots
        dev = self.x.device
        get = lambda f, d: torch.tensor([self.tiles[i][f] if i is not None else d for i in slots],
                                        dtype=torch.int32, device=dev)
        sg, sm0, sm1, sn = get("g", -1), get("m0", 0), get("m1", 0), get("n0", 0)
        grid = len(slots) // k

        def call():
            _msplit[(grid,)](self.x, self.w, self.y, sg, sm0, sm1, sn, self.N, self.K,
                             WGT=k, BN=BN, BK=BK, num_warps=8, num_stages=2)
            return self.y
        return call

    def reference(self):
        return torch.cat([self.x[a:b].float() @ self.w[g].float().T
                          for g, (a, b) in enumerate(zip(self.offs[:-1], self.offs[1:]))])


def snr_db(ref, out):
    ref, out = ref.float(), out.float()
    err = (ref - out).pow(2).sum().item()
    return math.inf if err == 0 else 10 * math.log10(ref.pow(2).sum().item() / err)
