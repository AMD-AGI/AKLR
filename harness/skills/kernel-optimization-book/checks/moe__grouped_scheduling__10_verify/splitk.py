"""Variable-K grouped wgrad (dW[g] = X_g^T @ dY_g) with the contraction of a tile split over S workgroups that
add their fp32 partials into one fp32 workspace with atomics, then one cast to bf16. Workgroup `bid` runs slot
`perm[bid]` = (tile, split). With S = 1 there are no atomics: the only order left is the K walk inside the
tile, which `reverse_k` flips. Used to find order changes that do change output bytes (grouped.py's do not)."""
import torch
import triton
import triton.language as tl

BM = BN = 128
BK = 64


@triton.jit
def _wgrad_split(X, DY, W32, PERM, OFFS, M, N, TPG, TN, S, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 REVERSE: tl.constexpr):
    bid = tl.program_id(0)
    slot = tl.load(PERM + bid)
    tile = slot // S
    s = slot % S
    g = tile // TPG
    t = tile % TPG
    tm = t // TN
    tn = t % TN
    k0 = tl.load(OFFS + g)
    k1 = tl.load(OFFS + g + 1)
    nblk = (k1 - k0 + BK - 1) // BK
    per = (nblk + S - 1) // S
    b0 = s * per
    b1 = tl.minimum(b0 + per, nblk)
    rm = tm * BM + tl.arange(0, BM)
    rn = tn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for i in range(b0, b1):
        j = i
        if REVERSE:
            j = b1 - 1 - (i - b0)
        kk = k0 + j * BK + rk
        km = kk < k1
        a = tl.load(X + kk[:, None].to(tl.int64) * M + rm[None, :], mask=km[:, None], other=0.0)
        b = tl.load(DY + kk[:, None].to(tl.int64) * N + rn[None, :], mask=km[:, None], other=0.0)
        acc += tl.dot(tl.trans(a), b)
    ptr = W32 + g.to(tl.int64) * M * N + rm[:, None] * N + rn[None, :]
    if S == 1:
        tl.store(ptr, acc)
    else:
        tl.atomic_add(ptr, acc, sem="relaxed")


class WGradSplit:
    def __init__(self, tokens, M, N, S, seed=0, device="cuda"):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.G, self.M, self.N, self.S = len(tokens), M, N, S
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
        self.T = self.G * self.tpg * S          # slots
        self.w32 = torch.zeros(self.G, M, N, dtype=torch.float32, device=device)

    def arm(self, perm, reverse_k=False):
        p = torch.tensor(perm, dtype=torch.int32, device=self.x.device)
        def call():
            self.w32.zero_()
            _wgrad_split[(self.T,)](self.x, self.dy, self.w32, p, self.offs, self.M, self.N, self.tpg, self.tn,
                                    self.S, BM=BM, BN=BN, BK=BK, REVERSE=reverse_k, num_warps=8, num_stages=2)
            return self.w32.to(torch.bfloat16)
        return call

    def reference(self):
        o = self.offs_list
        return torch.stack([self.x[o[i]:o[i + 1]].float().T @ self.dy[o[i]:o[i + 1]].float()
                            for i in range(self.G)])
