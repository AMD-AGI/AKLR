"""A minimal variable-K grouped wgrad (dW[g] = X_g^T @ dY_g, K = tokens of group g) in Triton, bf16, 128x128 tiles,
tile t = (group t // TPG, position t % TPG) in group-major order, with the grid's structure as the only knob. Every
arm runs the same tile body (_tile) on the same tiles; only which workgroup runs which tile, and how many, changes.

    mode 0   one tile per workgroup: grid T, workgroup b runs tile b
    mode 1   persistent grid-stride: grid P, worker w runs tiles w, w + P, w + 2P, ... (P = 256: the CU count;
             P = 512: a grid capped at 2x the CU count)
    mode 2   persistent across groups: grid TPG, worker p runs position p of every group in turn (E30's form)
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _tile(X, DY, W, OFFS, tile, M, N, TPG, TN, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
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
        a = tl.load(X + kk[:, None] * M + rm[None, :], mask=km[:, None], other=0.0)   # [BK, BM]
        b = tl.load(DY + kk[:, None] * N + rn[None, :], mask=km[:, None], other=0.0)  # [BK, BN]
        acc += tl.dot(tl.trans(a), b)
    tl.store(W + g * M * N + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16))


@triton.jit
def _wgrad(X, DY, W, OFFS, T, G, M, N, TPG, TN,
           MODE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    if MODE == 0:
        _tile(X, DY, W, OFFS, pid, M, N, TPG, TN, BM, BN, BK)
    elif MODE == 1:
        for tile in range(pid, T, tl.num_programs(0)):
            _tile(X, DY, W, OFFS, tile, M, N, TPG, TN, BM, BN, BK)
    else:
        for g in range(0, G):
            _tile(X, DY, W, OFFS, g * TPG + pid, M, N, TPG, TN, BM, BN, BK)


BM = BN = 128
BK = 64
COMPILED = {}


def make(tokens, M, N, device="cuda", seed=0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total = sum(tokens)
    x = (torch.randn(total, M, generator=gen) * 0.1).to(torch.bfloat16).to(device)
    dy = (torch.randn(total, N, generator=gen) * 0.1).to(torch.bfloat16).to(device)
    offs = torch.tensor([0] + list(torch.tensor(tokens).cumsum(0).tolist()), dtype=torch.int32, device=device)
    w = torch.empty(len(tokens), M, N, dtype=torch.bfloat16, device=device)
    return x, dy, offs, w


def launch(x, dy, offs, w, mode, grid=None):
    G, M, N = w.shape
    assert M % BM == 0 and N % BN == 0
    tpg = (M // BM) * (N // BN)
    T = G * tpg
    grid = {0: T, 1: grid, 2: tpg}[mode]
    k = _wgrad[(grid,)](x, dy, w, offs, T, G, M, N, tpg, N // BN, MODE=mode, BM=BM, BN=BN, BK=BK,
                        num_warps=8, num_stages=2)
    COMPILED[mode] = k
    return w


def regs(mode):
    k = COMPILED.get(mode)
    return (getattr(k, "n_regs", None), getattr(k, "n_spills", None)) if k is not None else (None, None)


def reference(x, dy, offs):
    o = offs.tolist()
    return torch.stack([(x[o[i]:o[i + 1]].float().T @ dy[o[i]:o[i + 1]].float()) for i in range(len(o) - 1)])
