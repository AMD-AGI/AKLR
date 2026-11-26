"""A minimal variable-K grouped wgrad (dW[g] = X_g^T @ dY_g, K = tokens of group g) in Triton, bf16, one 128x128
tile per workgroup, with the XCD placement of tiles as the only knob. Every arm computes the same tiles with the
same code; only which bid (and so which XCD, bid % 8) gets which tile changes.

    run = 1      identity: tile L = bid, so the hardware's bid % 8 spreads every group over the 8 XCDs
    run = R      runs of R consecutive tiles dealt to the XCDs in turn
    run = 0      eight contiguous slices: XCD x gets tiles [x*T/8, (x+1)*T/8), i.e. whole groups
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _wgrad(X, DY, W, OFFS, T, M, N, TPG, TN,
           RUN: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    bid = tl.program_id(0)
    xcd = bid % 8
    local = bid // 8
    if RUN == 0:
        tile = xcd * (T // 8) + local
    else:
        tile = ((local // RUN) * 8 + xcd) * RUN + local % RUN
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


BM = BN = 128
BK = 64


def make(tokens, M, N, device="cuda", seed=0):
    """Inputs of one place: tokens per group (list), dW of M x N per group."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total = sum(tokens)
    x = (torch.randn(total, M, generator=gen) * 0.1).to(torch.bfloat16).to(device)
    dy = (torch.randn(total, N, generator=gen) * 0.1).to(torch.bfloat16).to(device)
    offs = torch.tensor([0] + list(torch.tensor(tokens).cumsum(0).tolist()), dtype=torch.int32, device=device)
    w = torch.empty(len(tokens), M, N, dtype=torch.bfloat16, device=device)
    return x, dy, offs, w


def launch(x, dy, offs, w, run):
    G, M, N = w.shape
    assert M % BM == 0 and N % BN == 0
    tpg = (M // BM) * (N // BN)
    T = G * tpg
    assert T % (8 * max(run, 1)) == 0, (T, run)
    _wgrad[(T,)](x, dy, w, offs, T, M, N, tpg, N // BN, RUN=run, BM=BM, BN=BN, BK=BK, num_warps=8, num_stages=2)
    return w


def reference(x, dy, offs):
    o = offs.tolist()
    return torch.stack([(x[o[i]:o[i + 1]].float().T @ dy[o[i]:o[i + 1]].float()) for i in range(len(o) - 1)])
