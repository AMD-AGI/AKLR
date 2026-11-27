"""A minimal variable-K grouped wgrad, the structure of moe/grouped_scheduling.md §2's evidence (Turbo's fp8 grouped
wgrad is not on this machine): dW[g] = grad[g]^T @ x[g], grad and x token-major, the tokens of group g the rows
offs[g]:offs[g+1]. One workgroup an output tile (TN x TK), the whole contraction of its group in its loop.

ORDER picks which tile a workgroup id runs (the hardware deals ids to the 8 XCDs round-robin):
  0  identity: id -> (group, tile in a GROUP_M band)
  1  8 contiguous XCD slices of the whole launch (each XCD gets a contiguous run of the identity order)
  2  contiguous remap inside each group, group order kept (E8's arm)
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _slice(pid, total):
    xcd = pid % 8
    q = total // 8
    r = total % 8
    return xcd * q + tl.minimum(xcd, r) + pid // 8


@triton.jit
def _wgrad(Gp, Xp, Wp, Offs, N: tl.constexpr, K: tl.constexpr, NG, TN: tl.constexpr, TK: tl.constexpr,
           BT: tl.constexpr, ORDER: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    tiles_n: tl.constexpr = N // TN
    tiles_k: tl.constexpr = K // TK
    per: tl.constexpr = tiles_n * tiles_k
    if ORDER == 1:
        pid = _slice(pid, NG * per)
    if ORDER == 2:
        pid = (pid // per) * per + _slice(pid % per, per)
    g = pid // per
    t = pid % per
    in_band: tl.constexpr = GROUP_M * tiles_k
    first_n = (t // in_band) * GROUP_M
    size = tl.minimum(tiles_n - first_n, GROUP_M)
    pn = first_n + (t % in_band) % size
    pk = (t % in_band) // size
    start = tl.load(Offs + g)
    end = tl.load(Offs + g + 1)
    rn = pn * TN + tl.arange(0, TN)
    rk = pk * TK + tl.arange(0, TK)
    acc = tl.zeros((TN, TK), dtype=tl.float32)
    for t0 in range(start, end, BT):
        rows = t0 + tl.arange(0, BT)
        m = rows < end
        a = tl.load(Gp + rows[None, :].to(tl.int64) * N + rn[:, None], mask=m[None, :], other=0.0)
        b = tl.load(Xp + rows[:, None].to(tl.int64) * K + rk[None, :], mask=m[:, None], other=0.0)
        acc += tl.dot(a, b)
    out = Wp + g.to(tl.int64) * N * K + rn[:, None] * K + rk[None, :]
    tl.store(out, acc.to(Wp.dtype.element_ty))


def run(grad, x, offs, dw, order=0, group_m=2, tn=128, tk=128, bt=64):
    groups = offs.numel() - 1
    n, k = grad.shape[1], x.shape[1]
    grid = (groups * (n // tn) * (k // tk),)
    _wgrad[grid](grad, x, dw, offs, n, k, groups, tn, tk, bt, order, group_m, num_warps=8, num_stages=2)
    return dw
