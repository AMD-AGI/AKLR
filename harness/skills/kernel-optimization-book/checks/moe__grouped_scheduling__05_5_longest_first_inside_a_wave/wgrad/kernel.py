"""A minimal variable-K grouped wgrad (copied from moe__grouped_scheduling__02_2's check, ORDER 0 only), with the
walk direction over the groups as the knob: dW[g] = grad[g]^T @ x[g], grad and x token-major, the tokens of group g
the rows offs[g]:offs[g+1]. One workgroup an output tile (TN x TK), the whole contraction of its group in its loop,
tiles in group-major order with GROUP_M bands inside a group.

DIR picks which group a workgroup id's slot runs:
  0  group-major: slot s -> group s
  1  unconditional reverse: slot s -> group NG-1-s
  2  direction from two half-sums of the offsets, on the device: reverse when the second half of the groups holds
     more tokens (offs[NG] - offs[NG//2] > offs[NG//2]), the MX4:1866-1876 rule
  3  full descending rank: slot s -> PERM[s] (PERM computed on the host from the sizes, stable; the ideal list order)
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _wgrad(Gp, Xp, Wp, Offs, Perm, N: tl.constexpr, K: tl.constexpr, NG, TN: tl.constexpr, TK: tl.constexpr,
           BT: tl.constexpr, DIR: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    tiles_n: tl.constexpr = N // TN
    tiles_k: tl.constexpr = K // TK
    per: tl.constexpr = tiles_n * tiles_k
    s = pid // per
    t = pid % per
    if DIR == 0:
        g = s
    elif DIR == 1:
        g = NG - 1 - s
    elif DIR == 2:
        half = tl.load(Offs + NG // 2)
        total = tl.load(Offs + NG)
        g = tl.where(total - half > half, NG - 1 - s, s)
    else:
        g = tl.load(Perm + s)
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


def run(grad, x, offs, perm, dw, direction=0, group_m=2, tn=128, tk=128, bt=64):
    groups = offs.numel() - 1
    n, k = grad.shape[1], x.shape[1]
    grid = (groups * (n // tn) * (k // tk),)
    _wgrad[grid](grad, x, dw, offs, perm, n, k, groups, tn, tk, bt, direction, group_m, num_warps=8, num_stages=2)
    return dw
