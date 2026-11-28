"""A minimal variable-K grouped wgrad (Turbo's fp8 grouped wgrad is not on this machine): dW[g] = grad[g]^T @ x[g],
grad [M_total, N] and x [M_total, K] token-major, group g the rows offs[g]:offs[g+1]. One workgroup an output tile
(TN x TK), the group's whole contraction in its loop. Derived from the check of moe/grouped_scheduling.md §2.

NUM_XCD is Turbo-style XCD remap of the launch: id -> (id % NUM_XCD) * (grid / NUM_XCD) + id // NUM_XCD (remainder
dealt to the first slices). NUM_XCD = 1 is the hardware round-robin (every XCD takes every 8th tile of the
group-major list); NUM_XCD = 8 gives each XCD one contiguous eighth of the tile list; NUM_XCD = 2 or 4 gives each
group of 8/NUM_XCD XCDs one contiguous 1/NUM_XCD of the list, round-robin inside it.
REVERSE walks the groups last-to-first. Inside a group tiles go in GROUP_M bands.
"""
import triton
import triton.language as tl


@triton.jit
def _wgrad(Gp, Xp, Wp, Offs, N: tl.constexpr, K: tl.constexpr, NG, TN: tl.constexpr, TK: tl.constexpr,
           BT: tl.constexpr, NUM_XCD: tl.constexpr, GROUP_M: tl.constexpr, REVERSE: tl.constexpr):
    pid = tl.program_id(0)
    tiles_n: tl.constexpr = N // TN
    tiles_k: tl.constexpr = K // TK
    per: tl.constexpr = tiles_n * tiles_k
    if NUM_XCD > 1:
        total = NG * per
        s = pid % NUM_XCD
        q = total // NUM_XCD
        r = total % NUM_XCD
        pid = s * q + tl.minimum(s, r) + pid // NUM_XCD
    g = pid // per
    if REVERSE:
        g = NG - 1 - g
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


def run(grad, x, offs, dw, num_xcd=1, group_m=2, reverse=0, tn=128, tk=128, bt=64):
    groups = offs.numel() - 1
    n, k = grad.shape[1], x.shape[1]
    grid = (groups * (n // tn) * (k // tk),)
    _wgrad[grid](grad, x, dw, offs, n, k, groups, tn, tk, bt, num_xcd, group_m, reverse, num_warps=8, num_stages=2)
    return dw
