"""A minimal variable-K grouped GEMM (wgrad form) with token-inner operands, for check_1.

out[g] = A[:, offs[g]:offs[g+1]] @ B[:, offs[g]:offs[g+1]]^T, A [OUT_M, M_total], B [OUT_N, M_total] (tokens are the
contiguous, inner axis, as MX wgrad's column-wise quantized operands are). Each tile runs ceil(M_g / BK) K steps.
GUARD=False bounds the loads only by the row band (k < M_total), as a buffer descriptor's record count does: a
tile whose group length is not a multiple of BK reads the next group's real tokens. GUARD=True masks the last
step at run time to the group's end (the `k_abs < k_iters` guard's role).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _wgrad(a_ptr, b_ptr, out_ptr, offs_ptr, OUT_M, OUT_N, M_total,
           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GUARD: tl.constexpr):
    g = tl.program_id(2)
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    start = tl.load(offs_ptr + g)
    end = tl.load(offs_ptr + g + 1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    steps = tl.cdiv(end - start, BK)
    bound = end if GUARD else M_total
    for s in range(0, steps):
        k = start + s * BK + rk
        km = k < bound
        a = tl.load(a_ptr + rm[:, None] * M_total + k[None, :], mask=(rm[:, None] < OUT_M) & km[None, :], other=0.0)
        b = tl.load(b_ptr + rn[:, None] * M_total + k[None, :], mask=(rn[:, None] < OUT_N) & km[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
    o = out_ptr + g * OUT_M * OUT_N + rm[:, None] * OUT_N + rn[None, :]
    tl.store(o, acc.to(out_ptr.dtype.element_ty), mask=(rm[:, None] < OUT_M) & (rn[None, :] < OUT_N))


def wgrad(a, b, offs, out, guard, BM=128, BN=128, BK=64):
    OUT_M, M_total = a.shape
    OUT_N = b.shape[0]
    G = offs.numel() - 1
    grid = (triton.cdiv(OUT_M, BM), triton.cdiv(OUT_N, BN), G)
    _wgrad[grid](a, b, out, offs, OUT_M, OUT_N, M_total, BM=BM, BN=BN, BK=BK, GUARD=guard, num_warps=8)
    return out


def pad_groups(a, b, sizes, BK):
    """Copy each group into a band padded with zeros to a multiple of BK tokens; returns a, b, offs."""
    padded = [((s + BK - 1) // BK) * BK for s in sizes]
    total = sum(padded)
    ap = torch.zeros(a.shape[0], total, dtype=a.dtype, device=a.device)
    bp = torch.zeros(b.shape[0], total, dtype=b.dtype, device=b.device)
    src = dst = 0
    for s, p in zip(sizes, padded):
        ap[:, dst:dst + s] = a[:, src:src + s]
        bp[:, dst:dst + s] = b[:, src:src + s]
        src += s
        dst += p
    offs = torch.tensor([0] + list(torch.tensor(padded).cumsum(0).tolist()), dtype=torch.int32, device=a.device)
    return ap, bp, offs
