"""A grouped bf16 weight-gradient GEMM, dW[g] = X[g]^T dY[g] (contraction over the tokens of group g), with a split
of the token axis chosen on the device: splits = min(8, next_pow2(ceil(M_g / 2048))), so 1, 2, 4 or 8. Each split's
chunk is ceil(M_g * recip[splits]) rounded up to BK, read from a precomputed reciprocal table. Partials go to a
workspace [8, G, H, I] and are summed in fixed order (deterministic). `table="full"` has 1/1, 1/2, 1/4, 1/8;
`table="missing8"` lacks the entry for 8 (0 there): every group the policy sends to 8 splits loses its contraction,
without a fault and identically on every call."""
import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(x, dy, ws, offs, recip, G, H, I, n_tiles_i, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0)
    g = tl.program_id(1)
    split = tl.program_id(2)
    start = tl.load(offs + g)
    M = tl.load(offs + g + 1) - start
    need = (M + 2047) // 2048
    s = tl.where(need <= 1, 1, tl.where(need <= 2, 2, tl.where(need <= 4, 4, 8)))
    r = tl.load(recip + s)
    chunk = tl.math.ceil(M.to(tl.float32) * r).to(tl.int32)
    chunk = (chunk + BK - 1) // BK * BK
    lo = split * chunk
    hi = tl.minimum(lo + chunk, M)
    hi = tl.where(split < s, hi, lo)
    th = tile // n_tiles_i
    ti = tile % n_tiles_i
    rh = th * BM + tl.arange(0, BM)
    ri = ti * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(lo, hi, BK):
        rk = k + tl.arange(0, BK)
        mk = rk < hi
        a = tl.load(x + (start + rk)[None, :] * H + rh[:, None], mask=mk[None, :], other=0.0)   # X^T tile [BM, BK]
        b = tl.load(dy + (start + rk)[:, None] * I + ri[None, :], mask=mk[:, None], other=0.0)  # [BK, BN]
        acc += tl.dot(a, b)
    out = ws + ((split * G + g) * H + rh[:, None]) * I + ri[None, :]
    tl.store(out, acc)


def tables(device="cuda"):
    full = torch.tensor([0, 1.0, 0.5, 0, 0.25, 0, 0, 0, 0.125], dtype=torch.float32, device=device)
    missing = full.clone()
    missing[8] = 0.0
    return {"full": full, "missing8": missing}


def wgrad(x, dy, offs, recip, G, H, I, BM=64, BN=64, BK=64):
    ws = torch.empty(8, G, H, I, dtype=torch.float32, device=x.device)
    nti = triton.cdiv(I, BN)
    _kernel[(triton.cdiv(H, BM) * nti, G, 8)](x, dy, ws, offs, recip, G, H, I, nti, BM=BM, BN=BN, BK=BK,
                                              num_warps=4)
    return ws.sum(0)


def reference(x, dy, sizes):
    out, start = [], 0
    for m in sizes:
        out.append(x[start:start + m].float().t() @ dy[start:start + m].float())
        start += m
    return torch.stack(out)


def snr_db(out, ref):
    noise = (out - ref).pow(2).sum().item()
    return float("inf") if noise == 0 else 10.0 * torch.log10(ref.pow(2).sum() / noise).item()
