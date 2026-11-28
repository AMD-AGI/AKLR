"""A minimal grouped variable-K wgrad (dW[g] = dY_g^T @ X_g, contraction over the group's M_g rows), fp8 e4m3
operands, one tensorwise scale per operand, fp32 accumulate, bf16 out. Two K-loop bodies, nothing else differs:
masked chunked (every chunk's loads masked against M_g) and exact-trip (M_g // BM unmasked chunks, then one masked
tail only when M_g is not a multiple of BM). A stand-in for the Turbo kernel of E11/E12, which is not on this machine."""
import torch
import triton
import triton.language as tl


@triton.jit
def _wgrad(dy_ptr, x_ptr, out_ptr, offs_ptr, N, K, scale, EXACT: tl.constexpr,
           BN: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    g = tl.program_id(1)
    tiles_k = tl.cdiv(K, BK)
    pn = pid // tiles_k
    pk = pid % tiles_k
    start = tl.load(offs_ptr + g)
    m_g = tl.load(offs_ptr + g + 1) - start
    rn = pn * BN + tl.arange(0, BN)
    rk = pk * BK + tl.arange(0, BK)
    rm = tl.arange(0, BM)
    dy = dy_ptr + (start + rm)[:, None].to(tl.int64) * N + rn[None, :]
    x = x_ptr + (start + rm)[:, None].to(tl.int64) * K + rk[None, :]
    acc = tl.zeros((BN, BK), dtype=tl.float32)
    if EXACT:
        full = m_g // BM
        for i in range(0, full):
            a = tl.load(dy)
            b = tl.load(x)
            acc += tl.dot(tl.trans(a), b)
            dy += BM * N
            x += BM * K
        rem = m_g - full * BM
        if rem > 0:
            msk = rm < rem
            a = tl.load(dy, mask=msk[:, None], other=0.0)
            b = tl.load(x, mask=msk[:, None], other=0.0)
            acc += tl.dot(tl.trans(a), b)
    else:
        for i in range(0, tl.cdiv(m_g, BM)):
            msk = (i * BM + rm) < m_g
            a = tl.load(dy, mask=msk[:, None], other=0.0)
            b = tl.load(x, mask=msk[:, None], other=0.0)
            acc += tl.dot(tl.trans(a), b)
            dy += BM * N
            x += BM * K
    acc = acc * scale
    o = out_ptr + g.to(tl.int64) * N * K + rn[:, None] * K + rk[None, :]
    tl.store(o, acc.to(tl.bfloat16))


class Wgrad:
    def __init__(self, sizes, n, k, exact, seed=0, bn=128, bk=128, bm=64, warps=8, stages=2):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        total = sum(sizes)
        self.n, self.k, self.exact = n, k, exact
        self.cfg = (bn, bk, bm, warps, stages)
        self.dy = (torch.randn(total, n, device="cuda", generator=gen) * 2).to(torch.float8_e4m3fn)
        self.x = (torch.randn(total, k, device="cuda", generator=gen) * 2).to(torch.float8_e4m3fn)
        offs = [0]
        for s in sizes:
            offs.append(offs[-1] + s)
        self.offs_list = offs
        self.offs = torch.tensor(offs, device="cuda", dtype=torch.int32)
        self.out = torch.empty(len(sizes), n, k, device="cuda", dtype=torch.bfloat16)
        self.scale = 0.5

    def __call__(self):
        bn, bk, bm, warps, stages = self.cfg
        grid = (triton.cdiv(self.n, bn) * triton.cdiv(self.k, bk), len(self.offs_list) - 1)
        _wgrad[grid](self.dy, self.x, self.out, self.offs, self.n, self.k, self.scale, EXACT=self.exact,
                     BN=bn, BK=bk, BM=bm, num_warps=warps, num_stages=stages)

    def reference(self):
        ref = torch.empty_like(self.out, dtype=torch.float32)
        for g in range(len(self.offs_list) - 1):
            s, e = self.offs_list[g], self.offs_list[g + 1]
            ref[g] = self.dy[s:e].float().t() @ self.x[s:e].float() * self.scale
        return ref

    def snr_db(self):
        self()
        torch.cuda.synchronize()
        ref = self.reference()
        err = (self.out.float() - ref).pow(2).sum()
        return float(10 * torch.log10(ref.pow(2).sum() / err.clamp_min(1e-30)))
