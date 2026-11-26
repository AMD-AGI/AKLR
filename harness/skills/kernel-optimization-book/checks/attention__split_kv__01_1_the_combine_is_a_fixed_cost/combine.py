"""A standalone split-KV combine in Triton: partials o[P, R, D] (bf16, unnormalised by their own sums, i.e. each
partial is softmax-normalised within its split) and lse[P, R] (fp32), out[R, D] = sum_p exp(lse_p - LSE) o_p.
One program per (row-head, column slice). Knobs: SLICES (disjoint column slices of D, each its own workgroup,
each recomputing the weights from the LSE column), WARPS (64 * WARPS lanes), MERGE ('twopass': the LSE column
reduced first, then a plain weighted sum; 'online': a running max rescaled per partial)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _combine(o_ptr, l_ptr, out_ptr, R, P: tl.constexpr, PP: tl.constexpr, D: tl.constexpr, DS: tl.constexpr,
             ONLINE: tl.constexpr):
    r = tl.program_id(0)
    s = tl.program_id(1)
    cols = s * DS + tl.arange(0, DS)
    if ONLINE:
        m = tl.full([1], -float("inf"), tl.float32)
        tot = tl.zeros([1], tl.float32)
        acc = tl.zeros([DS], tl.float32)
        for p in range(P):
            l = tl.load(l_ptr + p * R + r + tl.zeros([1], tl.int32))
            mn = tl.maximum(m, l)
            a = tl.exp(m - mn)
            w = tl.exp(l - mn)
            o = tl.load(o_ptr + (p * R + r) * D + cols).to(tl.float32)
            acc = acc * a + o * w
            tot = tot * a + w
            m = mn
        res = acc / tot
    else:
        ps = tl.arange(0, PP)
        l = tl.load(l_ptr + ps * R + r, mask=ps < P, other=-float("inf"))
        mx = tl.max(l, 0)
        w = tl.exp(l - mx)
        w = w / tl.sum(w, 0)
        acc = tl.zeros([DS], tl.float32)
        for p in range(P):
            wp = tl.sum(tl.where(ps == p, w, 0.0), 0)
            o = tl.load(o_ptr + (p * R + r) * D + cols).to(tl.float32)
            acc += o * wp
        res = acc
    tl.store(out_ptr + r * D + cols, res.to(tl.bfloat16))


def make(R, P, D=512, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    o = torch.randn(P, R, D, device="cuda", generator=g).to(torch.bfloat16)
    l = torch.randn(P, R, device="cuda", generator=g) * 3.0
    out = torch.empty(R, D, device="cuda", dtype=torch.bfloat16)
    return o, l, out


def reference(o, l):
    w = torch.softmax(l, 0)
    return (o.float() * w[:, :, None]).sum(0)


def arm(o, l, out, slices=1, warps=1, merge="twopass"):
    P, R, D = o.shape
    PP = triton.next_power_of_2(P)
    grid = (R, slices)
    def fn():
        _combine[grid](o, l, out, R, P=P, PP=PP, D=D, DS=D // slices, ONLINE=(merge == "online"),
                       num_warps=warps)
    return fn


def snr(x, ref):
    d = (x.double() - ref.double())
    return float(10 * torch.log10((ref.double() ** 2).sum() / (d * d).sum().clamp_min(1e-300)))
