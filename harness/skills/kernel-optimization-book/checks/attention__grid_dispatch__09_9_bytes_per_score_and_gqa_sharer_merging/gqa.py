"""Arms for section 9: a minimal Triton causal GQA flash-attention forward (bshd layout, q-tile outer, kv-block loop
up to the diagonal, longest tiles first) in which one program (workgroup) runs the same q-tile index of G q-heads
that share one kv-head: the G heads' rows are stacked along M (rows j*BM..j*BM+BM-1 are head h0+j), so one K/V
tile load and one LDS tile serve all G heads ("sharer merging"). Knobs:
  G      q-heads per workgroup (sharers)
  BM     q rows per head per workgroup; rows per workgroup = G*BM, K/V bytes per score = 4*D/(G*BM)
  W      waves (num_warps) per workgroup
  DUP    1: every K/V tile is read a second time from a second copy of K/V and combined with max (same values),
         i.e. twice the K/V bytes per score; the copy is folded by an elementwise xor (as int16) into one register tile (one
         VALU op per loaded element, no cross-lane work in the loop), reduced once after the loop and added to the
         output times a run-time zero (the output unchanged)
  CAUSAL 1: causal (kv loop up to the tile's last row); 0: every kv block, no mask
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _fwd(Q, K, V, K2, V2, O, S, scale, zero, NQT, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, BM: tl.constexpr,
         BKV: tl.constexpr, D: tl.constexpr, DUP: tl.constexpr, CAUSAL: tl.constexpr):
    tile = NQT - 1 - tl.program_id(0)
    pid = tl.program_id(1)
    NG: tl.constexpr = HQ // HKV // G
    b = pid // (HKV * NG)
    kvh = (pid // NG) % HKV
    h0 = kvh * (HQ // HKV) + (pid % NG) * G
    start = tile * BM
    r = tl.arange(0, G * BM)
    head = h0 + r // BM
    pos = start + r % BM
    cols = tl.arange(0, D)
    qoff = (b.to(tl.int64) * S + pos[:, None]) * (HQ * D) + head[:, None] * D + cols[None, :]
    q = tl.load(Q + qoff, mask=pos[:, None] < S, other=0.0)
    kbase = b.to(tl.int64) * S * HKV * D + kvh * D
    m = tl.full([G * BM], float("-inf"), tl.float32)
    l = tl.zeros([G * BM], tl.float32)
    acc = tl.zeros([G * BM, D], tl.float32)
    end = tl.minimum(start + BM, S) if CAUSAL else S
    sink = tl.zeros([BKV, D], tl.int16)
    for kv0 in range(0, end, BKV):
        kr = kv0 + tl.arange(0, BKV)
        koff = kbase + kr[:, None] * (HKV * D) + cols[None, :]
        k = tl.load(K + koff, mask=kr[:, None] < S, other=0.0)
        v = tl.load(V + koff, mask=kr[:, None] < S, other=0.0)
        if DUP:
            k2 = tl.load(K2 + koff, mask=kr[:, None] < S, other=0.0)
            v2 = tl.load(V2 + koff, mask=kr[:, None] < S, other=0.0)
            sink = sink ^ k2.to(tl.int16, bitcast=True) ^ v2.to(tl.int16, bitcast=True)
        s = tl.dot(q, tl.trans(k)) * scale
        if CAUSAL:
            s = tl.where((kr[None, :] <= pos[:, None]) & (kr[None, :] < S), s, float("-inf"))
        else:
            s = tl.where(kr[None, :] < S, s, float("-inf"))
        mn = tl.maximum(m, tl.max(s, 1))
        p = tl.exp(s - mn[:, None])
        a = tl.exp(m - mn)
        l = l * a + tl.sum(p, 1)
        acc = acc * a[:, None] + tl.dot(p.to(v.dtype), v)
        m = mn
    out = acc / l[:, None]
    if DUP:
        out += tl.max(tl.max(sink, 1), 0).to(tl.float32) * zero
    tl.store(O + qoff, out.to(O.dtype.element_ty), mask=pos[:, None] < S)


BKV = 64


def make(B, S, HQ, HKV, D, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(B, S, HQ, D, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(B, S, HKV, D, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(B, S, HKV, D, device="cuda", dtype=torch.bfloat16, generator=g)
    return q, k, v, k.clone(), v.clone()


def arm(tensors, G, BM, W, DUP=0, causal=1, stages=1):
    q, k, v, k2, v2 = tensors
    B, S, HQ, D = q.shape
    HKV = k.shape[2]
    assert (HQ // HKV) % G == 0
    o = torch.empty_like(q)
    nqt = triton.cdiv(S, BM)
    grid = (nqt, B * HQ // G)

    def call():
        _fwd[grid](q, k, v, k2, v2, o, S, D ** -0.5, 0.0, nqt, HQ=HQ, HKV=HKV, G=G, BM=BM, BKV=BKV, D=D, DUP=DUP, CAUSAL=causal,
                   num_warps=W, num_stages=stages)
        return o
    return call


def resources(tensors, G, BM, W, DUP=0, causal=1, stages=1):
    """registers, spills and LDS of the compiled arm (built by a call first)"""
    q, k, v, k2, v2 = tensors
    B, S, HQ, D = q.shape
    HKV = k.shape[2]
    o = torch.empty_like(q)
    nqt = triton.cdiv(S, BM)
    kern = _fwd[(nqt, B * HQ // G)](q, k, v, k2, v2, o, S, D ** -0.5, 0.0, nqt, HQ=HQ, HKV=HKV, G=G, BM=BM, BKV=BKV, D=D,
                                     DUP=DUP, CAUSAL=causal, num_warps=W, num_stages=stages)
    md = kern.metadata
    return {"vgpr": getattr(kern, "n_regs", None), "spill": getattr(kern, "n_spills", None),
            "lds": getattr(md, "shared", None), "waves": W, "wgs": nqt * B * HQ // G}


def reference(tensors, causal=1):
    q, k, v = tensors[:3]
    r = q.shape[2] // k.shape[2]
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2).repeat_interleave(r, 1), v.transpose(1, 2).repeat_interleave(r, 1),
        is_causal=bool(causal)).transpose(1, 2)
