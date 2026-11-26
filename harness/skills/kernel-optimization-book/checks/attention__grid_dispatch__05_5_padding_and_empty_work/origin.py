"""Arms for L122: a minimal Triton causal flash-attention forward (q-tile outer, kv-block loop up to the diagonal, the
loop structure of the statement's dq kernel), with the q-tile origin as a knob.
SHIFT=0: tiles anchored at row 0, the num_q_tiles*BLOCK_M - Sq overshoot rows in the last tile.
SHIFT=floor(pad/BLOCK_KV)*BLOCK_KV: the origin moved down so the overshoot lands on tile 0; tile 0 clamped to row 0,
each tile stores only the rows it owns (tile 0 stores rows < BLOCK_M - SHIFT; shared rows are computed twice,
written once). Tiles are issued longest first."""
import torch
import triton
import triton.language as tl


@triton.jit
def _fwd(Q, K, V, O, S, scale, NQT, SHIFT: tl.constexpr, BM: tl.constexpr, BKV: tl.constexpr, D: tl.constexpr):
    tile = NQT - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    start = tl.maximum(tile * BM - SHIFT, 0)
    own_lo = start
    own_hi = tl.where(tile == 0, BM - SHIFT, start + BM)
    rows = start + tl.arange(0, BM)
    cols = tl.arange(0, D)
    base = bh.to(tl.int64) * S * D
    q = tl.load(Q + base + rows[:, None] * D + cols[None, :], mask=rows[:, None] < S, other=0.0)
    m = tl.full([BM], float("-inf"), tl.float32)
    l = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    end = tl.minimum(start + BM, S)
    for kv0 in range(0, end, BKV):
        kr = kv0 + tl.arange(0, BKV)
        k = tl.load(K + base + kr[:, None] * D + cols[None, :], mask=kr[:, None] < S, other=0.0)
        v = tl.load(V + base + kr[:, None] * D + cols[None, :], mask=kr[:, None] < S, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where((kr[None, :] <= rows[:, None]) & (kr[None, :] < S), s, float("-inf"))
        mn = tl.maximum(m, tl.max(s, 1))
        p = tl.exp(s - mn[:, None])
        a = tl.exp(m - mn)
        l = l * a + tl.sum(p, 1)
        acc = acc * a[:, None] + tl.dot(p.to(v.dtype), v)
        m = mn
    out = acc / l[:, None]
    keep = (rows >= own_lo) & (rows < own_hi) & (rows < S)
    tl.store(O + base + rows[:, None] * D + cols[None, :], out.to(O.dtype.element_ty), mask=keep[:, None])


BM, BKV, D = 128, 64, 128


def shift_for(S):
    nqt = triton.cdiv(S, BM)
    pad = nqt * BM - S
    return (pad // BKV) * BKV


def make(BH, S, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = (torch.randn(BH, S, D, device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(3))
    nqt = triton.cdiv(S, BM)
    arms = {}
    for name, sh in (("row0", 0), ("shifted", shift_for(S))):
        o = torch.empty_like(q)

        def call(o=o, sh=sh):
            _fwd[(nqt, BH)](q, k, v, o, S, D ** -0.5, nqt, SHIFT=sh, BM=BM, BKV=BKV, D=D, num_warps=8, num_stages=1)
            return o
        arms[name] = call
    return arms, (q, k, v)


def visits(S, sh):
    nqt = triton.cdiv(S, BM)
    return sum(triton.cdiv(min(max(i * BM - sh, 0) + BM, S), BKV) for i in range(nqt))


def reference(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
