"""Arms for L141: aiter's CK varlen flash-attention backward on a batch split into two batch-disjoint chunks (each chunk its
own tensors). 'serial' runs chunk 0 then chunk 1 on one stream; 'two streams' runs chunk 1 on a forked stream
concurrently with chunk 0 (fork/join, captured as two parallel graph branches). Same bytes, same workgroups."""
import torch
from aiter.ops.mha import _flash_attn_varlen_forward, _flash_attn_varlen_backward


def make(B, Hq, Hkv, S, D, causal=True, seed=0):
    """Two chunks of B/2 equal segments of length S, each its own packed (B/2*S, H, D) tensors and forward pass."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    scale = D ** -0.5
    n = B // 2
    cu = torch.arange(0, n * S + 1, S, device="cuda", dtype=torch.int32)
    sets = []
    for _ in range(2):
        r = lambda h: torch.randn(n * S, h, D, device="cuda", dtype=torch.bfloat16, generator=g)
        q, k, v, do = r(Hq), r(Hkv), r(Hkv), r(Hq)
        o, lse, _, _ = _flash_attn_varlen_forward(q, k, v, cu, cu, None, None, S, S, 0, 0.0, scale, causal,
                                                  return_lse=True)
        sets.append((do, q, k, v, o, lse, torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)))

    def chunk(i):
        do, q, k, v, o, lse, dq, dk, dv = sets[i]
        _flash_attn_varlen_backward(do, q, k, v, o, lse, dq, dk, dv, cu, cu, S, S, 0.0, scale, causal, -1, -1,
                                    None, False)

    side = {}

    def serial():
        chunk(0); chunk(1)

    def two_streams():
        cur = torch.cuda.current_stream()
        if cur not in side:
            side[cur] = torch.cuda.Stream()
        s2 = side[cur]
        s2.wait_stream(cur)
        with torch.cuda.stream(s2):
            chunk(1)
        chunk(0)
        cur.wait_stream(s2)

    return {"serial": serial, "two_streams": two_streams,
            "grads": lambda: [t.clone() for st in sets for t in st[6:]],
            "zero": lambda: [t.zero_() for st in sets for t in st[6:]]}


def snr(a, b):
    a, b = a.float(), b.float()
    err = (a - b).pow(2).mean().item()
    return float("inf") if err == 0 else 10 * torch.log10(b.pow(2).mean() / err).item()
