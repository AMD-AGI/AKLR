"""Arms for L128: aiter's CK varlen flash-attention (fwd and bwd), block-diagonal segments, most of them empty.
'launch all' passes every segment (empty ones as zero-length entries of cu_seqlens: their workgroups only exit);
'skip empty' passes only the non-empty segments (the host-side compaction of the statement). Same tensors."""
import torch
from aiter.ops.mha import _flash_attn_varlen_forward, _flash_attn_varlen_backward


def make(n_seg, n_ne, L, H=16, D=128, causal=True, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    T = n_ne * L
    q, k, v, do = (torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(4))
    # non-empty segments spread evenly among the n_seg positions
    lens = [0] * n_seg
    for i in range(n_ne):
        lens[(i * n_seg) // n_ne + (n_seg // n_ne) - 1 if n_ne < n_seg else i] = L
    cu_all = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), device="cuda", dtype=torch.int32)
    cu_ne = torch.arange(0, T + 1, L, device="cuda", dtype=torch.int32)
    scale = D ** -0.5
    arms = {}
    for name, cu in (("all", cu_all), ("ne", cu_ne)):
        st = {"cu": cu}

        def fwd(cu=cu, st=st):
            o, lse, _, _ = _flash_attn_varlen_forward(q, k, v, cu, cu, None, None, L, L, 0, 0.0, scale, causal,
                                                      return_lse=True)
            st["o"], st["lse"] = o, lse
            return o
        fwd()
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

        def bwd(cu=cu, st=st, dq=dq, dk=dk, dv=dv):
            _flash_attn_varlen_backward(do, q, k, v, st["o"], st["lse"], dq, dk, dv, cu, cu, L, L, 0.0, scale,
                                        causal, -1, -1, None, False)
            return dq, dk, dv
        bwd()
        arms[name] = {"fwd": fwd, "bwd": bwd, "out": lambda st=st, dq=dq, dk=dk, dv=dv: (st["o"], dq, dk, dv)}
    return arms


def snr(a, b):
    a, b = a.float(), b.float()
    err = (a - b).pow(2).mean().item()
    return float("inf") if err == 0 else 10 * torch.log10(b.pow(2).mean() / err).item()
