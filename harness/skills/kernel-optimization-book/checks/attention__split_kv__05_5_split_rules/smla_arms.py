"""Arms on aiter's split-K sparse-MLA decode (Gluon, aiter/ops/triton/attention/sparse_mla.py, bf16 KV and bf16 dots):
the split count is the public `kv_splits` override; BLOCK_K and num_warps are the launch config `_get_config()`
returns, pinned here per call."""
import math
import torch
from aiter.ops.triton.attention import sparse_mla as S

_ORIG = S._get_config


def make_inputs(n_queries, heads, topk, slots=262144, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = (torch.randn(n_queries, heads, 576, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    kv = (torch.randn(slots, 576, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    indptr = (torch.arange(n_queries + 1, device="cuda", dtype=torch.int32) * topk).contiguous()
    idx = torch.randint(0, slots, (n_queries * topk,), device="cuda", dtype=torch.int32, generator=g)
    return dict(q=q, kv=kv, indptr=indptr, idx=idx)


def arm(inp, splits, block_k=64, num_warps=4):
    cfg = {"BLOCK_K": block_k, "num_warps": num_warps}
    q, kv, indptr, idx = inp["q"], inp["kv"], inp["indptr"], inp["idx"]
    out = torch.empty(q.shape[0], q.shape[1], 512, dtype=torch.bfloat16, device="cuda")
    scale = 1.0 / math.sqrt(576)

    def call():
        S._get_config = lambda arch=None: dict(cfg)
        try:
            S.sparse_mla_fwd(q, kv, kv_indptr=indptr, kv_indices=idx, softmax_scale=scale,
                             kv_lora_rank=512, qk_rope_head_dim=64, kv_splits=splits, out=out)
        finally:
            S._get_config = _ORIG
        return out
    return call


def reference(inp):
    q, kv, indptr, idx = inp["q"].float(), inp["kv"].float(), inp["indptr"], inp["idx"]
    outs = []
    for i in range(q.shape[0]):
        k = kv[idx[indptr[i]:indptr[i + 1]].long()]
        s = (q[i] @ k.T) / math.sqrt(576)
        outs.append(torch.softmax(s, -1) @ k[:, :512])
    return torch.stack(outs)


def snr_db(got, ref):
    d = (got.float() - ref).double()
    return 10 * math.log10(float((ref.double() ** 2).sum()) / max(float((d ** 2).sum()), 1e-300))
