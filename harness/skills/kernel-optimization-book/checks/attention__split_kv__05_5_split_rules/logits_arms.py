"""Arms on aiter's fp8 MQA logits (the Gluon `_gluon_fp8_mqa_logits_kernel` on gfx950, through
aiter.ops.triton.attention.fp8_mqa_logits): the KV split count is what `_gfx950_kv_splits` returns, pinned here
per call."""
import torch
from aiter.ops.triton.attention import fp8_mqa_logits as M

_ORIG = M._gfx950_kv_splits


def make_inputs(rows, n_keys, heads=32, dim=128, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows, heads, dim, device="cuda", generator=g).to(torch.float8_e4m3fn)
    kv = torch.randn(n_keys, dim, device="cuda", generator=g).to(torch.float8_e4m3fn)
    scales = torch.rand(n_keys, device="cuda", generator=g) + 0.5
    w = torch.randn(rows, heads, device="cuda", generator=g)
    starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ends = (n_keys - rows + 1 + torch.arange(rows, device="cuda")).to(torch.int32)  # causal tail
    out = torch.empty(rows, n_keys, dtype=torch.float32, device="cuda")
    return dict(q=q, kv=kv, scales=scales, w=w, starts=starts, ends=ends, out=out)


def arm(inp, splits):
    def call():
        if splits is not None:
            M._gfx950_kv_splits = lambda *a, **k: splits
        try:
            M.fp8_mqa_logits(inp["q"], inp["kv"], inp["scales"], inp["w"], inp["starts"], inp["ends"],
                             clean_logits=False, out=inp["out"])
        finally:
            M._gfx950_kv_splits = _ORIG
        return inp["out"]
    return call


def default_splits(rows, n_keys):
    return M._gfx950_kv_splits(rows, n_keys, 1, 2, 2)
