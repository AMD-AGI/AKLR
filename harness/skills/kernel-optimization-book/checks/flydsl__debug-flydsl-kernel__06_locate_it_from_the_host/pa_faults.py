"""Fault injection into aiter's FlyDSL split-KV paged-attention decode (aiter.ops.flydsl.pa_decode): put one NaN
into K, into V, or mask a whole partition, and count NaN in each buffer of the chain
max_logits / exp_sums -> temporary_output -> output, read on the host after a synchronize (the page's probe)."""
import torch


def make(batch, ctx, heads=16, kv_heads=2, dim=128, page=16, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    pps = (max(ctx) + page - 1) // page
    pages = batch * pps
    q = torch.empty((batch, heads, dim), dtype=torch.bfloat16, device=dev).uniform_(-0.5, 0.5)
    k = torch.empty((pages, kv_heads, page, dim), dtype=torch.bfloat16, device=dev).uniform_(-0.5, 0.5)
    v = torch.empty_like(k).uniform_(-0.5, 0.5)
    table = torch.randperm(pages, dtype=torch.int32, device=dev).reshape(batch, pps)
    return dict(q=q, k=k, v=v, table=table, ctx=list(ctx), page=page, kv_heads=kv_heads, dim=dim)


def caches(k, v):
    pages, h, page, dim = k.shape
    x = 8
    kc = k.reshape(pages, h, page, dim // x, x).permute(0, 1, 3, 2, 4).contiguous()
    vc = v.reshape(pages, h, page // x, x, dim).permute(0, 1, 2, 4, 3).contiguous()
    return kc, vc


def run(inp, max_partitions=64, lengths_override=None):
    from aiter.ops.flydsl.pa_decode import pa_decode
    from aiter.ops.flydsl.kernels.pa_decode_plan import plan_pa_decode
    q, k, v = inp["q"], inp["k"], inp["v"]
    kc, vc = caches(k, v)
    ctx = lengths_override or inp["ctx"]
    lengths = torch.tensor(ctx, dtype=torch.int32, device="cuda")
    plan = plan_pa_decode(lengths, inp["kv_heads"], max_partitions=max_partitions, query_length=1)
    rows = q.shape[1] // inp["kv_heads"]
    shape = (inp["kv_heads"], plan.capacity, rows)
    ws = {"exp_sums": torch.full(shape, -999.0, device="cuda"),
          "max_logits": torch.full(shape, -999.0, device="cuda"),
          "temporary_output": torch.full((*shape, inp["dim"]), -999.0, dtype=q.dtype, device="cuda")}
    out = torch.full_like(q, -999.0)
    pa_decode(out, q, kc, vc, lengths, inp["table"], inp["dim"] ** -0.5, 1, work_plan=plan,
              max_context_length=max(ctx), **ws)
    torch.cuda.synchronize()
    probe = {name: int(t.isnan().sum()) for name, t in ws.items()}
    probe["output"] = int(out.isnan().sum())
    probe["temp_written"] = int((ws["temporary_output"] != -999.0).sum())
    probe["max_logits_written"] = int((ws["max_logits"] != -999.0).sum())
    return probe, out


def reference(inp):
    q, k, v, table = inp["q"].float(), inp["k"].float(), inp["v"].float(), inp["table"]
    outs = []
    g = q.shape[1] // inp["kv_heads"]
    for b, n in enumerate(inp["ctx"]):
        idx = table[b, : (n + inp["page"] - 1) // inp["page"]].long()
        kk = k[idx].permute(1, 0, 2, 3).reshape(inp["kv_heads"], -1, inp["dim"])[:, :n]
        vv = v[idx].permute(1, 0, 2, 3).reshape(inp["kv_heads"], -1, inp["dim"])[:, :n]
        kk = kk.repeat_interleave(g, 0); vv = vv.repeat_interleave(g, 0)
        s = torch.einsum("hd,hnd->hn", q[b], kk) * inp["dim"] ** -0.5
        outs.append(torch.einsum("hn,hnd->hd", s.softmax(-1), vv))
    return torch.stack(outs)
