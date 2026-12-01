"""Shared pieces: inputs, the variant arms, an SNR gate against bf16 SDPA."""
import os, sys, importlib, math
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import torch

FP8 = torch.float8_e4m3fn

def inputs(B, S, H, HKV, D, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    def t(h):
        return (torch.randn(B, S, h, D, device="cuda", generator=g) * 0.5).to(FP8)
    one = torch.ones(1, device="cuda", dtype=torch.float32)
    return dict(q=t(H), k=t(HKV), v=t(HKV), qd=one, kd=one, vd=one)

def arm(variant, x, causal, **kw):
    mod = importlib.import_module(f"fa8_{variant}.func")
    out = torch.empty(x["q"].shape, dtype=torch.bfloat16, device="cuda")
    def call():
        return mod.flydsl_flash_attn_fp8_func(x["q"], x["k"], x["v"], causal=causal, num_kv_heads=x["k"].shape[2],
                                              q_descale=x["qd"], k_descale=x["kd"], v_descale=x["vd"], out=out, **kw)
    return call, out

def reference(x, causal):
    q, k, v = (x[n].to(torch.bfloat16).transpose(1, 2) for n in ("q", "k", "v"))
    rep = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(rep, 1); v = v.repeat_interleave(rep, 1)
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return o.transpose(1, 2)

def snr_db(out, ref):
    e = (out.float() - ref.float()).pow(2).mean()
    return 10 * math.log10(ref.float().pow(2).mean().item() / max(e.item(), 1e-30))

# The MLA decode's schema carries scalars per workload (head_dim_v, sm_scale, kv_scale) that kb.schema_text drops:
# this is kb.schema_text with the scalars kept.
DEC_T = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_fp8_e4m3_lse_has_block_table_has_"
         "cache_seqlens_kv_cache_float8_e4m3fn_query_length1_n_heads96_page_size1/a41fafa05ca8a272.json")
DEC_SC = {"head_dim_v": 512, "sm_scale": 0.07216878235340118, "kv_scale": 1.0}

def dec_task(places):
    import json
    sys.path.insert(0, "/exp")
    import kbcheck as kb
    raw = json.load(open(DEC_T))
    raw["workloads"] = [{"axes": {"batch": b, "n_pages": 760149, "table_width": w}, "scalars": dict(DEC_SC)} for b, w in places]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run", "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())
