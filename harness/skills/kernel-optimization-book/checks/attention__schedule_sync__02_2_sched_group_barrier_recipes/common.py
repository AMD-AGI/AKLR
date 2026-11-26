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
