"""moe/grouped_lowprec.md §10 "GLU and dGLU fused into the epilogue".

line 206: "Accept on fused total against unfused total, not on the fused kernel's TF/s against a bare GEMM. (E28)
  Fused glu (GEMM + SwiGLU) ran ~14-15% and fused dglu ~28-29% slower than a bare GEMM, and both were net wins on
  the total. [...] (E33) `waves_per_eu` 2/3/4 changed nothing on glu."
line 216: "Port the plain kernel's store wins into the fused epilogue. (E29) Paired-column stores in fused glu:
  +3.7%; it has three output streams to gain on."

The evidence (E28, E29, E33) is Primus-Turbo's grouped fp8 training GEMMs, which are on no repository of this
machine. The relation is measured instead on one bf16 Triton GEMM mainloop (glu/kernel.py) whose epilogue is
switched, so every arm of a forward place runs the identical mainloop and tile:
  fwd bare      x @ w1^T -> h[M, 2I]                      (the GEMM with no epilogue work)
  fwd glu       h[M, 2I] and act = silu(gate)*up [M, I]   (Turbo's fused forward: pre-activation + activation)
  fwd act only  act [M, I]                                (inference form)
  fwd unfused   bare, then aiter.silu_and_mul (HIP)       (the unfused total)
  bwd bare      da = dy @ w2^T -> da[M, I]
  bwd dglu      da stays in registers, reads h, writes dh[M, 2I]
  bwd unfused   bare, then a Triton dswiglu kernel
One expert's dense GEMM stands for the grouped GEMM (E28: 4096 tokens per expert, H = I = 2880).
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "moe__grouped_lowprec__10_10_glu_and_dglu_fused_into_the_epilogue",
        "page": "moe/grouped_lowprec.md", "statements": [206, 216]}

HERE = os.path.dirname(os.path.abspath(__file__))
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"  # only its clock

BIG = (128, 256, 64, 8, 8, 3, 2)     # BM, BN (gate+up), BK, group, warps, stages, waves_per_eu
SMALL = (64, 128, 64, 4, 4, 3, 2)
DGLU_TILE = (128, 128, 64, 8, 8, 3, 2)   # the fused dglu's best tile in a screen at m=4096 (BIG's 128x256 read 27% slower)
# (M tokens, K = model dim, I = intermediate), the tile config, extra arms
PLACES = [
    (4096, 2880, 2880, BIG, True),    # E28's per-expert shape (gpt-oss-20b), 736 fwd tiles on 256 CUs
    (16384, 2880, 2880, BIG, False),  # 4x the tokens per expert
    (4096, 512, 2880, BIG, True),     # short K: 8 K steps, the epilogue is a large share of a tile's time
    (4096, 7168, 2048, BIG, False),   # long K: 112 K steps, the epilogue is a small share
    (256, 2880, 2880, SMALL, False),  # few tokens: 46 tiles, under one wave of 256 CUs, weight-read bound
]


def snr_db(got, ref):
    import torch
    ref = ref.float(); err = (got.float() - ref)
    return float(10 * torch.log10(ref.pow(2).mean() / err.pow(2).mean().clamp_min(1e-30)))


def run():
    import torch, aiter
    g = kb.load_dir(os.path.join(HERE, "glu"))
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, acc = [], []
    for M, K, I, cfg, extra in PLACES:
        torch.manual_seed(0)
        dev, bf = "cuda", torch.bfloat16
        x = torch.randn(M, K, device=dev, dtype=bf)
        w1 = torch.randn(2 * I, K, device=dev, dtype=bf) / K ** 0.5
        dy = torch.randn(M, K, device=dev, dtype=bf)
        w2t = torch.randn(I, K, device=dev, dtype=bf) / K ** 0.5
        h = torch.empty(M, 2 * I, device=dev, dtype=bf)
        act = torch.empty(M, I, device=dev, dtype=bf)
        da = torch.empty(M, I, device=dev, dtype=bf)
        dh = torch.empty(M, 2 * I, device=dev, dtype=bf)
        # references (fp32 math from the bf16 operands) and the arms' outputs, checked before timing
        rh = (x.float() @ w1.float().t())
        g_, u_ = rh[:, :I].to(bf).float(), rh[:, I:].to(bf).float()
        ract = torch.nn.functional.silu(g_) * u_
        rda = (dy.float() @ w2t.float().t()).to(bf).float()
        sg = torch.sigmoid(g_)
        rdh = torch.cat([rda * u_ * sg * (1 + g_ * (1 - sg)), rda * g_ * sg], 1)
        checks = {}
        g.fwd(x, w1, h, act, 1, cfg); torch.cuda.synchronize()
        checks["glu h"], checks["glu act"] = snr_db(h, rh), snr_db(act, ract)
        g.fwd(x, w1, h, act, 1, cfg, scalar_store=True); torch.cuda.synchronize()
        checks["glu scalar-store act"] = snr_db(act, ract)
        act.zero_(); g.fwd(x, w1, None, act, 2, cfg); torch.cuda.synchronize()
        checks["act only"] = snr_db(act, ract)
        h.zero_(); g.fwd(x, w1, h, None, 0, cfg); aiter.silu_and_mul(act, h); torch.cuda.synchronize()
        checks["unfused act"] = snr_db(act, ract)
        g.fwd(x, w1, h, None, 0, cfg)
        g.bwd(dy, w2t, h, da, 0, cfg); torch.cuda.synchronize()
        checks["bwd bare da"] = snr_db(da, rda)
        dh.zero_(); g.bwd(dy, w2t, h, dh, 1, cfg); torch.cuda.synchronize()
        checks["dglu dh"] = snr_db(dh, rdh)
        if cfg is BIG:
            dh.zero_(); g.bwd(dy, w2t, h, dh, 1, DGLU_TILE); torch.cuda.synchronize()
            checks["dglu 128x128 dh"] = snr_db(dh, rdh)
        dh.zero_(); g.dswiglu(da, h, dh); torch.cuda.synchronize()
        checks["unfused dh"] = snr_db(dh, rdh)
        worst = min(checks.values())
        acc.append(f"M={M},K={K},I={I}: worst SNR {worst:.1f} dB")
        assert worst > 35.0, (M, K, I, checks)
        del rh, g_, u_, ract, rda, sg, rdh

        arms = {
            "fwd bare": lambda: g.fwd(x, w1, h, None, 0, cfg),
            "fwd glu": lambda: g.fwd(x, w1, h, act, 1, cfg),
            "fwd act only": lambda: g.fwd(x, w1, None, act, 2, cfg),
            "fwd unfused": lambda: (g.fwd(x, w1, h, None, 0, cfg), aiter.silu_and_mul(act, h)),
            "bwd bare": lambda: g.bwd(dy, w2t, h, da, 0, cfg),
            "bwd dglu": lambda: g.bwd(dy, w2t, h, dh, 1, cfg),
            "bwd unfused": lambda: (g.bwd(dy, w2t, h, da, 0, cfg), g.dswiglu(da, h, dh)),
            "hipblaslt fwd": lambda: torch.mm(x, w1.t(), out=h),
        }
        if cfg is BIG:
            arms["bwd dglu 128x128"] = lambda: g.bwd(dy, w2t, h, dh, 1, DGLU_TILE)
        if extra:
            arms["fwd glu scalar store"] = lambda: g.fwd(x, w1, h, act, 1, cfg, scalar_store=True)
        if M == 4096 and K == 2880:
            arms["fwd bare (2nd label)"] = arms["fwd bare"]
            arms["fwd glu wpe1"] = lambda: g.fwd(x, w1, h, act, 1, cfg, waves_per_eu=1)
            arms["fwd glu wpe3"] = lambda: g.fwd(x, w1, h, act, 1, cfg, waves_per_eu=3)
            arms["fwd glu wpe4"] = lambda: g.fwd(x, w1, h, act, 1, cfg, waves_per_eu=4)
        t = kb.time_arms(task, arms, rounds=16)
        orig = (M == 4096 and K == 2880)
        base = {"op": "grouped_gemm_swiglu (bf16, one expert dense)", "m": M, "k": K, "i": I,
                "tile": f"{cfg[0]}x{cfg[1] // 2}+{cfg[1] // 2}"}
        P = lambda d, a, b, la, lb, **kw: points.append(kb.point({**base, "dir": d}, t[a], t[b], labels=(la, lb), **kw))
        P("fwd", "fwd glu", "fwd bare", "fused glu (h + act stored)", "bare GEMM, same mainloop (h stored)",
          claim="b", line=206, original=False)
        P("fwd", "fwd glu", "fwd unfused", "fused glu (h + act stored)", "bare GEMM + aiter silu_and_mul",
          claim="a", line=206)
        P("fwd", "fwd act only", "fwd bare", "fused glu, act only stored", "bare GEMM, same mainloop (h stored)",
          claim=None, line=206)
        P("bwd", "bwd dglu", "bwd bare", "fused dglu (reads h, stores dh)", "bare dgrad GEMM, same mainloop",
          claim="b", line=206)
        P("bwd", "bwd dglu", "bwd unfused", "fused dglu (reads h, stores dh)", "bare dgrad GEMM + dswiglu kernel",
          claim="a", line=206)
        if cfg is BIG:
            P("bwd", "bwd dglu 128x128", "bwd unfused", "fused dglu, 128x128 tile",
              "bare dgrad GEMM (128x256 tile) + dswiglu kernel", claim="a", line=206)
            P("bwd", "bwd dglu 128x128", "bwd bare", "fused dglu, 128x128 tile",
              "bare dgrad GEMM (128x256 tile)", claim="b", line=206)
        P("fwd", "hipblaslt fwd", "fwd bare", "hipBLASLt torch.mm (reference mainloop)", "Triton bare GEMM",
          claim=None, line=206)
        if extra:
            P("fwd", "fwd glu", "fwd glu scalar store", "fused glu, vector (paired-column) stores",
              "fused glu, one bf16 element per store", claim="a", line=216)
        if orig:
            P("fwd", "fwd bare", "fwd bare (2nd label)", "bare GEMM", "bare GEMM", control=True, line=206)
            for w in (1, 3, 4):
                P("fwd", "fwd glu", f"fwd glu wpe{w}", "fused glu, waves_per_eu 2",
                  f"fused glu, waves_per_eu {w}", claim="tie", line=206)
        del x, w1, dy, w2t, h, act, da, dh
        torch.cuda.empty_cache()
    return {"points": points, "finding": "accuracy vs fp32 reference: " + "; ".join(acc)}
