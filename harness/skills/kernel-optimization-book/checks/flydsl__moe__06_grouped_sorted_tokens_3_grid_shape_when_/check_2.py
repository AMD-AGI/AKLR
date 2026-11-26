"""flydsl/moe.md, grouped_sorted_tokens §3, line 147 (E1), on a second ruler: the stage-2 GEMM alone.
"... (field, E1) in the a8w4 2-slot tiles `g2_bf16_lds=False` won every pair, +0.37%."

check_1 times the whole MoE call; there stage 2 is a fraction of the time. Here one call of the delivered EP SiTUv2
kernel d536d92628851ec1 (copy under ./ep) runs once with `mxfp4_moe_gemm2` intercepted, which keeps its arguments
(stage 1's MXFP8 route rows, the sort, the weights); each arm is then that one stage-2 launch replayed on them with
only `g2_bf16_lds` changed (False = delivered fp32 C; True = bf16 C, aiter's default under g2_kstatic). The ruler is
kbcheck.time_arms (CUDA graph, cache flushed before each call). The atomic epilogue adds into `out` on every replay;
the values grow but the work does not change. The accuracy gate (one launch of each arm into a zeroed `out`, bf16-C
against fp32-C) is held to 40 dB.
"""
import math
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import check_1 as c1

META = {"order": "flydsl__moe__06_grouped_sorted_tokens_3_grid_shape_when_", "page": "flydsl/moe.md",
        "statements": [147]}


def stage2_call(t, case):
    """The stage-2 launch's kwargs from one delivered call at ``case``, and the real mxfp4_moe_gemm2."""
    import torch

    mod = c1.module()
    real = mod.mxfp4_moe_gemm2
    got = {}

    def grab(**kw):
        got.update(kw)
        return real(**kw)

    mod.mxfp4_moe_gemm2 = grab
    try:
        call = t.kernel_call(case)
        c1.make_run(False)(**call)
        torch.cuda.synchronize()
    finally:
        mod.mxfp4_moe_gemm2 = real
    return real, got


def run():
    import torch

    tokens = [8, 12, 16, 24, 32, 893, 2732]
    t = c1.task(tokens)
    points = []
    for case in t.cases:
        n = int(case.split("=")[1])
        _, _, s2 = c1.module()._plan(n, 3072)
        a_slots = c1.slots(s2["BM"], s2["BN"], s2["BK"], True)
        real, kw = stage2_call(t, case)
        assert kw["epilog"] == "atomic" and kw["g2_bf16_lds"] is False
        outs = []
        for flag in (False, True):
            for _ in range(2):
                kw["out"].zero_()
                real(**dict(kw, g2_bf16_lds=flag))
                torch.cuda.synchronize()
            outs.append(kw["out"].double().clone())
        noise = float(((outs[1] - outs[0]) ** 2).sum())
        own = math.inf if noise == 0 else 10 * math.log10(float((outs[0] ** 2).sum()) / noise)
        print(case, f"stage 2 BM{s2['BM']} BN{s2['BN']} BK{s2['BK']}, bf16-C A slots {a_slots}; "
              f"bf16-C vs fp32-C {own:.1f} dB", flush=True)
        if not (bool(torch.isfinite(outs[1]).all()) and own >= 40.0):
            raise AssertionError(f"bf16-C stage 2 at {case}: {own:.1f} dB")
        del outs
        arms = {"fp32": lambda: real(**dict(kw, g2_bf16_lds=False)),
                "bf16": lambda: real(**dict(kw, g2_bf16_lds=True))}
        control = n == 8
        if control:
            arms["fp32#2"] = arms["fp32"]
        times = kb.time_arms(t, arms)
        place = {"op": "fused_moe.stage2", "model_dim": 3584, "n_experts": 112, "global_experts": 896, "topk": 16,
                 "inter_dim": 3072, "n_tokens": n, "stage2_BM": s2["BM"], "stage2_BN": s2["BN"],
                 "stage2_BK": s2["BK"], "bf16_C_A_slots": a_slots}
        points.append(kb.point(place, times["fp32"], times["bf16"],
                               labels=("stage-2 GEMM, C tile fp32 (3 A slots)",
                                       f"stage-2 GEMM, C tile bf16 ({a_slots} A slots)"),
                               claim="a", original=n <= 32, line=147))
        if control:
            points.append(kb.point(place, times["fp32"], times["fp32#2"],
                                   labels=("stage-2 GEMM, C tile fp32", "stage-2 GEMM, C tile fp32, again"),
                                   control=True, line=147))
    return {"points": points,
            "finding": "stage-2 GEMM alone (mxfp4_moe_gemm2 of the delivered EP a8w4 SiTUv2 MoE), fp32 vs bf16 "
                       "C-tile LDS, on the delivered stage-2 tile per token count"}
