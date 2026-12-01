"""flydsl/moe.md, grouped_sorted_tokens §3, line 147 (E1):
"aiter's v2 stage 2: stage C in fp32. With `g2_kstatic` the bf16 C default leaves 2 A slots and an extra barrier on
each of the first KT - 2 K tiles only where `3 x KH_TILE_A > 2 x BN` (KH_TILE_A = BK for fp8 A, BK / 2 for fp4 A),
e.g. fp8 A at BK 256, BN 128 or 256; `mxfp4_moe_gemm2`'s default (fp4 A, BN 256, BK 256) keeps 3 slots; (field, E1)
in the a8w4 2-slot tiles `g2_bf16_lds=False` won every pair, +0.37%."
E1: a8w4 SiTUv2 fused MoE, EP 112 of 896 experts, top-16, dim 3584, inter 3072, 8/12/16/24/32 tokens.

Arms: the delivered EP SiTUv2 kernel d536d92628851ec1 (copy under ./ep; one line changed so that stage 2's
`g2_bf16_lds` is read from the plan, default False = delivered), on its own plan for each token count; only
`g2_bf16_lds` differs. g2_kstatic is on in this mxfp4_moe_gemm2 (hard-coded). Per the dispatcher's rule
(fp8 A, BM 32): BK 256 with BN 128/256 -> bf16 C gives 2 A slots; BK 128 with BN 256 -> 3 slots either way.
Ruler: whole MoE call (sort, quant, stage 1, stage 2), CUDA graph, cache flushed, as kbcheck times it.
"""
import math
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
EP = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_situv2_has_expert_mask_act_quant8_gate_up_"
      "interleaved_model_dim3584_n_experts112_topk16_inter_dim3072_global_experts896/d536d92628851ec1.json")

META = {"order": "flydsl__moe__06_grouped_sorted_tokens_3_grid_shape_when_", "page": "flydsl/moe.md",
        "statements": [147]}

_MOD = []


def module():
    if not _MOD:
        _MOD.append(kb.load_dir(os.path.join(HERE, "ep")))
    return _MOD[0]


def make_run(bf16_lds):
    mod = module()

    def run(**kw):
        x, w1 = kw["hidden_states"], kw["w1"]
        block_m, s1, s2 = mod._plan(x.shape[0], w1.shape[1] // 2)
        s2 = dict(s2, bf16_lds=bf16_lds)
        return mod.forward(x, w1, kw["w2"], kw["topk_weights"], kw["topk_ids"], kw["w1_scale"], kw["w2_scale"],
                           kw["expert_mask"], kw["beta"], kw["linear_beta"], kw["out"], (block_m, s1, s2))

    return run


def task(tokens):
    """The op's task at these token counts with the template's SiTUv2 scalars (kb.schema_text drops them)."""
    import json

    raw = json.loads(open(EP).read())
    scalars = raw["workloads"][0].get("scalars", {})
    raw["workloads"] = [{"axes": {"n_tokens": t}, "scalars": dict(scalars)} for t in tokens]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())


def slots(BM, BN, BK, bf16):
    c = BM * BN * (2 if bf16 else 4)
    return 3 if (not bf16 or 3 * BM * BK <= c) else 2


def run():
    import torch

    tokens = [8, 12, 16, 24, 32, 893, 2732]
    t = task(tokens)
    fp32, bf16 = make_run(False), make_run(True)
    points = []
    for case in t.cases:
        n = int(case.split("=")[1])
        bm, _, s2 = module()._plan(n, 3072)
        a_slots = slots(s2["BM"], s2["BN"], s2["BK"], True)
        # accuracy gate: all finite, the bf16-C arm >= 45 dB against the baseline and >= 40 dB against the fp32-C arm
        # (the atomic order varies, so the SNR of either arm against the baseline moves by ~2 dB between runs)
        acc32 = kb.accuracy(t, fp32, case)["out"]["snr_db"]
        acc16 = kb.accuracy(t, bf16, case)["out"]["snr_db"]
        call = t.kernel_call(case)
        outs = []
        for r in (fp32, bf16):
            for _ in range(2):
                call["out"].fill_(float("nan"))
                r(**call)
                torch.cuda.synchronize()
            outs.append(call["out"].double().clone())
        finite = all(bool(torch.isfinite(o).all()) for o in outs)
        noise = float(((outs[1] - outs[0]) ** 2).sum())
        own = math.inf if noise == 0 else 10 * math.log10(float((outs[0] ** 2).sum()) / noise)
        print(case, f"plan BM{s2['BM']} BN{s2['BN']} BK{s2['BK']}, bf16-C A slots {a_slots}; SNR vs baseline "
              f"fp32-C {acc32:.1f} bf16-C {acc16:.1f}; bf16-C vs fp32-C {own:.1f} dB", flush=True)
        if not finite or not acc16 >= 45.0 or not own >= 40.0:
            raise AssertionError(f"bf16-C arm at {case}: finite={finite}, SNR {acc16} vs {acc32}")
        del outs, call
        arms = {"fp32": fp32, "bf16": bf16}
        control = n == 8
        if control:
            arms["fp32#2"] = fp32
        times = kb.time_kernels(t, case, arms)
        place = {"op": "fused_moe", "model_dim": 3584, "n_experts": 112, "global_experts": 896, "topk": 16,
                 "inter_dim": 3072, "n_tokens": n, "stage2_BM": s2["BM"], "stage2_BN": s2["BN"],
                 "stage2_BK": s2["BK"], "bf16_C_A_slots": a_slots}
        points.append(kb.point(place, times["fp32"], times["bf16"],
                               labels=("stage-2 C tile fp32 (3 A slots)",
                                       f"stage-2 C tile bf16 ({a_slots} A slots)"),
                               claim="a", original=n <= 32, line=147))
        if control:
            points.append(kb.point(place, times["fp32"], times["fp32#2"],
                                   labels=("stage-2 C tile fp32", "stage-2 C tile fp32, again"),
                                   control=True, line=147))
    return {"points": points,
            "finding": "whole-call time of the delivered EP a8w4 SiTUv2 MoE (d536d928 plan) with only stage 2's "
                       "C-tile LDS dtype changed, fp32 (delivered) vs bf16 (aiter default under g2_kstatic)"}
