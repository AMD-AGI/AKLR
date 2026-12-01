"""moe/grouped_lowprec.md §3, line 101 (E11): "**Where packing buys nothing.** In a dense per-K loop whose scales
were already prefetched one step ahead, a probe that reused the k=0 scales measured the scale tax at ≈0. Pack where
the scale loads are exposed."

E11's kernel (Turbo's MXFP8 dense GEMM) is not on this machine. The relation is measured on a kernel that is: the
delivered MXFP4 (a8w4) expert-parallel fused MoE (aiter's FlyDSL 2-stage GEMMs, 64x128x256 tiles, whose A/B E8M0
scales are already packed four per dword (2 m x 2 k) and prefetched one K step ahead in ping-pong registers). The
probe arms are that kernel with one edit each: every K step loads the scales of the first k-tile ("k0 scales"),
in stage 1 (gate/up GEMM) or stage 2 (down GEMM). Their output is wrong by design (accuracy is printed, not gated);
the reference arm is the unmodified sources loaded the same way. The probe's saving is the scale tax.
Axis: n_tokens (routes per local expert = n_tokens*6/256: <1 at 16 tokens, 48 at 2048 = one 64-row m-block,
768 at 32768 = 12 m-blocks, where the GEMMs turn from weight-bandwidth-bound to compute-bound).
"""
import os
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_lowprec__03_3_pack_four_e8m0_per_dword_per_group_whe",
        "page": "moe/grouped_lowprec.md", "statements": [101]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_interleave_has_expert_mask_has_num_local_"
            "tokens_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts32_topk6_inter_dim2048_global_experts256/"
            "bf632f3d14712f5c.json")
HERE = os.path.dirname(os.path.abspath(__file__))
TOKENS = [int(t) for t in os.environ.get("KB_TOKENS", "16,256,2048,8192,32768").split(",")]
ORIGINAL = 2048  # the delivered kernel's own workload


def run():
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": t} for t in TOKENS]))
    ref = kb.load_dir(os.path.join(HERE, "ref"))
    s1 = kb.load_dir(os.path.join(HERE, "s1k0"))
    s2 = kb.load_dir(os.path.join(HERE, "s2k0"))
    points, notes = [], []
    for case in task.cases:
        t = int(kb._case_axes(case)["n_tokens"])
        acc = {lab: kb.accuracy(task, k.run, case) for lab, k in (("ref", ref), ("s1k0", s1), ("s2k0", s2))}
        print(case, acc, flush=True)
        notes.append(f"{case}: ref acc {acc['ref']}")
        arms = {"aiter 2-stage, scales per K step": ref.run, "same, control": ref.run,
                "stage-1 k0 scales probe": s1.run, "stage-2 k0 scales probe": s2.run}
        times = kb.time_kernels(task, case, arms)
        place = {"op": "fused_moe", "n_tokens": t, "model_dim": 4096, "inter_dim": 2048, "n_experts": 32,
                 "topk": 6, "global_experts": 256, "quant": "a8w4 mxfp4", "routes_per_local_expert": t * 6 / 256}
        r = times["aiter 2-stage, scales per K step"]
        points.append(kb.point(place, r, times["same, control"],
                               labels=("aiter 2-stage, scales per K step", "same, control"),
                               control=True, line=101))
        # the statement: the probe that drops the K movement of the scales saves nothing (tie)
        for lab in ("stage-1 k0 scales probe", "stage-2 k0 scales probe"):
            points.append(kb.point(place, times[lab], r, labels=(lab, "aiter 2-stage, scales per K step"),
                                   claim="tie", original=False, line=101))
    return {"points": points, "finding": "; ".join(notes)}
