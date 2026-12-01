"""flydsl/kernels/flydsl_kernel_library.md, section "FlyDSL MoE kernels described in the case pages", line 144:
"Several items below run only at token counts where their kernel is not the one to use (aiter or another kernel is
faster there); the rows give the token counts."

The 257-expert, inter-dim-256 all-m kernel (f13fecf15dbe0a9d, the row for 1-2 tokens) against aiter's baseline at
n_tokens 1, 2 (the row's own counts), 128 and 256 (outside the fold kernel's 8-64; check_1 covers 8-64).
Control: the all-m kernel under two labels at n_tokens 1. Output bound: SNR > 15 dB against the baseline (the
delivered kernel reads 19.9 dB at n_tokens 1, 27-30 dB at 8-64).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_kernel_library__06_flydsl_moe_kernels_described_in_the_case",
        "page": "flydsl/kernels/flydsl_kernel_library.md", "statements": [144]}

ALLM = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
        "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/f13fecf15dbe0a9d.json")


def run():
    points, notes = [], []
    task = kb.Task(kb.schema_text(ALLM, workloads=[{"n_tokens": m} for m in (1, 2, 128, 256)]))
    allm = kb.load_impl(ALLM)
    A = "257/256 all-m kernel (f13fec, ds_bpermute act gather at m 1-2)"
    for case in task.cases:
        m = int(kb._case_axes(case)["n_tokens"])
        place = {"op": "fused_moe", "model_dim": 6144, "n_experts": 257, "topk": 9, "inter_dim": 256, "n_tokens": m}
        acc = kb.accuracy(task, allm.run, case)["out"]
        notes.append(f"{case} allm snr={acc.get('snr_db')}")
        if not (acc.get("snr_db", 0) > 15):
            raise RuntimeError(f"{case} wrong output: {acc}")
        arms = {"allm": allm.run}
        if m == 1:
            arms["allm_again"] = allm.run
        t = kb.time_kernels(task, case, arms, baseline=True)
        if m == 1:
            points.append(kb.point(place, t["allm"], t["allm_again"], labels=(A, A + " again"), control=True, line=144))
        points.append(kb.point(place, t["allm"], t["baseline"], labels=(A, "aiter baseline"), line=144))
    return {"points": points, "finding": "; ".join(notes)}
