"""moe/few_tokens.md, section "2. Fold the routing sort into stage 1".

line 72 (E1): "Measured on the source, its fold off and on at these sizes, with the same inputs, one median per arm":
    3 nodes vs folded 39.09/34.38, 53.20/49.68, 84.28/79.19, 102.04/95.67 us at 8/16/32/64 tokens;
    vs aiter 1.007/1.146, 1.015/1.088, 1.058/1.132, 1.043/1.099.
line 82 (E4, E5): "Lower-bound speedups of the folded kernel over aiter ... 1.122, 1.079, 1.099, 1.081" (E4);
    1.129, 1.087, 1.117, 1.090 (E5).

"The source" (the ported-from implementation) has no copy here. Its relation (sort as a node of its own vs the
sort folded into stage 1) is measured on the delivered kernel of the same shape (257 experts, top-9, model dim
6144, inter 256, MXFP4), whose builder has the knob `fold`:
  - "sort folded into stage 1, 2 nodes": the delivered kernel (8..64 tokens) / fold_ext (same source, the
    served token set widened to 2..256);
  - "aiter sort node + stage 1 unfolded + stage 2, 3 nodes": unfold/ (unfold_ext/ for 2..256): the same stage 1
    built with fold=False, reading the sorted ids and gather rows (m_indices) from aiter.moe_sorting
    (output_aux=True, which also zeroes `out`), then the same stage 2.
Axis: tokens (M*9 routed items, the per-CTA redundant sort work grows with it, the grid grows with it too).
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "moe__few_tokens__02_2_fold_the_routing_sort_into_stage_1", "page": "moe/few_tokens.md",
        "statements": [72, 82]}

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
            "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/5d5b47d0fbd5c2ba.json")
TOKENS = [2, 8, 16, 32, 64, 128, 256]
ORIGINAL = {8, 16, 32, 64}
E1_UNFOLD = {8: 39.086, 16: 53.201, 32: 84.284, 64: 102.04}
E1_FOLD = {8: 34.376, 16: 49.683, 32: 79.193, 64: 95.673}
E4 = {8: 1.1220, 16: 1.0786, 32: 1.0987, 64: 1.0805}
FOLD = "sort folded into stage 1 (2 nodes)"
UNFOLD = "aiter sort node + unfolded stage 1 + stage 2 (3 nodes)"


def run():
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": m} for m in TOKENS]))
    delivered = kb.load_impl(TEMPLATE)
    fold_ext = kb.load_dir(os.path.join(HERE, "fold_ext"))
    unfold = kb.load_dir(os.path.join(HERE, "unfold"))
    unfold_ext = kb.load_dir(os.path.join(HERE, "unfold_ext"))
    acc = {}
    for case in task.cases:
        m = int(case.split("=")[1])
        orig = m in ORIGINAL
        f = delivered if orig else fold_ext
        u = unfold if orig else unfold_ext
        for label, k in (("fold", f), ("unfold", u)):
            snr = kb.accuracy(task, k.run, case)["out"]["snr_db"]
            acc[f"{case} {label}"] = round(snr, 1)
            assert snr > 30.0, f"{label} at {case}: snr {snr:.1f} dB"   # delivered kernel reads 37.6-50.7 dB
        arms = {"fold": f.run, "unfold": u.run}
        if m == 8:
            arms["fold_ctl"] = f.run
        t = kb.time_kernels(task, case, arms, baseline=True)
        place = {"op": "fused_moe", "n_tokens": m, "n_experts": 257, "topk": 9, "model_dim": 6144, "inter_dim": 256}
        points.append(kb.point(place, t["fold"], t["unfold"], labels=(FOLD, UNFOLD), claim="a", original=orig,
                               line=72))
        points.append(kb.point(place, t["fold"], t["baseline"], labels=(FOLD, "aiter fused_moe (baseline)"),
                               claim="a" if orig else None, original=orig, line=82, claimed_ratio=E4.get(m)))
        points.append(kb.point(place, t["unfold"], t["baseline"], labels=(UNFOLD, "aiter fused_moe (baseline)"),
                               original=orig, line=72))
        if orig:
            points.append(kb.value(place, t["unfold"], what="call time, 3 nodes", claimed=E1_UNFOLD[m],
                                   original=True, line=72))
            points.append(kb.value(place, t["fold"], what="call time, folded", claimed=E1_FOLD[m],
                                   original=True, line=72))
        if m == 8:
            points.append(kb.point(place, t["fold"], t["fold_ctl"], labels=(FOLD, FOLD + " (again)"),
                                   control=True, line=72))
    return {"points": points, "accuracy_snr_db": acc,
            "finding": "folded vs 3-node arm and vs aiter at 2..256 tokens on the same tensors"}
