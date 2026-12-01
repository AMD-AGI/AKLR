"""moe/few_tokens.md, Cost and risk, line 182 (E9): "Every stage-1 workgroup, those past the device bound included,
loads the items, builds the histogram and runs step d's scan: 144-554 workgroups at 8-64 tokens; ... The head's own
cost is not measured here; on the 896-expert fold above, running the sort chain twice added 0.5-1.5%, and a
barrier-free per-wave sort did not gain (field, E9)."  Also line 186 (LDS words of sort scratch), checked from code.

E9's kernel (896 experts, a fp8 x MXFP4 SiTUv2 fold) is not delivered in this form; the relation (cost of the sort
chain run a second time per stage-1 workgroup) is measured on the page's own delivered kernel (257 experts, top-9,
dim 6144, inter 256), whose builder is copied into head2/ with one edit: after step d, the histogram clear, the LDS
atomic adds and step d's scan run once more (same result). Arm a: delivered kernel; arm b: head run twice.
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "moe__few_tokens__08_cost_and_risk", "page": "moe/few_tokens.md", "statements": [182, 186]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
            "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/5d5b47d0fbd5c2ba.json")
TOKENS = (8, 16, 32, 64)


def run():
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": t} for t in TOKENS]))
    single = kb.load_impl(TEMPLATE)
    double = kb.load_dir(os.path.join(HERE, "head2"))
    for case in task.cases:
        m = kb._case_axes(case)["n_tokens"]
        for label, k in (("single", single), ("double", double)):
            acc = kb.accuracy(task, k.run, case)
            print(case, label, acc, flush=True)
        arms = {"sort head once (delivered)": single.run, "sort head twice": double.run}
        if m == 32:
            arms["sort head once (delivered), control"] = single.run
        t = kb.time_kernels(task, case, arms, baseline=(m in (8, 64)))
        place = {"op": "fused_moe", "n_tokens": m, "n_experts": 257, "topk": 9, "model_dim": 6144,
                 "inter_dim": 256, "stage1_workgroups": {8: 144, 16: 288, 32: 518, 64: 554}[m],
                 "sort_passes": (9 * m + 255) // 256}
        a, b = t["sort head once (delivered)"], t["sort head twice"]
        points.append(kb.point(place, a, b, labels=("sort head once (delivered)", "sort head twice"),
                               claim="tie", original=False, line=182))
        diffs = kb._at_case([y - x for x, y in zip(a, b)], case)
        points.append(kb.value(place, diffs, what="added time of a second sort chain per stage-1 workgroup",
                               line=182))
        if "baseline" in t:
            points.append(kb.point(place, a, t["baseline"], labels=("delivered fold, 2 nodes", "aiter fused_moe"),
                                   claim=None, line=182))
        if m == 32:
            points.append(kb.point(place, a, t["sort head once (delivered), control"],
                                   labels=("sort head once (delivered)", "same, second label"),
                                   control=True, line=182))
    return {"points": points,
            "finding": "cost of running the fold's sort head (histogram clear, atomics, step-d scan) a second time "
                       "in every stage-1 workgroup of the 257-expert MXFP4 fold at 8-64 tokens"}
