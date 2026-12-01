"""moe/INDEX.md line 127 (§ Kernels to start from), no evidence cited:
"The book's case pages. What each FlyDSL fused MoE kernel runs at each token count and how ... is in § Mechanism of
each page, and what it measured in § Result: fused_moe_shuffled_16x16.md (16x16-shuffled weights, hidden 6144, top-9:
257, 65 and 33 experts), fused_moe_interleave_swiglu.md (clamped SwiGLU, hidden 4096) and
fused_moe_interleave_swiglu_hidden7168.md (clamped SwiGLU, hidden 7168)."

The statement is a pointer. This check reads, for one delivered kernel of each pointed-to page, the relation its
§ Result reports at one token count (the delivered kernel faster than aiter's fused MoE, the baseline) so that the
pointer is known to lead to kernels that exist here and still do what the page says:
  shuffled_16x16 257/256 all-m kernel, m 2 (page: 2.489 at m 1-2 upper end)
  interleave_swiglu hidden 4096, 256 experts, inter 256, per-route kernel, m 4 (page: 2.006-2.920 at m 1-8)
  interleave_swiglu hidden 7168, 384 experts, inter 384, m 4 (page: 1.081-3.808 at m 1-64)
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__INDEX__03_kernels_to_start_from", "page": "moe/INDEX.md", "statements": [127]}

IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
KERNELS = [
    ("shuffled_16x16 hidden 6144 257 experts top-9 inter 256, all-m kernel (no sort, two launches at m<=2)",
     IMPLS + "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/f13fecf15dbe0a9d.json", 2),
    ("interleave_swiglu hidden 4096 256 experts top-6 inter 256, per-route kernel (one workgroup per route)",
     IMPLS + "fused_moe_interleave_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts256_topk6_inter_dim256/8e1a32b04ba2889d.json", 4),
    ("interleave_swiglu hidden 7168 384 experts top-6 inter 384, inter-384 kernel (routes one per workgroup row at m<=4)",
     IMPLS + "fused_moe_interleave_has_swiglu_limit_gate_up_interleaved_model_dim7168_n_experts384_topk6_inter_dim384/15ab9c1502094957.json", 4),
]


def run():
    points, notes = [], []
    for i, (label, path, m) in enumerate(KERNELS):
        task = kb.Task(kb.schema_text(path, workloads=[{"n_tokens": m}]))
        kernel = kb.load_impl(path)
        page = path.split("/")[-2]
        for case in task.cases:
            acc = kb.accuracy(task, kernel.run, case)
            notes.append(f"{page} {case} accuracy {acc}")
            arms = {"delivered": kernel.run}
            if i == 0:
                arms["delivered_again"] = kernel.run
            times = kb.time_kernels(task, case, arms, baseline=True)
            axes = task.schema.workloads[0].axes
            place = {"op": "fused_moe", "kernel": page, "n_tokens": int(case.split("=")[1])}
            points.append(kb.point(place, times["delivered"], times["baseline"],
                                   labels=(label, "aiter fused_moe baseline"), claim="a", original=True, line=127))
            if i == 0:
                points.append(kb.point(place, times["delivered"], times["delivered_again"],
                                       labels=("delivered", "delivered (same arm)"), control=True, line=127))
    return {"points": points, "notes": notes,
            "finding": "one delivered kernel of each of the three case pages the pointer names, against aiter's fused MoE at one token count of its § Result"}
