"""moe/grouped_host_autotune.md, line 34 (section "Route here when", no evidence cited):
"- The autotuner picks a configuration that loses on the deployed distribution or token count."

The bullet is a routing condition, not a measured relation. This check measures its premise on this stack: does a
kernel configuration chosen for one token count lose at another? Two delivered fused_moe kernels of the same op and
shape (model_dim 4096, 256 experts, topk 6, inter_dim 512, MXFP4), each delivered for its own token range:
  - "direct per-route, tuned n<=8"  (7f829107afe8cf06, delivered for n_tokens 1..8)
  - "sorted 2-stage BLOCK_M 32, tuned n>=16" (972c3bd59239eaf2, delivered for n_tokens 16..256)
are timed against each other across n_tokens, on both sides of the 8/16 boundary between their tuned ranges.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_host_autotune__00_route_here_when", "page": "moe/grouped_host_autotune.md",
        "statements": [34]}

D = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
     "fused_moe_interleave_has_swiglu_limit_gate_up_interleaved_model_dim4096_n_experts256_topk6_inter_dim512/")
SMALL = D + "7f829107afe8cf06.json"
LARGE = D + "972c3bd59239eaf2.json"
TOKENS = [1, 2, 4, 8, 16, 64, 256]
SA = "direct per-route, tuned n<=8"
LA = "sorted 2-stage BLOCK_M 32, tuned n>=16"


def run():
    task = kb.Task(kb.schema_text(SMALL, workloads=[{"n_tokens": t} for t in TOKENS]))
    small, large = kb.load_impl(SMALL), kb.load_impl(LARGE)
    points, acc = [], {}
    for case in task.cases:
        n = int(kb._case_axes(case)["n_tokens"])
        acc[case] = {SA: kb.accuracy(task, small.run, case), LA: kb.accuracy(task, large.run, case)}
        arms = {SA: small.run, LA: large.run}
        if n == 8:
            arms[SA + " (copy)"] = small.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "fused_moe", "model_dim": 4096, "n_experts": 256, "topk": 6, "inter_dim": 512,
                 "n_tokens": n}
        # premise: each kernel wins inside its own tuned range, so a choice fixed at one token count loses at the other
        points.append(kb.point(place, t[SA], t[LA], labels=(SA, LA), claim="a" if n <= 8 else "b",
                               original=False, line=34))
        if n == 8:
            points.append(kb.point(place, t[SA], t[SA + " (copy)"], labels=(SA, SA + " (copy)"),
                                   control=True, line=34))
    return {"points": points, "accuracy": acc,
            "finding": "per-token-count winner between the n<=8 and n>=16 delivered fused_moe configurations"}
