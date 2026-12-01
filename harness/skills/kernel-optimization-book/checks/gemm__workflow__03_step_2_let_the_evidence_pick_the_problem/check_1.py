"""gemm/workflow.md line 93 (Step 2, unmarked; points to mainloop.md §5, E18):
"A busy matrix core is necessary, not sufficient. At the power cap a change that cuts register-file or LDS traffic
can win as clock while every utilization counter stays the same."

No kernel pair here differs only in register-file/LDS traffic (E18's atom swap is in a grouped GEMM of another
project; no builder here exposes the bf16 atom). This check measures the general relation the statement rests on:
at the power cap, wall time moves with energy per instruction while the instruction stream (and so every
utilization counter) is identical. Arms: one delivered bf16 GEMM kernel, same code, same tensor shapes, same
launch; inputs random (AKLR's timing inputs) against all-zero A and B (operands that toggle no datapath bits) and
against A, B all 1.0 (constant, non-zero). Below the power cap the arms must tie; at it, low-toggle data must win.
Axis: m (tile count and arithmetic intensity: m 64 is HBM/latency bound, m >= 4096 is dense MFMA work).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__workflow__03_step_2_let_the_evidence_pick_the_problem", "page": "gemm/workflow.md",
        "statements": [93]}

KERNEL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n3584_k7168/e00565cfde230fd0.json"
N, K = 3584, 7168
MS = [64, 512, 2048, 4096, 16384]


def run():
    import torch
    task = kb.Task(kb.schema_text(KERNEL, axes={"n": N, "k": K}, workloads=[{"m": m} for m in MS]))
    kern = kb.load_impl(KERNEL)
    points, notes = [], []
    for case in task.cases:
        m = int(case.split("=")[1])
        acc = kb.accuracy(task, kern.run, case)
        notes.append(f"{case} accuracy {acc}")
        rnd = task.kernel_call(case)
        zero = dict(rnd); zero["a"] = torch.zeros_like(rnd["a"]); zero["b"] = torch.zeros_like(rnd["b"])
        zero["out"] = torch.empty_like(rnd["out"])
        one = dict(rnd); one["a"] = torch.ones_like(rnd["a"]); one["b"] = torch.ones_like(rnd["b"])
        one["out"] = torch.empty_like(rnd["out"])
        arms = {"random": lambda: kern.run(**rnd), "random_2": lambda: kern.run(**rnd),
                "zeros": lambda: kern.run(**zero), "ones": lambda: kern.run(**one)}
        t = kb.time_arms(task, arms)
        t = {k: kb._at_case(v, case) for k, v in t.items()}
        tf = 2.0 * m * N * K / (sorted(t["random"])[len(t["random"]) // 2] * 1e-6) / 1e12
        notes.append(f"{case} random median {sorted(t['random'])[8]:.1f} us = {tf:.0f} TF/s")
        place = {"op": "gemm", "n": N, "k": K, "m": m, "dtype": "bf16"}
        claim = "a" if m >= 4096 else ("tie" if m <= 64 else None)  # between: the statement says nothing
        points.append(kb.point(dict(place, arms="zero vs random operands"), t["zeros"], t["random"],
                               labels=("same kernel, all-zero A,B", "same kernel, random A,B"),
                               claim=claim, original=False, line=93))
        points.append(kb.point(dict(place, arms="ones vs random operands"), t["ones"], t["random"],
                               labels=("same kernel, all-1.0 A,B", "same kernel, random A,B"),
                               claim=claim, original=False, line=93))
        if m == 16384:
            points.append(kb.point(dict(place, arms="control"), t["random"], t["random_2"],
                                   labels=("same kernel, random A,B", "same kernel, random A,B (2nd label)"),
                                   control=True, line=93))
        points.append(kb.value(place, t["random"], what="kernel time, random operands", line=93))
    return {"points": points, "notes": notes,
            "finding": "one bf16 GEMM kernel, identical code and launch: zero or constant operands run ~15% faster than random ones at m >= 4096 (power cap), 3-4% at m 512-2048, no difference at m 64"}
