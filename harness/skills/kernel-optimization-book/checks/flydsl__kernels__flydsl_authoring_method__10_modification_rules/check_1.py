"""flydsl/kernels/flydsl_authoring_method.md, section "Modification rules", lines 188-189 (no evidence cited):
  188 "The `@flyc.jit` external signature (as called by the harness) must not change."
  189 "Do not modify the build system, compilation flags, test harness, or benchmark framework."
Both are rules of the task, not measured relations. What a measurement can decide is the premise an author acts
on: whether a kernel's own compile flags (FlyDSL's per-kernel `flyc.compile[hints]`, which 186 of 366 delivered
FlyDSL kernels set) change its time. Arm a: the delivered bf16 GEMM n=1024 k=7168 as delivered (kernarg preload
count 16 via `llvm_options`); arm b: the same source with `_COMPILE_HINTS = {}` (no_hints/kernel.py).
"""
import os, sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_authoring_method__10_modification_rules",
        "page": "flydsl/kernels/flydsl_authoring_method.md", "statements": [188, 189]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = os.path.dirname(os.path.abspath(__file__))


def run():
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168},
                                  workloads=[{"m": 1}, {"m": 8}, {"m": 16}, {"m": 64}, {"m": 128}]))
    hinted = kb.load_impl(TEMPLATE)
    plain = kb.load_dir(os.path.join(HERE, "no_hints"))
    acc = {}
    for case in task.cases:
        m = int(case.split("=")[1])
        acc[m] = (kb.accuracy(task, hinted.run, case), kb.accuracy(task, plain.run, case))
        print(case, "accuracy delivered / no hints:", acc[m])
        arms = {"kernarg preload 16": hinted.run, "no compile hints": plain.run}
        if m == 64:
            arms["kernarg preload 16 (control)"] = hinted.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "n": 1024, "k": 7168, "m": m}
        points.append(kb.point(place, t["kernarg preload 16"], t["no compile hints"],
                               labels=("kernarg preload 16", "no compile hints"),
                               claim=None, original=(m in (1, 64)), line=189))
        if m == 64:
            points.append(kb.point(place, t["kernarg preload 16"], t["kernarg preload 16 (control)"],
                                   labels=("kernarg preload 16", "kernarg preload 16 (control)"),
                                   control=True, line=189))
    return {"points": points, "accuracy": {str(k): str(v) for k, v in acc.items()},
            "finding": "per-kernel compile hint (kernarg preload) on vs off, same kernel source, m=1..128"}
