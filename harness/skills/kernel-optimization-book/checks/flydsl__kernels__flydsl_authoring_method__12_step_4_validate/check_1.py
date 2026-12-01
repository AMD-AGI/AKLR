"""flydsl/kernels/flydsl_authoring_method.md, Step 4 - validate (no evidence cited):
 line 213: "1. **Correctness first.** Never trade it for speed."
 line 215: "3. **Report speedup ratio AND absolute optimized time (ms).** A better ratio with a *worse* absolute
   time means the baseline shifted, not that the kernel improved - **treat an absolute regression as a
   failure even when the ratio looks better.**"

What is measured (line 215): how much the absolute time of one unchanged delivered kernel and of the baseline
move between placements of the inputs (a 0 / 4 GiB filler allocated before the task) and between processes
(the 3 runs), against how much the paired ratio baseline/kernel moves. If absolute times move by several
percent while the kernel is unchanged, an 'absolute regression' of that size is not a regression; if the
baseline moves independently of the kernel, a ratio shift is a baseline shift. Accuracy of the delivered kernel
is checked against the baseline at every case (line 213 is not decided by timing).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_authoring_method__12_step_4_validate",
        "page": "flydsl/kernels/flydsl_authoring_method.md", "statements": [213, 215]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MS = [1, 16, 64, 256]


def run():
    import torch
    points = []
    kernel = kb.load_impl(TEMPLATE)
    acc = {}
    filler = None
    for gib in (0, 4):
        if gib:
            filler = torch.empty(gib << 30, dtype=torch.uint8, device="cuda")
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": m} for m in MS]))
        for case in task.cases:
            m = int(float(case.split("m=")[1].split(",")[0]))
            a = kb.accuracy(task, kernel.run, case)
            acc[f"{gib}:{case}"] = a
            times = kb.time_kernels(task, case, {"ring": kernel.run, "ring_copy": kernel.run}, baseline=True)
            place = {"op": "gemm", "n": 1024, "k": 7168, "m": m, "filler_gib": gib}
            points.append(kb.point(place, times["ring"], times["ring_copy"],
                                   labels=("delivered ring GEMM", "same kernel, second label"),
                                   control=True, line=215))
            points.append(kb.point(place, times["ring"], times["baseline"],
                                   labels=("delivered ring GEMM", "aiter baseline"), line=215,
                                   original=False))
            points.append(kb.value(place, times["ring"], what="delivered ring GEMM absolute time", line=215))
            points.append(kb.value(place, times["baseline"], what="aiter baseline absolute time", line=215))
            ratios = [b / k for k, b in zip(times["ring"], times["baseline"])]
            points.append(kb.value(place, ratios, what="speedup ratio baseline/delivered", unit="x", line=215))
        del task
    del filler
    return {"points": points, "accuracy": {k: str(v) for k, v in acc.items()},
            "finding": "absolute times of an unchanged kernel and of the baseline per placement and per process, "
                       "against the paired ratio"}
