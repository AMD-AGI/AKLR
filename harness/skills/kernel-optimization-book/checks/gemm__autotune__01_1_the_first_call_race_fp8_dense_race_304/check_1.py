"""gemm/autotune.md §1 "The first-call race", line 56 (E1): "Keep the race; do not replace it with a model ...
Off the scored set, wgrad cells regressed, three of them by 13-14%. Restoring the race recovered every cell."

Turbo's dense fp8 GEMM is not on this machine. The general relation (a static, analytically chosen plan tuned on the
scored shapes, against the best of a short candidate list raced per shape) is measured on the delivered FlyDSL
a8w8 GEMM (n6288 k7168, m 320..8192), whose `_plan` is such a static model: at each place every candidate of its
own builder (8-wave 256-row tiles, 8-wave 208-row tiles; whole m in one launch) is timed
against the plan. A candidate beating the plan by >2% is a cell a race would have recovered.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__autotune__01_1_the_first_call_race_fp8_dense_race_304", "page": "gemm/autotune.md",
        "statements": [56]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json"
HERE = Path(__file__).resolve().parent
# (n, k, m, scored?): the delivered kernel's scored shape, then off-set shapes (Llama-2 7B/70B projections and
# wgrad-like cells with a long K and m as the hidden size), across tile count vs 256 CUs and B against L2/MALL.
PLACES = [(6288, 7168, 4096, True), (6288, 7168, 8192, True),
          (22016, 4096, 4096, False), (4096, 11008, 4096, False),
          (4096, 8192, 11008, False), (1024, 8192, 2048, False)]
ARMS = {"8-wave 256-row tile, one launch": "8w_256", "8-wave 208-row tile, one launch": "8w_208"}  # the 4-wave arm over all of m did not finish in 15 min


def run():
    mod = kb.load_dir(HERE / "a8w8", entry="variants.py")
    points, notes = [], []
    for n, k, m, scored in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        kernels = {"static plan (_plan)": mod.plan_run}
        for label, kind in ARMS.items():
            kernels[label] = mod.make(kind)
        good = {}
        for label, fn in kernels.items():
            try:
                acc = kb.accuracy(task, fn, case)
            except Exception as e:  # a geometry that does not hold leaves the race, as in Turbo's
                notes.append(f"{case} n={n} k={k} {label}: {type(e).__name__}")
                continue
            notes.append(f"n={n} k={k} {case} {label}: {acc}")
            good[label] = fn
        if "static plan (_plan)" not in good:
            continue
        good["static plan, again"] = mod.plan_run
        t = kb.time_kernels(task, case, good)
        place = {"op": "gemm_a8w8", "n": n, "k": k, "m": m, "scored": scored}
        for label in good:
            if label.startswith("static"):
                continue
            points.append(kb.point(dict(place, arm=label), t[label], t["static plan (_plan)"],
                                   labels=(label, "static plan"), claim=None if scored else "a",
                                   original=False, line=56))
        if n == 6288 and m == 4096:
            points.append(kb.point(dict(place, arm="control"), t["static plan, again"], t["static plan (_plan)"],
                                   labels=("static plan", "static plan"), control=True, line=56))
    return {"points": points, "notes": notes,
            "finding": "per place: whether any candidate of the builder beats the kernel's static plan (a race would pick it)"}
