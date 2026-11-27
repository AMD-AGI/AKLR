"""gemm/autotune.md §2 "Never regress" -- race timing on short GEMMs, and a palindrome race between two real arms.

Line 74 (E15, E17) head-slot discount of the fixed-order min-of-8 race; line 85 (E2) every extra candidate is another
draw; line 95 (E18) base-first windows after idle bias the race, a palindrome or load before the race removes it:
replayed A-vs-A on two short GEMMs (kernel time ~10-30 us instead of 90-360 us in check_1): the delivered FlyDSL
bf16 GEMM gemm_n1024_k7168 at m=64 and torch.mm bf16 1024^3 on hipBLASLt.
Line 106 (E5): "with the palindrome, 48 of 48 re-runs (eight cells x six) picked the same configuration, in each
cell the arm measured fastest" and line 110 (E6) "score at the deployment M": a palindrome race between two FlyDSL
bf16 GEMMs of different structure (p1A: dot2 GEMV / 16x16 split-4 tiles; p1B: aiter-skinny 4x4x128 ring, no K split;
the A/B kernels of /shared/ab_kernels, copied here) at n=896 k=7168 m=2, 8, 64, against AKLR's ruler (cold cache,
graph) at the same place: does the race pick the arm the deployment ruler says is faster, and every time?
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import races  # noqa: E402

META = {"order": "gemm__autotune__02_2_never_regress_the_incumbent_first_chal", "page": "gemm/autotune.md",
        "statements": [74, 85, 95, 106, 110]}
RACES = 3
PAIR_RACES = 6


def run():
    points, notes = [], []
    fly, acc = races.flydsl_delivered(64)
    notes.append(f"delivered gemm_n1024_k7168 m=64 accuracy {acc}")
    clock = kb.Task(kb.schema_text(races.GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 64}]))
    points += races.run_place({"op": "gemm", "lib": "flydsl delivered", "dtype": "bf16", "m": 64, "n": 1024, "k": 7168},
                              fly, races=RACES, idle_s=4.0, clock_task=clock)
    points += races.run_place({"op": "gemm", "lib": "hipblaslt", "dtype": "bf16", "m": 1024, "n": 1024, "k": 1024},
                              races.hipblaslt_bf16(1024, 1024, 1024), races=RACES, idle_s=4.0)

    pA, pB = kb.load_dir(HERE / "p1A"), kb.load_dir(HERE / "p1B")
    task = kb.Task(kb.schema_text(races.GEMM, axes={"n": 896, "k": 7168}, workloads=[{"m": m} for m in (2, 8, 64)]))
    for case in task.cases:
        m = int(case.split("=")[1])
        for label, k in (("p1A", pA), ("p1B", pB)):
            notes.append(f"n=896 k=7168 {case} {label} accuracy {kb.accuracy(task, k.run, case)}")
        call = task.kernel_call(case)
        a = lambda: pA.run(**call)
        b = lambda: pB.run(**call)
        place = {"op": "gemm", "dtype": "bf16", "n": 896, "k": 7168, "m": m}
        t = kb.time_kernels(task, case, {"p1A": pA.run, "p1B": pB.run})
        points.append(kb.point(dict(place, ruler="aklr graph, cold cache"), t["p1A"], t["p1B"],
                               labels=("p1A dot2 GEMV / 16x16 split-4", "p1B 4x4x128 ring, no K split"), line=110))
        rb, rc, rr = [], [], []
        for _ in range(PAIR_RACES):
            bm, cm, r = races.palindrome(a, b, idle_s=4.0)
            rb.append(bm); rc.append(cm); rr.append(r)
        points.append(kb.point(dict(place, ruler="palindrome race, warm, back-to-back"), rb, rc,
                               labels=("p1A dot2 GEMV / 16x16 split-4", "p1B 4x4x128 ring, no K split"), line=106))
        points.append(kb.value(dict(place, ruler="palindrome race, warm, back-to-back"),
                               [sum(r < 1.0 for r in rr) / len(rr)], what="share of races p1B reads faster",
                               unit="share", line=106))
        points.append(kb.value(dict(place, ruler="palindrome race, warm, back-to-back", margin=1.015),
                               [sum(r * 1.015 < 1.0 for r in rr) / len(rr)],
                               what="share of races p1B (challenger) adopted over p1A at 1.5%", unit="share", line=106))
        points.append(kb.value(dict(place, ruler="palindrome race, warm, back-to-back"), [100 * (r - 1) for r in rr],
                               what="p1B over p1A per race (%)", unit="%", line=106))
    return {"points": points, "notes": notes,
            "finding": "A-vs-A race replays on short GEMMs; palindrome race vs AKLR ruler on two real arms"}
