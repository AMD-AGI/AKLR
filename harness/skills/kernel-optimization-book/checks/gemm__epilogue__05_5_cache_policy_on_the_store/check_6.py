"""gemm/epilogue.md section 5, line 279: "Start split-K partial stores with `sc1` (aux=16) and measure before caching
them ... Do not mark partials `nt`: aux 18/19 cost (E26) 3-6% against aux 17 (`sc0|sc1`)."  E26: bf16 GEMM N 144 x
K 7168, tuning run, plane stores aux 18/19 0.947-0.967 of aux 17 at m=8/40/64/112/...; aux 0 0.982-0.998 at
m=24/40/64/112.

Kernel: delivered bf16 GEMM N=144 K=7168 (f8ab3dbe, the tuning run of E26), split-K over 2 or 3 workgroups at
m 40..112 with the last-arriving workgroup folding the planes (partials stored with aux 17). Arms: same source,
only the plane-store aux changed (make_variants.py): 0, 16, 17, 18.
"""
import sys; sys.path.insert(0, "/exp"); import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
from common import race, pt, control_pt

META = {"order": "gemm__epilogue__05_5_cache_policy_on_the_store", "page": "gemm/epilogue.md", "statements": [279]}
G = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"


def run():
    points, notes = [], []
    T = G + "gemm_n144_k7168/f8ab3dbed316f795.json"
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in (40, 64, 96, 112)]))
    split = {40: 2, 64: 2, 96: 3, 112: 2}
    for case in task.cases:
        m = int(case.split("=")[1])
        t = race(task, case, "n144k7168", (0, 16, 17, 18), control=17 if m == 64 else None, notes=notes)
        place = {"op": "gemm", "dtype": "bf16", "n": 144, "k": 7168, "m": m, "kernel": "f8ab3dbe",
                 "split_k": split[m], "store": "split-K partial planes, in-kernel fold"}
        points += [pt(place, t, 17, 18, claim="a", line=279, original=True),
                   pt(place, t, 16, 0, claim="a", line=279, original=False),
                   pt(place, t, 17, 0, claim=None, line=279, original=True),
                   pt(place, t, 17, 16, claim=None, line=279, original=False)]
        if m == 64:
            points.append(control_pt(place, t, 17, 279))
    return {"points": [p for p in points if p], "notes": notes,
            "finding": "split-K partial plane store aux 0/16/17/18 on the delivered bf16 N144 K7168 kernel"}
