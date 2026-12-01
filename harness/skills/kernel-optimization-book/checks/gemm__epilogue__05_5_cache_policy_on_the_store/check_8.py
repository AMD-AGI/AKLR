"""gemm/epilogue.md section 5, line 257: "Narrow N (64-256, K 4096-6144): (E41) no policy paid on the output except
`sc1` at N=256, m=512 and 1024 (0.3-0.8% faster before those buckets were split across workgroups, and kept on
their split-K output store; it lost 1.7% at m=256)."

Kernel: delivered bf16 GEMM N=256 K=6144 (e1449866, m 256..1024): m=256 stores C directly (aux 0), m=512/1024 split
K over workgroups on different XCDs and the last arrival stores C (aux sc1). Arms: same source, the aux of both
output stores set to one value (make_variants.py, n256k6144_aux*). The split-K partial accesses are unchanged.
"""
import sys; sys.path.insert(0, "/exp"); import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
from common import race, pt, control_pt

META = {"order": "gemm__epilogue__05_5_cache_policy_on_the_store", "page": "gemm/epilogue.md", "statements": [257]}
G = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"


def run():
    points, notes = [], []
    T = G + "gemm_n256_k6144/e144986609f2bd34.json"
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in (256, 512, 1024)]))
    for case in task.cases:
        m = int(case.split("=")[1])
        t = race(task, case, "n256k6144", (0, 2, 16), control=0 if m == 512 else None, notes=notes)
        place = {"op": "gemm", "dtype": "bf16", "n": 256, "k": 6144, "m": m, "kernel": "e1449866",
                 "store": "direct C store" if m == 256 else "split-K last-arrival C store"}
        points += [pt(place, t, 0, 16, claim="a" if m == 256 else "tie", line=257, original=True),
                   pt(place, t, 0, 2, claim="tie", line=257, original=True)]
        if m == 512:
            points.append(control_pt(place, t, 0, 257))
    return {"points": [p for p in points if p], "notes": notes,
            "finding": "output-store aux 0/2/16 on the delivered bf16 N256 K6144 kernel at m 256..1024"}
