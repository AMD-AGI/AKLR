"""gemm/epilogue.md section 5, lines 226 and 233 (m 256-4096).
226: "M 256-4096, N=6144, K=1536: `sc1` over `sc0` and the default; `nt` slightly ahead of `sc1` at m 512-1024.
(E41) `sc1` won at m=256 (10.90 against 11.17 us with `sc0`) ... (E45) at m=1024 `nt` faster by 0.21-0.43%".
233: "M 256-4096, N=7168, K=512: `sc1` over the default everywhere; against `nt` it depends on m. ... (E46) `sc1` beat
the default at all five m (3.2-9.9%) and `nt` at m=256/512; nt/sc1 within +-0.3% at m=1024, sign differs between
inputs at m=2048; at m=4096 `sc1` led `nt` by 4.1-4.7%."

Kernels: delivered bf16 GEMM N=6144 K=1536 (d98f240e, m 256..1024, C sc1) and N=7168 K=512 (869d8015, m 256..4096,
C nt at m=1024, sc1 elsewhere). Arms: same source, only the C-store aux changed (make_variants.py).
"""
import sys; sys.path.insert(0, "/exp"); import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
from common import race, pt, control_pt

META = {"order": "gemm__epilogue__05_5_cache_policy_on_the_store", "page": "gemm/epilogue.md", "statements": [226, 233]}
G = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"


def run():
    points, notes = [], []
    T = G + "gemm_n6144_k1536/d98f240e6ff6c6bb.json"
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in (256, 1024)]))
    for case in task.cases:
        m = int(case.split("=")[1])
        t = race(task, case, "n6144k1536", (0, 1, 2, 16), control=16 if m == 256 else None, notes=notes)
        place = {"op": "gemm", "dtype": "bf16", "n": 6144, "k": 1536, "m": m, "kernel": "d98f240e"}
        points += [pt(place, t, 16, 1, claim="a" if m == 256 else None, line=226, original=True),
                   pt(place, t, 16, 0, claim="a", line=226, original=True),
                   pt(place, t, 2, 16, claim="tie", line=226, original=True)]
        if m == 256:
            points.append(control_pt(place, t, 16, 226))
    T = G + "gemm_n7168_k512/869d8015b4aaff53.json"
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in (256, 1024, 2048, 4096)]))
    nt_claim = {256: "a", 1024: "tie", 2048: None, 4096: "a"}
    for case in task.cases:
        m = int(case.split("=")[1])
        t = race(task, case, "n7168k512l", (0, 2, 16), notes=notes)
        place = {"op": "gemm", "dtype": "bf16", "n": 7168, "k": 512, "m": m, "kernel": "869d8015"}
        points += [pt(place, t, 16, 0, claim="a", line=233, original=True),
                   pt(place, t, 16, 2, claim=nt_claim[m], line=233, original=True)]
    return {"points": [p for p in points if p], "notes": notes,
            "finding": "C-store aux races at m 256..4096 on the delivered bf16 N6144 K1536 and N7168 K512 kernels"}
