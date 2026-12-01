"""gemm/epilogue.md section 5, line 206: "C is write-once: race `nt` (aux=2) and `sc1` (aux=16) against the default.
... (E21) On a bf16 GEMM with K=128 and N=1536, `sc1` won at every M from 8 to 16384 (+3.1% to +20.3% per shape, all
17 faster) and `nt` lost at the largest M. (E22) On another (K=512, M ~ 35k-340k), `nt` beat `sc1` by 0-10% and the
default by 1-17%."

Kernels: the delivered bf16 GEMM N=1536 K=128 (d04dde8b, the tuning run of E21, C stored sc1) and N=3072 K=512
(fa4e1292, m 35107..342073, the kernel of E22, C stored nt). Arms: the same source with only the C-store aux changed
(folders n1536k128_aux*, n3072k512_aux*, made by make_variants.py).
"""
import sys; sys.path.insert(0, "/exp"); import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
from common import race, pt, control_pt

META = {"order": "gemm__epilogue__05_5_cache_policy_on_the_store", "page": "gemm/epilogue.md", "statements": [206]}
G = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"


def run():
    points, notes = [], []
    T = G + "gemm_n1536_k128/d04dde8be68a2a26.json"
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in (16, 893, 16384)]))
    for case in task.cases:
        m = int(case.split("=")[1])
        t = race(task, case, "n1536k128", (0, 2, 16), control=16 if m == 893 else None, notes=notes)
        place = {"op": "gemm", "dtype": "bf16", "n": 1536, "k": 128, "m": m, "kernel": "d04dde8b"}
        points += [pt(place, t, 16, 0, claim="a", line=206, original=True),
                   pt(place, t, 16, 2, claim="a" if m == 16384 else None, line=206, original=True),
                   pt(place, t, 0, 2, claim="a" if m == 16384 else None, line=206, original=m == 16384)]
        if m == 893:
            points.append(control_pt(place, t, 16, 206))
    T = G + "gemm_n3072_k512/fa4e12923a15c59a.json"
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in (35107, 342073)]))
    for case in task.cases:
        m = int(case.split("=")[1])
        t = race(task, case, "n3072k512", (0, 2, 16), notes=notes)
        place = {"op": "gemm", "dtype": "bf16", "n": 3072, "k": 512, "m": m, "kernel": "fa4e1292"}
        points += [pt(place, t, 2, 0, claim="a", line=206, original=True),
                   pt(place, t, 2, 16, claim="a" if m == 342073 else None, line=206, original=True),
                   pt(place, t, 16, 0, claim=None, line=206, original=True)]
    return {"points": [p for p in points if p], "notes": notes,
            "finding": "C-store aux 0/2/16 races on the delivered bf16 N1536 K128 (m 16..16384) and N3072 K512 "
                       "(m 35107, 342073) kernels"}
