"""gemm/epilogue.md section 5, lines 214 and 218 (decode m).
214: "M 1-128, K=512, N=7168: (E35) `sc1` with paired 16 B stores gained 5.39% ... (E48) ... `sc1` 2.115-5.470% ahead
of the default at all 8 M on both inputs, m=64 included".
218: "M 1-128, K=512, N=28672: `sc1` lost. (E36) ... (E44) `sc1` minus default: m=1 +2.9%/+10.2%; m=8 +13.4%/+12.2%;
m=16 +0.5%; m=32 +0.4-0.6%; m=64 -0.99%/+0.61%; m=128 +2.2%/+1.9%".

Kernels: delivered bf16 GEMM N=7168 K=512 decode (86265169, m 2..64, C sc1) and N=28672 K=512 decode (9849ffb2,
m 1..128, C default at m<=64 and sc1 at 128). Arms: same source, only the C-store aux changed (make_variants.py).
"""
import sys; sys.path.insert(0, "/exp"); import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
from common import race, pt, control_pt

META = {"order": "gemm__epilogue__05_5_cache_policy_on_the_store", "page": "gemm/epilogue.md", "statements": [214, 218]}
G = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"


def run():
    points, notes = [], []
    T = G + "gemm_n7168_k512/862651698bc1ad5b.json"
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in (2, 16, 64)]))
    for case in task.cases:
        m = int(case.split("=")[1])
        t = race(task, case, "n7168k512s", (0, 2, 16), control=16 if m == 16 else None, notes=notes)
        place = {"op": "gemm", "dtype": "bf16", "n": 7168, "k": 512, "m": m, "kernel": "86265169"}
        points += [pt(place, t, 16, 0, claim="a", line=214, original=True),
                   pt(place, t, 16, 2, claim=None, line=214, original=True)]
        if m == 16:
            points.append(control_pt(place, t, 16, 214))
    T = G + "gemm_n28672_k512/9849ffb29977d6f1.json"
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in (1, 8, 32, 64, 128)]))
    claims = {1: "a", 8: "a", 32: "tie", 64: None, 128: "a"}
    for case in task.cases:
        m = int(case.split("=")[1])
        t = race(task, case, "n28672k512s", (0, 2, 16), notes=notes)
        place = {"op": "gemm", "dtype": "bf16", "n": 28672, "k": 512, "m": m, "kernel": "9849ffb2"}
        points += [pt(place, t, 0, 16, claim=claims[m], line=218, original=True),
                   pt(place, t, 0, 2, claim=None, line=218, original=True)]
    return {"points": [p for p in points if p], "notes": notes,
            "finding": "C-store aux 0/2/16 at decode m on the delivered bf16 N7168 K512 and N28672 K512 kernels"}
