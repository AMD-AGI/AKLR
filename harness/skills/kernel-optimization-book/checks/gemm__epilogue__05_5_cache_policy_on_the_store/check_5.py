"""gemm/epilogue.md section 5, lines 248 and 260.
248: "M 512-4096, N=2048, K=2048: (E41) ... (E47) default and `sc0` within +-0.3% at m=4096 and `nt`/`sc1` slower by
0.688%/2.325%; `nt` was 0.496%/1.342% faster than the default at m=512/1024 and 1.256% slower at m=2048".
260: "Do not give `nt` to sub-line stores of 2 bytes per lane; race it on wider ones. ... `nt` breaks part of that
merge and `sc1` all of it, while `sc0` keeps it. (E54) `nt` cost 42-187% at 2 B per lane, `sc0` stayed within +-1.4%
at every width, and at 4 B per lane `nt` ranged from 38% faster to 30% slower."

Kernel: delivered bf16 GEMM N=2048 K=2048 (5a9a1fa1, m 256..4096, C default). Its m=256 route splits K over 4 waves
and stores C one bf16 per lane per row (buffer_store_short: 2 B per lane); m>=512 stores two adjacent columns per lane
(4 B per lane). E54's microbenchmark is not on this machine; this is the same relation on a delivered GEMM.
Arms: same source, only the C-store aux changed (make_variants.py).
"""
import sys; sys.path.insert(0, "/exp"); import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
from common import race, pt, control_pt

META = {"order": "gemm__epilogue__05_5_cache_policy_on_the_store", "page": "gemm/epilogue.md", "statements": [248, 260]}
G = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"


def run():
    points, notes = [], []
    T = G + "gemm_n2048_k2048/5a9a1fa180113692.json"
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in (256, 1024, 2048, 4096)]))
    nt_claim = {1024: "a", 2048: "b", 4096: "b"}
    for case in task.cases:
        m = int(case.split("=")[1])
        t = race(task, case, "n2048k2048", (0, 1, 2, 16), control=0 if m == 256 else None, notes=notes)
        width = "2 B per lane (K split over 4 waves)" if m == 256 else "4 B per lane (column pair)"
        place = {"op": "gemm", "dtype": "bf16", "n": 2048, "k": 2048, "m": m, "kernel": "5a9a1fa1", "store": width}
        if m == 256:
            points += [pt(place, t, 0, 2, claim="a", line=260, original=False),
                       pt(place, t, 0, 16, claim="a", line=260, original=False),
                       pt(place, t, 1, 0, claim="tie", line=260, original=False),
                       control_pt(place, t, 0, 260)]
        else:
            points += [pt(place, t, 2, 0, claim=nt_claim[m], line=248, original=True),
                       pt(place, t, 1, 0, claim="tie", line=248, original=m == 4096),
                       pt(place, t, 0, 16, claim="a" if m == 4096 else None, line=248, original=m == 4096),
                       pt(place, t, 1, 0, claim="tie", line=260, original=False)]
    return {"points": [p for p in points if p], "notes": notes,
            "finding": "C-store aux 0/1/2/16 on the delivered bf16 N2048 K2048 kernel, 2 B per lane at m=256, "
                       "4 B per lane at m>=1024"}
