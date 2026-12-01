"""gemm/epilogue.md section 5, lines 241 and 253.
241: "M 512-4096, N=28672, K=512 (persistent, a head and a tail store): the head store's winner changed between
builds. (E41) early builds head `nt` faster at m=1024 and 4096 ... (E47) on a later build, tail kept at `nt`, head
`sc1` faster at each of m=512/1024/2048/4096 (1024: -2.96%; 512 +0.45%, 2048 -0.31%, 4096 -0.85%)".
253: "N=3584, K=512: (E41) `sc1` paid on LDS-staged row stores (the default cost 1.39 us at m=2048) and went both
ways on register-direct stores: lost at m=256 (+0.44 us) ... won on the kept m=1024 128x128 row-group store (the
default +0.76, `nt` +0.24 us against it)."

Kernels: delivered bf16 GEMM N=28672 K=512 persistent (1bb4b87c, m 256..4096; head C aux = sc1 only for single-round
full tiles, else nt; tail nt) and N=3584 K=512 (ecae7e3c, m 256..4096, C sc1 at every m; m=1024 register-direct
CDIR=1). Arms: same source, only the head C-store aux (28672) or every C store's aux (3584) changed.
"""
import sys; sys.path.insert(0, "/exp"); import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
from common import race, pt, control_pt

META = {"order": "gemm__epilogue__05_5_cache_policy_on_the_store", "page": "gemm/epilogue.md", "statements": [241, 253]}
G = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"


def run():
    points, notes = [], []
    T = G + "gemm_n28672_k512/1bb4b87c023603b1.json"
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in (512, 1024, 2048, 4096)]))
    claims = {512: "tie", 1024: "a", 2048: "tie", 4096: "tie"}
    for case in task.cases:
        m = int(case.split("=")[1])
        t = race(task, case, "n28672k512p", (0, 2, 16), control=16 if m == 1024 else None, notes=notes)
        place = {"op": "gemm", "dtype": "bf16", "n": 28672, "k": 512, "m": m, "kernel": "1bb4b87c persistent",
                 "store": "head C store; tail nt"}
        points += [pt(place, t, 16, 2, claim=claims[m], line=241, original=True),
                   pt(place, t, 16, 0, claim=None, line=241, original=False)]
        if m == 1024:
            points.append(control_pt(place, t, 16, 241))
    T = G + "gemm_n3584_k512/ecae7e3c4af063b2.json"
    task = kb.Task(kb.schema_text(T, workloads=[{"m": m} for m in (256, 1024, 2048)]))
    store = {256: "64x64 tile", 1024: "128x128 register-direct (CDIR)", 2048: "128x224 tile"}
    for case in task.cases:
        m = int(case.split("=")[1])
        t = race(task, case, "n3584k512", (0, 2, 16), notes=notes)
        place = {"op": "gemm", "dtype": "bf16", "n": 3584, "k": 512, "m": m, "kernel": "ecae7e3c", "store": store[m]}
        points += [pt(place, t, 16, 0, claim="a" if m in (1024, 2048) else None, line=253, original=True),
                   pt(place, t, 16, 2, claim="a" if m == 1024 else None, line=253, original=True)]
    return {"points": [p for p in points if p], "notes": notes,
            "finding": "head C-store aux on the persistent N28672 K512 kernel and C-store aux on N3584 K512"}
