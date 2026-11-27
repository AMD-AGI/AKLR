"""gemm/schedule_and_locality.md line 212 (E21), on E21's own kernel:
"Where each K step's fragment reads are fenced from its MFMAs by `sched_barrier(0)` (aiter's `splitk_hgemm` loop),
read step kk+1's fragments before step kk's MFMAs. (E21, E22) +0.5-4% on most bf16 tiles, up to ~1% worse on two,
2-4x slower on tiles already at 256 VGPRs (it spilled) ... Race it per tile."

Kernel: delivered gemm_n7168_k768 (be15706702063e46), whose _build_large loop fences each K step's fragment reads
from its MFMAs; FRAG_PF forced to 0 / 1 on its "l" configs (variants/n7168_fpf*). Delivered: FRAG_PF=1 at m 33..96 and
129..1024, 0 at 97..128 and 1025..4096. Tiles: m 48 48x32, m 96 48x64, m 112 64x64, m 893 128x128, m 2732 160x128.
(E21's m: 48, 64, 80, 96, 112, 893, 2732.)
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import common as c

META = {"order": "gemm__schedule_and_locality__03_3_scheduling_hints_and_fences",
        "page": "gemm/schedule_and_locality.md", "statements": [212]}
TILE = {48: "48x32", 96: "48x64", 112: "64x64", 893: "128x128", 2732: "160x128"}


def run():
    points, notes = [], []
    pf1, pf0 = c.variant("n7168_fpf1"), c.variant("n7168_fpf0")
    t = c.task(c.IMPLS + "gemm_n7168_k768/be15706702063e46.json", 7168, 768, list(TILE))
    for case in t.cases:
        m = int(kb._case_axes(case)["m"])
        arms = {"pf1": pf1.run, "pf0": pf0.run}
        if m == 96:
            arms["pf1 again"] = pf1.run
        r = c.race(t, case, arms, notes)
        place = {"op": "gemm", "n": 7168, "k": 768, "m": m, "tile": TILE[m],
                 "kernel": "gemm_n7168_k768 _build_large, fenced K steps"}
        if "pf1" in r and "pf0" in r:
            points.append(kb.point(place, r["pf1"], r["pf0"],
                                   labels=("fragments of step kk+1 read before step kk's MFMAs (FRAG_PF=1)",
                                           "each step reads its own fragments (FRAG_PF=0)"),
                                   claim="b" if m == 2732 else "a", original=True, line=212))
        if "pf1 again" in r:
            points.append(kb.point(place, r["pf1"], r["pf1 again"],
                                   labels=("fragments of step kk+1 read before step kk's MFMAs (FRAG_PF=1)",
                                           "the same, again"), control=True, line=212))
    for line in notes:
        print(line)
    return {"points": points, "notes": notes, "finding": "see points"}
