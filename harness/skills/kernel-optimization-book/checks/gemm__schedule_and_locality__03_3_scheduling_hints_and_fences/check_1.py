"""gemm/schedule_and_locality.md line 175 (E18, E19, E45):
"LLVM also moves work across waits you place by hand; pin it with `sched_barrier(0)`. Loads issued up front for
latency sink behind the MFMAs, keeping VGPRs low (a fence after them was +0.6-2.6% on rows with >= 12 loads (E18);
(E45) on other small-M split-K shapes with 12-32 loads it ranged from -1.5% to +12%; race it). MFMAs issued before
an inline-asm `s_waitcnt` + `s_barrier` sank past it, 8 of 28 (a fence in front cut the time 0.8-3.8% at M >= 893
and 1.4-1.7% at M = 64-96, and added 1.1-2.4% at M = 56, 60 and 112 (E19); race it)."

Part A (E18): delivered gemm_n144_k7168 (f8ab3dbed316f795), sched_barrier(0) after the up-front K-slice loads
forced on / off. Loads per wave = (MW + 1) * UNROLL: m<=32 8, m=40..64 12, m=80/96 16, m=112 24. The fence only
exists for m <= 112 (one unrolled pass); the delivered kernel fences m in (56..112).
Part B (E19): delivered gemm_n1536_k7168 (3710ec19de2ec868), sched_barrier(0) in front of the mid-tile
s_waitcnt + s_barrier (sync_tile) forced on / off. The delivered config fences m<=112 only when m % bm == 0 (not at
56, 60, 112) and every m > 112.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import common as c

META = {"order": "gemm__schedule_and_locality__03_3_scheduling_hints_and_fences",
        "page": "gemm/schedule_and_locality.md", "statements": [175]}

N144_LOADS = {16: 8, 48: 12, 64: 12, 96: 16, 112: 24}
N1536_M = (56, 64, 112, 893, 2732, 9397)


def run():
    points, notes = [], []
    on, off = c.variant("n144_fence_on"), c.variant("n144_fence_off")
    t = c.task(c.IMPLS + "gemm_n144_k7168/f8ab3dbed316f795.json", 144, 7168, list(N144_LOADS))
    for case in t.cases:
        m = int(kb._case_axes(case)["m"])
        arms = {"fence after loads": on.run, "no fence": off.run}
        if m == 64:
            arms["fence after loads (same arm)"] = on.run
        r = c.race(t, case, arms, notes)
        place = {"op": "gemm", "n": 144, "k": 7168, "m": m, "loads_per_wave": N144_LOADS[m],
                 "kernel": "gemm_n144_k7168 split-K, loads up front"}
        if len(r) >= 2:
            points.append(kb.point(place, r["fence after loads"], r["no fence"],
                                   labels=("fence after up-front loads", "no fence (loads sink)"),
                                   claim="a" if N144_LOADS[m] >= 12 else None,
                                   original=m in (64, 96, 112), line=175))
        if "fence after loads (same arm)" in r:
            points.append(kb.point(place, r["fence after loads"], r["fence after loads (same arm)"],
                                   labels=("fence after up-front loads", "fence after up-front loads, again"),
                                   control=True, line=175))
    on, off = c.variant("n1536_fence_on"), c.variant("n1536_fence_off")
    t = c.task(c.IMPLS + "gemm_n1536_k7168/3710ec19de2ec868.json", 1536, 7168, list(N1536_M))
    for case in t.cases:
        m = int(kb._case_axes(case)["m"])
        r = c.race(t, case, {"fence": on.run, "no fence": off.run}, notes)
        place = {"op": "gemm", "n": 1536, "k": 7168, "m": m, "kernel": "gemm_n1536_k7168 LDS DMA ring"}
        if len(r) == 2:
            points.append(kb.point(place, r["fence"], r["no fence"],
                                   labels=("fence before inline-asm sync", "no fence before sync"),
                                   claim="b" if m in (56, 60, 112) else "a", original=True, line=175))
    on_ = sum(p["winner"] == "a" for p in points if not p.get("control"))
    return {"points": points, "notes": notes,
            "finding": f"fence arm faster at {on_} of {len([p for p in points if not p.get('control')])} places"}
