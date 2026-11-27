"""gemm/schedule_and_locality.md line 218 (E24):
"Prefetching across the stage barrier can pay once the barrier moves before the last K step's final MFMA groups,
with the freed stage refilled under them. (E24) +~1% on an 8-wave bf16 2-stage loop; moving the barrier alone lost
up to 4.4%."

Kernel: delivered gemm_n3072_k512 (fa4e12923a15c59a), the E24 kernel (256x256 tile, 2x4 waves, BK 64, 2 LDS stages,
persistent): it carries the kept change (barrier after group 2 of the last K step, next block's first A/B fragments
read from the other stage under groups 3-4, the freed stage refilled after the barrier). Other arm
(variants/n3072_late_nopf, make_variants.py): the incumbent structure, barrier after the last MFMA group, every
refill after it, no fragment prefetch across it (all refills issued in one burst after the barrier: E24's incumbent
spread its DMA slots, so this arm is not that incumbent exactly). Third arm (variants/n3072_moved_nopf): the kept
change minus the prefetch only (barrier still before the final groups, refills under them), which isolates what the
prefetch across the moved barrier adds. E24's own "barrier moved alone" arm (prefetch, DMA slots unchanged) is not
built here.
Axes: m (tiles = ceil(m/256) * 12 against 256 CUs: m=2048 is 96 tiles, under one round; m=8192 384 tiles; E24's m are
35107, 104093, 342073 = 1656 .. 16044 tiles).
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import common as c

META = {"order": "gemm__schedule_and_locality__03_3_scheduling_hints_and_fences",
        "page": "gemm/schedule_and_locality.md", "statements": [218]}
MS = (2048, 8192, 35107, 104093, 342073)


def run():
    points, notes = [], []
    moved, late = c.variant("n3072_delivered"), c.variant("n3072_late_nopf")
    moved_nopf = c.variant("n3072_moved_nopf")
    t = c.task(c.IMPLS + "gemm_n3072_k512/fa4e12923a15c59a.json", 3072, 512, list(MS))
    for case in t.cases:
        m = int(kb._case_axes(case)["m"])
        arms = {"moved": moved.run, "late": late.run, "moved_nopf": moved_nopf.run}
        if m == 35107:
            arms["moved again"] = moved.run
        r = c.race(t, case, arms, notes)
        place = {"op": "gemm", "n": 3072, "k": 512, "m": m, "tiles": -(-m // 256) * 12,
                 "kernel": "gemm_n3072_k512 8-wave 2-stage persistent"}
        if "moved" in r and "late" in r:
            points.append(kb.point(place, r["moved"], r["late"],
                                   labels=("barrier before last groups, prefetch + refill under them",
                                           "barrier after last group, no prefetch across it"),
                                   claim="a" if m >= 35107 else None, original=m >= 35107, line=218))
        if "moved" in r and "moved_nopf" in r:
            points.append(kb.point(place, r["moved"], r["moved_nopf"],
                                   labels=("barrier before last groups, prefetch + refill under them",
                                           "barrier before last groups, refill under them, no prefetch"),
                                   claim="a" if m >= 35107 else None, original=m >= 35107, line=218))
        if "moved_nopf" in r and "late" in r:
            points.append(kb.point(place, r["moved_nopf"], r["late"],
                                   labels=("barrier before last groups, refill under them, no prefetch",
                                           "barrier after last group, no prefetch across it"),
                                   claim=None, line=218))
        if "moved again" in r:
            points.append(kb.point(place, r["moved"], r["moved again"],
                                   labels=("barrier before last groups, prefetch + refill under them",
                                           "the same, again"), control=True, line=218))
    for n in notes:
        print(n)
    return {"points": points, "notes": notes, "finding": "see points"}
