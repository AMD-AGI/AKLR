"""gemm/small_m.md section 5, line 269 (E118, the N=6144, K=1536 part) and line 310 (E120), on the delivered
n6144_k1536 kernel, the final kernel of the run those records come from (n6144k1536/kernel.py: delivered source,
plus make_run and a probe flag).

line 269: "at N=6144, K=1536, 2 waves with no K split and A issued first, against 4 waves splitting K 2 ways, read
0.4-1.0% faster at m <= 8 in a probe ..., and the run's final kernel uses it"

line 310: "Compute-deletion probes are diagnostics, not an upper bound on compute's share. ... (E120) Removing the
loop's compute from N=6144/K=1536 reduced the recorded time by 7.7% at m=128 (8.01 -> 7.39 us) and 1.5% at m=1."
The probe here deletes the loop's LDS reads and MFMAs and keeps every DMA (A and B still land in LDS); its output is
wrong by design and is not checked.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as c

META = {"order": "gemm__small_m__05_5_tile_warps_and_pipeline", "page": "gemm/small_m.md", "statements": [269, 310]}


def run():
    points, notes = [], []
    v = kb.load_dir(os.path.join(c.HERE, "n6144k1536"))
    # delivered m <= 8 row: (BN, BK, waves, A stages, pf_t0, stagger, M split, (wm, wn, wk), B stages, A first)
    two = "2 waves (1x2x1), no K split, A first (delivered)"
    four = "4 waves (1x2x2), K split 2, A first"
    four_b = "4 waves (1x2x2), K split 2, B first"
    cfg2 = (32, 128, 2, 8, 0, 0, 0, (1, 2, 1), 8, 1)
    cfg4 = (32, 128, 4, 8, 0, 0, 0, (1, 2, 2), 8, 1)
    cfg4b = (32, 128, 4, 8, 0, 0, 0, (1, 2, 2), 8, 0)
    for m in (1, 4, 8, 16):
        runs = {two: v.make_run(cfg2), four: v.make_run(cfg4), four_b: v.make_run(cfg4b)}
        if m == 1:
            runs[two + " (again)"] = runs[two]
        times, snr = c.race(6144, 1536, m, runs)
        notes.append(f"n6144 k1536 m={m} snr {snr}")
        place = {"op": "gemm", "n": 6144, "k": 1536, "m": m, "kernel": "n6144_k1536 builder, 32x128 tile"}
        for other in (four, four_b):
            if other in times and two in times:
                points.append(kb.point(place, times[two], times[other], labels=(two, other),
                                       claim="a" if m <= 8 else None, original=m <= 8, line=269))
        if two + " (again)" in times:
            points.append(kb.point(place, times[two], times[two + " (again)"], labels=(two, two + " (again)"),
                                   control=True, line=269))

    # ---- line 310: the delivered kernel against its no-compute probe, per m -------------------------------------------
    full, probe = "delivered kernel", "same kernel, loop LDS reads + MFMAs deleted (probe)"
    claimed = {1: 1.5, 128: 7.7}
    for m in (1, 8, 32, 64, 128):
        t = c.task(6144, 1536, m)
        runs = {full: v.make_run(), probe: v.make_run(probe=True)}
        snr = c.check(6144, 1536, m, {full: runs[full]})
        times = kb.time_kernels(t, f"m={m}", runs)
        notes.append(f"probe m={m} snr of the delivered kernel {snr}")
        place = {"op": "gemm", "n": 6144, "k": 1536, "m": m}
        points.append(kb.point(place, times[probe], times[full], labels=(probe, full), claim="a" if m in claimed else None,
                               original=m in claimed, line=310))
        cut = [100.0 * (f - p) / f for f, p in zip(times[full], times[probe])]
        points.append(kb.value(place, cut, what="time removed by deleting the loop's compute", unit="%",
                               claimed=claimed.get(m), tolerance_pct=50.0, original=m in claimed, line=310))
    return {"points": points, "notes": notes,
            "finding": "n6144_k1536 final kernel: 2 against 4 waves at m <= 16, and its no-compute probe per m"}
