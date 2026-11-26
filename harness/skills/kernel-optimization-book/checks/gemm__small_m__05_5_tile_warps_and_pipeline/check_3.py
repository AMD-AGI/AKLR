"""gemm/small_m.md section 5, line 297 (E123; E124 cannot be read here: its band and row-owner kernels are not on
this machine).

line 297: "VGPRs: the register winners issued their loads up front, before the first use: the GEMV at N=1024 held
the whole K of A and B ... (E123) At N=1024, K=7168 a GEMV with one output column per wave doing so beat a per-wave
LDS ring at m=1 (4.48 against 5.02 us) and m=2 (4.89 against 5.13), and lost from m=4 (7.32 against 5.13)."

Arms, both from the delivered n1024_k7168 kernel (skw/kernel.py, delivered source plus make_run / make_gemv_run):
- "GEMV, A and B to VGPRs over the whole K": 4 waves, one output column per wave, every load issued before the
  first dot2, a 64-lane shuffle reduction;
- "per-wave LDS ring": skw (4 waves split K over a 16 x TN tile, R-slot private ring per wave), the delivered m=4
  row (4, 4, 8) at N <= 2048; at N >= 6144 TN=16 (fewer, wider workgroups); R = min(8, K lines a wave).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as c

META = {"order": "gemm__small_m__05_5_tile_warps_and_pipeline", "page": "gemm/small_m.md", "statements": [297]}

GEMV = "GEMV, A and B to VGPRs over the whole K"


def run():
    points, notes = [], []
    places = [(1024, 7168, 1), (1024, 7168, 2), (1024, 7168, 4),
              (512, 4096, 4),
              (2048, 2048, 1), (2048, 2048, 4),
              (6144, 4096, 1), (6144, 4096, 4),
              (28672, 512, 1)]
    for n, k, m in places:
        tn = 4 if n <= 2048 else 16
        r = min(8, k // 256)
        ring = f"per-wave LDS ring, skw (4, {tn}, {r})"
        runs = {GEMV: c.skw().make_gemv_run(), ring: c.skw().make_run((4, tn, r))}
        if (n, k, m) == (1024, 7168, 1):
            runs[GEMV + " (again)"] = runs[GEMV]
        times, snr = c.race(n, k, m, runs)
        notes.append(f"n{n} k{k} m={m} snr {snr}")
        place = {"op": "gemm", "n": n, "k": k, "m": m}
        orig = n == 1024
        claim = ("a" if m <= 2 else "b") if orig else None
        points.append(kb.point(place, times[GEMV], times[ring], labels=(GEMV, ring), claim=claim, original=orig,
                               line=297))
        if GEMV + " (again)" in times:
            points.append(kb.point(place, times[GEMV], times[GEMV + " (again)"], labels=(GEMV, GEMV + " (again)"),
                                   control=True, line=297))
    return {"points": points, "notes": notes,
            "finding": "whole-K register GEMV against a per-wave LDS ring at m 1-4 over N 512-28672, K 512-7168"}
