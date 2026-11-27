"""gemm/correctness.md, section "3. Races: bitwise repetition, at the timing shape".

line 92 (E3): "Detect a race by repeating the same inputs and comparing outputs bitwise, not by SNR: on a grouped fp8
  GEMM, a race that flipped about 0.17% of repeated runs barely showed in SNR."
line 94 (E4, E31): "Repeat enough: 200 runs looked clean where 500 exposed a 1.5e-5 race; for rates near 1e-4 run tens
  of thousands of times. Make a stale partial differ from a fresh one (on the same inputs they are equal): a race that
  read the previous call's partials showed in 0 of 2000 passes with a fixed seed, 57 with a new seed each pass and 114
  with a fixed seed and the workspace filled with NaN before each call."
line 98 / 101 (E5, E6): "Repeat at the shapes you time ... a race can also follow the tile count instead of K."

E31's HIP probe is not on this machine; fold_probe.hip's fold_nowait rebuilds it: an fp32 split reduction (8 splits,
256 lanes a tile) whose folder (split 0) reads all slots after a fixed delay of `spin` s_sleep(2)s instead of waiting
for its partners, so it reads the previous call's partials when it is early. Four ways of feeding it, each pass's
output compared bitwise with the race-free fold of the same inputs; the SNR (dB) of each differing output against an
fp64 reference (the race-free fold reads ~138 dB). Places: tile count T and delay spin set the race rate.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
from _common import probe, ruler_control

META = {"order": "gemm__correctness__03_3_races_bitwise_repetition_at_the_timing", "page": "gemm/correctness.md",
        "statements": [92, 94, 98]}
CONFIGS = [[8, 0, 500], [8, 30, 2000], [64, 15, 500], [64, 30, 1000], [1024, 30, 200]]


def run():
    res = probe({"fold_T": [], "nowait": CONFIGS})
    points = []
    for r in res["nowait"]:
        place = {"op": "split reduction probe, folder does not wait (fp32, 8 splits)", "tiles": r["T"],
                 "folder_delay_sleeps": r["spin"], "feeding": r["arm"]}
        orig = r["T"] == 8 and r["spin"] == 30
        points.append(kb.value(place, [r["bad_passes"]], what=f"passes of {r['passes']} differing bitwise",
                               unit="passes", line=94, original=orig, median_bad_elements=r["median_bad_elements"],
                               elements=r["elements"]))
        if r["arm"] == "new seed every pass":
            # tile count against race rate (line 98), on the same feeding
            points.append(kb.value({**place, "what": "rate"}, [r["bad_passes"] / r["passes"]],
                                   what="fraction of passes differing bitwise", unit="fraction", line=98))
        finite = [s for s in r["snr_of_bad_passes"] if s > -1.0 or s < -1.0]
        if finite:
            points.append(kb.value(place, [max(finite)], what="highest SNR dB of a differing pass (race-free: ~138)",
                                   unit="dB", line=92, worst_bad_snr=min(finite)))
    points.append(ruler_control(92))
    return {"points": points, "log": res["log"],
            "finding": "; ".join(f"T={r['T']} spin={r['spin']} {r['arm']}: {r['bad_passes']}/{r['passes']}"
                                 for r in res["nowait"])}
