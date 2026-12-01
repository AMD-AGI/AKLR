"""moe/grouped_scheduling.md §6 "Persistent grid or one tile per workgroup", line 236 (E36):

"Another persistent form worth racing: a dense persistent grid with no workgroup barrier between tiles (C staged per
wave, the next tile's stages filled by the last K-blocks) beat one tile per workgroup by 3-5%
(`../gemm/grid_pricing.md` §10; `../cases/k3_bf16_short_k_large_m.md`)."
E36: bf16 dense GEMM N=3072, K=512, the same 256x256 body as a persistent 256-workgroup grid against one tile per
workgroup, -2.8% to -5.2% time at about 6.5 / 19 / 63 tiles per workgroup (FlyDSL 0.3.2, own graph harness, N=1).
Also line 228's "the value of a persistent worker is the next tile's fill overlapping this tile's epilogue".

E36's kernel is not on this machine. The nearest that is: p3A of the A/B kernels (/shared/ab_kernels/p3A, FlyDSL
bf16 GEMM written for N=3072, K=1024), copied unchanged to p3a_walk/kernel.py. Its builder has the two structures
as knobs on one 256x256 four-wave body (p3a_walk/arms.py):
  'one tile per workgroup' (ONE_TILE), 'persistent 256, next tile's stages loaded under the epilogue' (the walk,
  taken when the tiles are whole 256-CU rounds), and the walk with XFER (the next tile's entry wait does not wait
  for the previous tile's C-store acks).
Axes: tiles per workgroup (rounds: 3, 6, 18, 60; E36's 6.5 / 19 / 63), K steps per tile (8 at K=512, 16 at 1024,
64 at 4096: the share of the epilogue a carry can hide). The walk needs whole rounds, so every m is a multiple of
16384. Ruler: kb.time_kernels on AKLR's gemm task at the place, cache flushed; accuracy against the baseline.
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "p3a_walk"))
import kbcheck as kb
import arms as p3

META = {"order": "moe__grouped_scheduling__06_6_persistent_grid_or_one_tile_per_workgr",
        "page": "moe/grouped_scheduling.md", "statements": [228, 236]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
# (n, k) -> m values; tiles = m / 256 * 12, rounds = tiles / 256
PLACES = {(3072, 512): [16384, 32768, 98304, 327680], (3072, 1024): [32768], (3072, 4096): [32768]}
ONE = "one tile per workgroup (256x256)"
WALK = "persistent 256, next tile's stages loaded under the epilogue"
XFER = "persistent 256, next-tile loads + no wait on C-store acks (XFER)"
MIN_SNR_DB = 40.0


def run():
    points, snrs = [], []
    for (n, k), ms in PLACES.items():
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            runs = {ONE: p3.make_run("one_tile"), WALK: p3.make_run("walk"), XFER: p3.make_run("walk_xfer")}
            control = (k, m) == (512, 32768)
            if control:
                runs[ONE + " (2)"] = p3.make_run("one_tile")
            for label, fn in runs.items():
                snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
                assert snr > MIN_SNR_DB, (case, label, snr)
                snrs.append(snr)
            t = kb.time_kernels(task, case, runs)
            tiles = (m // 256) * (n // 256)
            place = {"op": "gemm", "n": n, "k": k, "m": m, "tile": "256x256", "tiles": tiles,
                     "tiles_per_workgroup": tiles / 256, "k_steps": k // 64, "dtype": "bf16"}
            orig = k == 512 and m >= 32768
            points.append(kb.point(place, t[WALK], t[ONE], labels=(WALK, ONE), claim="a", original=orig, line=236))
            points.append(kb.point(place, t[XFER], t[ONE], labels=(XFER, ONE), claim="a", original=orig, line=236))
            points.append(kb.point(place, t[WALK], t[ONE], labels=(WALK, ONE), claim="a", original=False, line=228))
            if control:
                points.append(kb.point(place, t[ONE + " (2)"], t[ONE], labels=(ONE + " (2)", ONE), control=True,
                                       line=236))
    return {"points": points,
            "finding": f"p3A FlyDSL 256x256 body, persistent walk against one tile per workgroup; all arms SNR >= "
                       f"{min(s for s in snrs):.1f} dB against the baseline"}
