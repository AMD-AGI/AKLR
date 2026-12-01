"""gemm/grid_pricing.md §10 "Persistent tiles per workgroup", lines 399 (E27, E28) and 415 (E43).

399: "Passing that gate is not a win: race it. (E27) A small-M bf16 GEMM at K=256 with 2560 tiles lost 5.5-12.5% at 2
tiles per workgroup under every store placement ... (E28) At K=512 a 1-per-CU grid walking 6-60 tiles each, whose last
two K-blocks fill the next tile's stages and with no workgroup barrier between tiles (C staged per wave), beat one tile
per workgroup by 3-5%."
415: "In a one-round launch, race dropping the next-tile prefetch the persistent body carries. (E43) At N=28672, K=512,
skipping the last two K-blocks' next-tile DMAs and the last block's wait took m=512 from 20.3 to 19.2 us and left
m=256 unchanged."

E27's and E28's kernels (tuning runs of other projects) are not on this machine. The nearest that is: p3A of the A/B
kernels (FlyDSL bf16 GEMM, /shared/ab_kernels/p3A), copied to p3a_walk/kernel.py; its builder has both structures as
knobs on one 256x256 four-wave body (p3a_walk/arms.py): one tile per workgroup, and a persistent 256 grid walking
whole rounds whose last K blocks load the next tile's stage 0. At exactly one round (256 tiles) the walk builds the
same persistent body with its next-tile loads issued masked: that against one tile per workgroup (no next-tile loads)
is line 415's comparison.
Axes: tiles per workgroup (2 to 60), K steps per tile (4 at K=256 to 64 at K=4096: the share of a tile the epilogue
and the carry are), N (B bytes: 3 MB at N 3072 K 512 against the 4 MiB L2, 32 MB at N 32768).
Ruler: kb.time_kernels on AKLR's gemm task at the place (graph, cache flushed); accuracy against the baseline.
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "p3a_walk"))
import kbcheck as kb
import arms as p3

META = {"order": "gemm__grid_pricing__10_10_persistent_tiles_per_workgroup",
        "page": "gemm/grid_pricing.md", "statements": [399, 415]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
# line 399: (n, k) -> m with whole 256-CU rounds of 256x256 tiles (>= 2 rounds)
WALK_PLACES = {(3072, 512): [16384, 32768, 98304, 327680], (4096, 512): [8192], (4096, 256): [8192, 32768],
               (8192, 256): [4096], (3072, 1024): [32768], (3072, 4096): [16384]}
# line 415: exactly one round (256 tiles)
ONE_ROUND = {(32768, 512): [512], (4096, 512): [4096], (8192, 512): [2048], (4096, 2048): [4096]}
ONE = "one tile per workgroup (256x256, no next-tile loads)"
WALK = "persistent 256, next tile's stage 0 loaded under the last K blocks"
WALK1 = "persistent body in one round, masked next-tile loads under the last K blocks"
MIN_SNR_DB = 40.0


def run():
    points, snrs = [], []
    for line, table in ((399, WALK_PLACES), (415, ONE_ROUND)):
        for (n, k), ms in table.items():
            task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
            for case in task.cases:
                m = int(case.split("=")[1])
                walk = WALK if line == 399 else WALK1
                runs = {ONE: p3.make_run("one_tile"), walk: p3.make_run("walk")}
                control = (line, n, k, m) == (399, 3072, 512, 32768)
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
                if line == 399:
                    # E28 says the walk wins at K=512, 6-60 tiles each; E27 says 2 tiles each at K=256 loses
                    orig = k == 512
                    claim = "b" if (k == 256 and tiles == 512) else "a"
                    points.append(kb.point(place, t[walk], t[ONE], labels=(walk, ONE), claim=claim, original=orig,
                                           line=399))
                else:
                    # the statement: dropping the next-tile prefetch (one tile per workgroup) is faster
                    points.append(kb.point(place, t[ONE], t[walk], labels=(ONE, walk), claim="a",
                                           original=(n, m) == (32768, 512), line=415))
                if control:
                    points.append(kb.point(place, t[ONE + " (2)"], t[ONE], labels=(ONE + " (2)", ONE), control=True,
                                           line=399))
    return {"points": points,
            "finding": f"p3A FlyDSL 256x256 body, persistent walk against one tile per workgroup; all arms SNR >= "
                       f"{min(snrs):.1f} dB against the baseline"}
