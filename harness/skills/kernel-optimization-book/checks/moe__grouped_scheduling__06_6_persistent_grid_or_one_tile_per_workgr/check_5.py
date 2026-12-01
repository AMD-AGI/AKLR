"""moe/grouped_scheduling.md §6 "Persistent grid or one tile per workgroup", line 228 (E35):

"When it can pay: free registers and a loop that prefetches the next tile across the boundary. ... On a dense GEMM
at one workgroup per CU, pairing two tiles alone was 0.78% slower, and pairing with the peeled tail's prefetch aimed
at the next tile was 0.69% faster than one tile per workgroup: the value of a persistent worker is the next tile's
fill overlapping this tile's epilogue (`../gemm/mainloop.md` §3, persistent carry), not the launch it saves."
E35: Turbo A6W4 dense forward 16384x21504x3072 (not on this machine).

The relation (a persistent walk with and without the next tile's fill under this tile's tail, against one tile per
workgroup) is measured on the p3A FlyDSL bf16 GEMM (p3a_walk/, copied from /shared/ab_kernels/p3A) with one knob
added to the copy, NOCARRY: the walk loads both of the next tile's stages after this tile's epilogue instead of
stage 0 under its last K blocks. Arms on one 256x256 body: 'one tile per workgroup', 'persistent 256 with carry'
(the builder's walk), 'persistent 256, no carry' (NOCARRY). Axes: rounds of tiles (3 / 6 / 18 / 60 at K=512),
K steps per tile (8 at K=512, 16 at K=1024, 64 at K=4096). The walk needs whole 256-CU rounds: m a multiple of 16384.
Ruler: kb.time_kernels on AKLR's gemm task at the place, cache flushed; accuracy against the baseline.
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "p3a_walk"))
import kbcheck as kb
import arms as p3

META = {"order": "moe__grouped_scheduling__06_6_persistent_grid_or_one_tile_per_workgr",
        "page": "moe/grouped_scheduling.md", "statements": [228]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
PLACES = {(3072, 512): [16384, 32768, 98304, 327680], (3072, 1024): [32768], (3072, 4096): [32768]}
ONE = "one tile per workgroup (256x256)"
CARRY = "persistent 256, next tile's fill under this tile's tail (carry)"
NOCARRY = "persistent 256, next tile's fill after the epilogue (no carry)"
MIN_SNR_DB = 40.0


def run():
    points, snrs = [], []
    for (n, k), ms in PLACES.items():
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            runs = {ONE: p3.make_run("one_tile"), CARRY: p3.make_run("walk"), NOCARRY: p3.make_run("walk_nocarry")}
            control = (k, m) == (512, 98304)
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
            points.append(kb.point(place, t[NOCARRY], t[ONE], labels=(NOCARRY, ONE), claim="tie", line=228))
            points.append(kb.point(place, t[CARRY], t[NOCARRY], labels=(CARRY, NOCARRY), claim="a", line=228))
            points.append(kb.point(place, t[CARRY], t[ONE], labels=(CARRY, ONE), claim="a", line=228))
            if control:
                points.append(kb.point(place, t[ONE + " (2)"], t[ONE], labels=(ONE + " (2)", ONE), control=True,
                                       line=228))
    return {"points": points,
            "finding": f"p3A FlyDSL 256x256 body: persistent walk with and without carry against one tile per "
                       f"workgroup; all arms SNR >= {min(snrs):.1f} dB against the baseline"}
