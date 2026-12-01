"""gemm/grid_pricing.md §10 "Persistent tiles per workgroup", line 404 (E29, E30, E41).

"Race a start delay on half of each XCD's workgroups (`s_sleep` before the first fill when `pid // 8` is odd; a few
thousand clocks). (E29, E30) +1-3% at 6-20 tiles per workgroup, null at ~60. (E41) At N=28672, K=512 the best delay
count moved with M and with other changes ..."

E29/E30's kernel (bf16 GEMM N 3072 K 512, a tuning run of another project) is not on this machine. The nearest that
is: p3A of the A/B kernels (/shared/ab_kernels/p3A, FlyDSL bf16 GEMM), copied to p3a_walk/kernel.py; its persistent
walk (256 workgroups walking whole rounds of 256x256 tiles, next tile's stage 0 loaded under the last K blocks) has
the statement's delay as its own knob: STAGGER=S, STAG_MODE=0 puts `s_sleep` S units (64 clocks each) before the
first fill of the first-round workgroups with (pid // 8) odd (p3a_walk/arms.py).
Arms: the walk, and the walk with 8, 32, 64, 128 and 512 units (about 0.5k, 2k, 4k, 8k, 32k clocks; 512 shows the
knob acts).
Axes: tiles per workgroup (3, 6, 18, 60: E29's 6.5 / 19 / 63), K steps per tile (8 at K=512, 16 at K=1024), N
(B 3 MB at N 3072 against the 4 MiB L2; 28 MB at N 28672, E41's N, at a whole round count).
Ruler: kb.time_kernels on AKLR's gemm task at the place (graph, cache flushed); accuracy against the baseline.
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "p3a_walk"))
import kbcheck as kb
import arms as p3

META = {"order": "gemm__grid_pricing__10_10_persistent_tiles_per_workgroup",
        "page": "gemm/grid_pricing.md", "statements": [404]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
# (n, k) -> m, whole 256-CU rounds of 256x256 tiles
PLACES = {(3072, 512): [16384, 32768, 98304, 327680], (3072, 1024): [32768], (28672, 512): [4096]}
DELAYS = (8, 32, 64, 128, 512)
WALK = "persistent 256 walk, no start delay"
MIN_SNR_DB = 40.0


def delayed(units):
    return f"persistent 256 walk, s_sleep {units} units (~{units * 64} clocks) on pid//8 odd before first fill"


def run():
    points, snrs = [], []
    for (n, k), ms in PLACES.items():
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            runs = {WALK: p3.make_run("walk")}
            for d in DELAYS:
                runs[delayed(d)] = p3.make_run(f"stagger{d}")
            control = (n, k, m) == (3072, 512, 32768)
            if control:
                runs[WALK + " (2)"] = p3.make_run("walk")
            for label, fn in runs.items():
                snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
                assert snr > MIN_SNR_DB, (case, label, snr)
                snrs.append(snr)
            t = kb.time_kernels(task, case, runs)
            tiles = (m // 256) * (n // 256)
            tpw = tiles / 256
            place = {"op": "gemm", "n": n, "k": k, "m": m, "tile": "256x256", "tiles": tiles,
                     "tiles_per_workgroup": tpw, "k_steps": k // 64, "dtype": "bf16"}
            # E29/E30: +1-3% at 6-20 tiles per workgroup, null at ~60; nothing said elsewhere
            claim = "a" if 6 <= tpw <= 20 and k == 512 and n == 3072 else ("tie" if tpw >= 60 else None)
            orig = n == 3072 and k == 512 and tpw >= 6
            for d in DELAYS:
                points.append(kb.point(place, t[delayed(d)], t[WALK], labels=(delayed(d), WALK), claim=claim,
                                       original=orig, line=404, delay_units=d))
            if control:
                points.append(kb.point(place, t[WALK + " (2)"], t[WALK], labels=(WALK + " (2)", WALK), control=True,
                                       line=404))
    return {"points": points,
            "finding": f"p3A FlyDSL persistent walk with and without a start delay on half of each XCD's workgroups; "
                       f"all arms SNR >= {min(snrs):.1f} dB against the baseline"}
