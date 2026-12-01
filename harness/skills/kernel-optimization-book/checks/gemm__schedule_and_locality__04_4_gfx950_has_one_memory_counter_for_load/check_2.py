"""gemm/schedule_and_locality.md section 4, line 225 (unmarked): "Stores in flight count in `vmcnt`, so waiting for a
load also waits for every earlier store." and the section's rule "Write a wait as 'what may still be in flight' ...
leave outstanding only the fills that nothing reads before a later phase" (line 232), measured at GEMM level.

The kernels of the section's evidence (Turbo's MXFP4 whole loop, a gpt-oss grouped fp8 wgrad) are not on this machine.
The relation is measured on the p3A FlyDSL bf16 GEMM (p3a/, an unchanged copy of /shared/ab_kernels/p3A), whose
builder has it as a knob (p3a/arms.py): in the persistent walk the previous tile's C stores are issued between the next
tile's two ring stages, and the next tile's entry wait either counts them (walk_xfer: waits for stage 0 only) or not
(walk: the one counter makes the same wait drain every C store too). Axes: K steps per tile (4 .. 64, the entry wait's
share of a tile) and tiles per workgroup (3 .. 12, the number of tile transitions). n = 3072, 256x256 tiles.
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "p3a"))
import arms as p3  # noqa: E402

META = {"order": "gemm__schedule_and_locality__04_4_gfx950_has_one_memory_counter_for_load",
        "page": "gemm/schedule_and_locality.md", "statements": [225]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
PLACES = {(3072, 256): [16384, 65536], (3072, 512): [32768], (3072, 1024): [32768], (3072, 4096): [16384]}
WALK = "persistent walk, entry wait also drains the previous tile's C stores"
XFER = "persistent walk, entry wait counts the C stores in flight (XFER)"
MIN_SNR_DB = 40.0


def run():
    points, notes = [], []
    for (n, k), ms in PLACES.items():
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            runs = {WALK: p3.make_run("walk"), XFER: p3.make_run("walk_xfer")}
            control = (k, m) == (256, 16384)
            if control:
                runs[WALK + " (2)"] = p3.make_run("walk")
            for label, fn in runs.items():
                snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
                notes.append(f"k{k} m{m} {label}: snr {snr:.1f} dB")
                assert snr > MIN_SNR_DB, (case, label, snr)
            t = kb.time_kernels(task, case, runs)
            tiles = (m // 256) * (n // 256)
            place = {"op": "gemm", "n": n, "k": k, "m": m, "tile": "256x256", "tiles_per_workgroup": tiles // 256,
                     "k_steps": k // 64, "dtype": "bf16", "kernel": "p3A FlyDSL 4-wave persistent walk"}
            points.append(kb.point(place, t[XFER], t[WALK], labels=(XFER, WALK), claim="a", line=225))
            if control:
                points.append(kb.point(place, t[WALK + " (2)"], t[WALK], labels=(WALK + " (2)", WALK), control=True,
                                       line=225))
    return {"points": points, "notes": notes,
            "finding": "p3A persistent walk: an entry wait that leaves the previous tile's C stores in flight against "
                       "one that (by the shared vmcnt) drains them"}
