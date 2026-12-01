"""gemm/grid_pricing.md §10 "Persistent tiles per workgroup", line 390 (no evidence cited).

"With `tiles_per_wg = ceil(tiles / ncu)`, a tile count between two whole CU passes rounds the resident workgroup
count down, and the rest of the device never gets a wave. 'This, not the tile count, is the signal' (`_nt4_resident`,
`gemm_fp8_kernel.py:2089-2095`)."

Turbo's gemm_fp8_kernel.py is not on this machine. The arithmetic is true by construction (tiles 384, ncu 256:
tiles_per_wg 2, 192 workgroups, 64 CUs without one). What a measurement decides is what that costs: whether a grid of
ceil(T / tiles_per_wg) workgroups each walking tiles_per_wg tiles is slower than a grid of every slot walking
floor/ceil(T / slots) tiles (the same longest path, the whole device busy), and how both stand against one tile per
workgroup. Arms on one kernel (bres/kernel.py: persistent bf16 GEMM, 64x64 tiles, whole K=128 in LDS, B kept in LDS
across a workgroup's tiles, 4 waves of MFMA):
    'persistent, grid = slots'            every slot gets a chunk of floor or ceil(T / slots) tiles
    'persistent, grid = ceil(T / tpw)'    tpw = ceil(T / slots) tiles each, fewer workgroups than slots
    'one tile per workgroup'              grid = T
Axes: tiles against slots (1.5, 2.5 and 1.25 passes), slots (256: one per CU as Turbo's ncu; 1024: the 4 per CU the
LDS allows).
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bres"))
import kbcheck as kb
import kernel as bres

META = {"order": "gemm__grid_pricing__10_10_persistent_tiles_per_workgroup",
        "page": "gemm/grid_pricing.md", "statements": [390]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
K = 128
# (n, slots) -> m
PLACES = {(1536, 256): [1024, 1792], (1536, 1024): [4096], (2048, 1024): [2560], (8192, 256): [5120]}
MIN_SNR_DB = 40.0


def run():
    points, snrs = [], []
    for (n, slots), ms in PLACES.items():
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": K}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            tiles = (m // 64) * (n // 64)
            tpw = -(-tiles // slots)
            cgrid = -(-tiles // tpw)
            SL = f"persistent 64x64, grid = {slots} slots, {tiles // slots}-{tpw} tiles each"
            CE = f"persistent 64x64, grid = ceil(T/tpw) = {cgrid}, {tpw} tiles each"
            ON = "one tile per workgroup (64x64, grid = tiles)"
            runs = {SL: bres.make_run("resident", "slots", slots), CE: bres.make_run("resident", "ceil", slots),
                    ON: bres.make_run("resident", "tiles", slots)}
            control = (n, slots, m) == (1536, 256, 1024)
            if control:
                runs[SL + " (2)"] = bres.make_run("resident", "slots", slots)
            for label, fn in runs.items():
                snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
                assert snr > MIN_SNR_DB, (case, label, snr)
                snrs.append(snr)
            t = kb.time_kernels(task, case, runs)
            place = {"op": "gemm", "n": n, "k": K, "m": m, "tile": "64x64", "tiles": tiles, "slots": slots,
                     "passes": round(tiles / slots, 3), "ceil_grid": cgrid, "dtype": "bf16"}
            points.append(kb.point(place, t[SL], t[CE], labels=(SL, CE), claim=None, line=390))
            points.append(kb.point(place, t[CE], t[ON], labels=(CE, ON), claim=None, line=390))
            if control:
                points.append(kb.point(place, t[SL + " (2)"], t[SL], labels=(SL + " (2)", SL), control=True,
                                       line=390))
    return {"points": points,
            "finding": f"HIP persistent 64x64 GEMM: grid of all slots vs ceil(T/tpw) vs one tile per workgroup; all "
                       f"arms SNR >= {min(snrs):.1f} dB against the baseline"}
