"""gemm/grid_pricing.md §10 "Persistent tiles per workgroup", line 418 (E31, E44, E53).

"Keeping B resident in LDS gained ~1% or lost in the two FlyDSL kernels tried; B sitting in L2 does not by itself
rule it out. (E31) At K=128 with a sub-MB B, a persistent kernel holding each workgroup's B slice gained ~1% at
M=16384 and lost 10-22% at M=9397. (E44) At K=512 (N=7168, m=512) keeping the B panel in LDS for two 64-row sub-tiles
per workgroup lost 12.5-19.3% ... (E53) In a HIP GEMM without software pipelining (64x64 bf16 tiles, K=128 and 256),
re-reading B every tile hit L2 on 95-100% of the extra requests and still took 1.03-1.21x the time of keeping B
resident."

E31's and E44's FlyDSL kernels (tuning runs of other projects) are not on this machine. E53's HIP probe is rebuilt
here (bres/kernel.py): a persistent bf16 GEMM, 64x64 tiles, whole K in LDS, no software pipelining, 4 waves of
16x16x16 MFMAs; grid 256 CUs x workgroups per CU the LDS allows; each workgroup walks a contiguous n-block-major chunk
of tiles. Arms on the same code: 'B block kept in LDS across a workgroup's tiles' (reloaded when the n-block changes)
and 'B block re-read into LDS every tile'.
Axes: K (128, 256: the share of a tile the B fill is), B bytes against the 4 MiB L2 (384 KB to 16 MB), tiles per
workgroup (3 to 128: how many B fills residency saves). E53's ruler was rocprofv3 kernel time after a 1 GiB read;
here AKLR's graph ruler with its cache flush (B comes from HBM once per call in both arms).
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bres"))
import kbcheck as kb
import kernel as bres

META = {"order": "gemm__grid_pricing__10_10_persistent_tiles_per_workgroup",
        "page": "gemm/grid_pricing.md", "statements": [418]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
# (n, k) -> m
PLACES = {(1536, 128): [8192, 16384], (1536, 256): [16384], (16384, 128): [32768], (65536, 128): [8192],
          (8192, 256): [32768]}
RES = "persistent 64x64, B block kept in LDS across the workgroup's tiles"
RER = "persistent 64x64, B block re-read into LDS every tile"
MIN_SNR_DB = 40.0


def run():
    points, snrs = [], []
    for (n, k), ms in PLACES.items():
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            runs = {RES: bres.make_run("resident"), RER: bres.make_run("reread")}
            control = (n, k, m) == (1536, 128, 16384)
            if control:
                runs[RES + " (2)"] = bres.make_run("resident")
            for label, fn in runs.items():
                snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
                assert snr > MIN_SNR_DB, (case, label, snr)
                snrs.append(snr)
            t = kb.time_kernels(task, case, runs)
            tiles = (m // 64) * (n // 64)
            grid = bres.CUS * bres.per_cu(k)
            place = {"op": "gemm", "n": n, "k": k, "m": m, "tile": "64x64", "tiles": tiles, "grid": grid,
                     "tiles_per_workgroup": round(tiles / grid, 2), "b_bytes": n * k * 2, "dtype": "bf16"}
            orig = (n, k) in ((1536, 128), (1536, 256))
            points.append(kb.point(place, t[RES], t[RER], labels=(RES, RER), claim="a", original=orig, line=418))
            if control:
                points.append(kb.point(place, t[RES + " (2)"], t[RES], labels=(RES + " (2)", RES), control=True,
                                       line=418))
    return {"points": points,
            "finding": f"HIP persistent 64x64 GEMM without pipelining, B kept in LDS against re-read per tile; all "
                       f"arms SNR >= {min(snrs):.1f} dB against the baseline"}
