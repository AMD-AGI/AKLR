"""gemm/schedule_and_locality.md §2, line 125 (E9):

"A persistent loop strides by the grid, not by 1. Then one dispatch round's tiles stay inside one band and the
workgroups co-resident on an XCD share a B tile from L2. A consecutive walk per workgroup widened the live band and
cost 2.7-4.0% (E9) (gemm_mxfp4_kernel.py:2962-2966)."

E9's Turbo MXFP4 kernel is not on this machine; the relation is measured on a persistent Triton bf16 NT GEMM
(tgemm/kernel.py, PERSIST = 256 workgroups, 8-XCD xcd_remap_pid, GROUP_M 4, 256x128x64 tile) with three walks:
work ids strided by the grid (remap on the work id), a consecutive chunk of work ids per workgroup (remap on the work
id), and a consecutive chunk of post-remap tiles with the chunks dealt so each XCD runs a contiguous run of them.
Places: tiles per workgroup 1 (no walk: the arms are the same work), 2, 4, 8 and 16.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import common

META = {"order": "gemm__schedule_and_locality__02_2_tile_order_across_xcds", "page": "gemm/schedule_and_locality.md",
        "statements": [125]}

S = "persistent 256 WGs, work ids strided by the grid"
W = "persistent 256 WGs, consecutive chunk of work ids per WG"
P = "persistent 256 WGs, consecutive chunk of post-remap tiles, chunks XCD-contiguous"
O = "one tile per workgroup"
CFGS = {S: dict(nx=8, gm=4, persist=256, stride=0), W: dict(nx=8, gm=4, persist=256, stride=1),
        P: dict(nx=8, gm=4, persist=256, stride=2), O: dict(nx=8, gm=4)}
PLACES = [(4096, 2048, 4096), (4096, 4096, 4096), (8192, 4096, 4096), (8192, 8192, 4096), (8192, 8192, 1024),
          (16384, 8192, 2048)]


def run():
    points, notes = [], []
    specs = []
    for i, (m, n, k) in enumerate(PLACES):
        cfgs = dict(CFGS)
        if i == 3:
            cfgs[S + " again"] = CFGS[S]
        specs.append((f"{m}x{n}x{k}", m, n, k, cfgs))
    readings = common.measure_all(specs, notes)  # one timing call: every round reads every place's arms
    for i, (m, n, k) in enumerate(PLACES):
        t = readings[f"{m}x{n}x{k}"]
        tiles = (m // 256) * (n // 128)
        place = {"op": "gemm", "m": m, "n": n, "k": k, "dtype": "bf16", "tile": "256x128x64", "tiles": tiles,
                 "tiles_per_wg": tiles // 256, "kernel": "triton NT persistent"}
        claim = "a" if tiles > 256 else None
        points.append(kb.point(place, t[S], t[W], labels=(S, W), claim=claim, line=125))
        points.append(kb.point(place, t[S], t[P], labels=(S, P), claim=claim, line=125))
        points.append(kb.point(place, t[S], t[O], labels=(S, O), line=125))
        if i == 3:
            points.append(kb.point(place, t[S], t[S + " again"], labels=(S, S + " again"), control=True, line=125))
    return {"points": points, "notes": notes,
            "finding": "grid-strided against consecutive persistent walks on a Triton bf16 NT GEMM (see points)"}
