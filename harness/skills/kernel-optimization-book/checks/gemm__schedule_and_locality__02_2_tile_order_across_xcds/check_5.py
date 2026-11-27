"""gemm/schedule_and_locality.md §2, line 99 (E6, E7, E8):

"... sweep every group size up to 8 and past it (on one bf16 dense GEMM, 9 beat every value <= 8 that was tried ... by
1.2-5.8% on two shapes, and 4 won at the third, where 9 was not tried (E6)), not 3-5 points, on every shape class you
are scored on: (E7) adjacent GROUP_M values differed by up to ~14% (9% paired). Re-sweep the group size after every
tile change: (E8) ..."

E6-E8's FlyDSL tuning-run kernels (N 7168 x K 35840, N 7168 x K 768, N 8448 x K 7168) are not delivered here; the
relation (the best GROUP_M can sit past 8, adjacent values can differ by many percent, the best moves with the tile)
is measured on the Triton bf16 NT GEMM (tgemm/kernel.py, 8-XCD xcd_remap_pid, 1D band) at E6's m = 2732 x N 7168 x
K 35840, E7's m = 16384 x N 7168 x K 768, E8's m = 16384 x N 8448 x K 7168 with two tiles (256x128, 128x256).
Every GROUP_M is compared with GROUP_M 4 (the page's default) and with its neighbour.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import common

META = {"order": "gemm__schedule_and_locality__02_2_tile_order_across_xcds", "page": "gemm/schedule_and_locality.md",
        "statements": [99]}

GMS = [1, 2, 3, 4, 6, 8, 9, 12]
PLACES = [(2732, 7168, 35840, 256, 128), (16384, 7168, 768, 256, 128), (16384, 8448, 7168, 256, 128),
          (16384, 8448, 7168, 128, 256)]


def lab(gm, bm, bn):
    return f"8-XCD clustering, 1D band GROUP_M {gm}, {bm}x{bn} tile"


def run():
    points, notes = [], []
    specs = []
    for i, (m, n, k, bm, bn) in enumerate(PLACES):
        cfgs = {lab(g, bm, bn): dict(nx=8, gm=g, bm=bm, bn=bn) for g in GMS}
        if i == 0:
            cfgs[lab(4, bm, bn) + " again"] = cfgs[lab(4, bm, bn)]
        specs.append((f"{m}x{n}x{k}x{bm}", m, n, k, cfgs))
    readings = common.measure_all(specs, notes)  # one timing call: every round reads every place's arms
    for i, (m, n, k, bm, bn) in enumerate(PLACES):
        t = readings[f"{m}x{n}x{k}x{bm}"]
        place = {"op": "gemm", "m": m, "n": n, "k": k, "dtype": "bf16", "tile": f"{bm}x{bn}x64",
                 "tiles": -(-m // bm) * -(-n // bn), "kernel": "triton NT"}
        base = lab(4, bm, bn)
        for g in GMS:
            if g != 4:
                points.append(kb.point(place, t[base], t[lab(g, bm, bn)], labels=(base, lab(g, bm, bn)), line=99))
        for g0, g1 in zip(GMS, GMS[1:]):
            if 4 not in (g0, g1):
                points.append(kb.point(place, t[lab(g0, bm, bn)], t[lab(g1, bm, bn)],
                                       labels=(lab(g0, bm, bn), lab(g1, bm, bn)), line=99, adjacent=True))
        if i == 0:
            points.append(kb.point(place, t[base], t[base + " again"], labels=(base, base + " again"), control=True,
                                   line=99))
    return {"points": points, "notes": notes,
            "finding": "GROUP_M 1-12 against GROUP_M 4 and against its neighbour on a Triton bf16 NT GEMM (see points)"}
