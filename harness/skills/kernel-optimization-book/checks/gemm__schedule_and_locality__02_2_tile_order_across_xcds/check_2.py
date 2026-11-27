"""gemm/schedule_and_locality.md §2, line 132 (E41):

"2D bands: compare GM*GN with the per-XCD concurrent window (resident workgroups per XCD: 32 at one workgroup per CU).
GM*GN near the window makes the footprint depend on where the window starts inside the band, and the time can follow:
(E41) on a bf16 GEMM in Triton, near-window 2D bands spread by up to 4.6% over 8 window starts, but 1D bands also by
up to 2.7%, and on two shapes the best near-window 2D band beat the best 1D band by 2-6% at every start. Race 1D
against 2D bands, near-window ones included."

Arms (tgemm/kernel.py): 8-XCD xcd_remap_pid, then a 1D GROUP_M band (2, 4, 8) or a 2D super-tile GM x GN (4x6, 4x8,
2x16; 24-32 tiles, near the window of 32), with the logical tile id rotated by PHASE tiles (0, 8, 16, 24) to move
the window start. 256x128x64 tile. Places (M x N x K): E41's 4096x16384x2048 and 2048x20480x4096, and 8192x8192x4096.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import common

META = {"order": "gemm__schedule_and_locality__02_2_tile_order_across_xcds", "page": "gemm/schedule_and_locality.md",
        "statements": [132]}


def lab(gm, gn, ph):
    band = f"1D band GROUP_M {gm}" if gn == 0 else f"2D band {gm}x{gn}"
    return f"8-XCD clustering, {band}, window start +{ph}"


BANDS = [(2, 0), (4, 0), (8, 0), (4, 6), (4, 8), (2, 16)]
PLACES = [(4096, 16384, 2048), (2048, 20480, 4096), (8192, 8192, 4096)]
ORIG = {(4096, 16384, 2048): (4, 6), (2048, 20480, 4096): (2, 16)}


def run():
    points, notes = [], []
    specs = []
    for i, (m, n, k) in enumerate(PLACES):
        cfgs = {}
        for ph in (0, 16):
            for gm, gn in BANDS:
                cfgs[lab(gm, gn, ph)] = dict(nx=8, gm=gm, gn=gn, phase=ph)
        for ph in (8, 24):
            for gm, gn in ((4, 0), (4, 8)):
                cfgs[lab(gm, gn, ph)] = dict(nx=8, gm=gm, gn=gn, phase=ph)
        if i == 0:
            cfgs[lab(4, 0, 0) + " again"] = cfgs[lab(4, 0, 0)]
        specs.append((f"{m}x{n}x{k}", m, n, k, cfgs))
    readings = common.measure_all(specs, notes)  # one timing call: every round reads every place's arms
    for i, (m, n, k) in enumerate(PLACES):
        t = readings[f"{m}x{n}x{k}"]
        place = {"op": "gemm", "m": m, "n": n, "k": k, "dtype": "bf16", "tile": "256x128x64",
                 "tiles": (m // 256) * (n // 128), "kernel": "triton NT"}
        for ph in (0, 16):
            for gm, gn in ((4, 6), (4, 8), (2, 16)):
                for one in (4, 8):
                    a, b = lab(gm, gn, ph), lab(one, 0, ph)
                    orig = ORIG.get((m, n, k)) == (gm, gn)
                    points.append(kb.point(place, t[a], t[b], labels=(a, b), claim="a" if orig else None,
                                           original=orig, line=132))
            points.append(kb.point(place, t[lab(4, 0, ph)], t[lab(2, 0, ph)], labels=(lab(4, 0, ph), lab(2, 0, ph)),
                                   line=132))
        for gm, gn in ((4, 0), (4, 8)):
            for ph in (8, 16, 24):
                a, b = lab(gm, gn, 0), lab(gm, gn, ph)
                points.append(kb.point(place, t[a], t[b], labels=(a, b), line=132, what_moves="window start"))
        if i == 0:
            a = lab(4, 0, 0)
            points.append(kb.point(place, t[a], t[a + " again"], labels=(a, a + " again"), control=True, line=132))
    return {"points": points, "notes": notes,
            "finding": "1D against near-window 2D bands and the window start, on a Triton bf16 NT GEMM (see points)"}
