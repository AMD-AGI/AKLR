"""gemm/schedule_and_locality.md §2, line 114 (E40), with line 82's relation (E2) and line 99's band-width sweep:

114: "Race the XCD order; the band's L2 footprint alone does not decide it. ... (E40) Past the slice, clustering was
still 3-17% faster than the round-robin on a bf16 8192x8192 GEMM in Triton (256x128 tile, GROUP_M = 4, band slices of
8-64 MiB), while one GROUP_M = 2 cell lost 10%."
82: "keeping the group's workgroups on the same XCD at the same time (cluster across all 8 XCDs) can win or lose by
shape: (E2) ... 8 XCDs with GROUP_M = 4 against 4 XCDs with GROUP_M = 8 gained 0.79% at K = 2944 and lost 1.91% at
K = 5760 ... Sweep it per K."  (E2's grouped fp8 dgrad is not here: the same pair of orders on the dense GEMM.)

Arms (tgemm/kernel.py, Turbo's xcd_remap_pid then a 1D GROUP_M band, 256x128x64 tile): 8-XCD clustering against the
hardware round-robin (identity) at GROUP_M 4 and 2, and 4-XCD clustering with GROUP_M 8.
Places: M = N = 8192 at K 1024 (band slice GROUP_M*BLOCK_M*K*2 B = 2 MiB, under the 4 MiB L2), 4096 (8 MiB),
16384 (32 MiB), 32768 (64 MiB); M = N = 4096, K 8192 (512 tiles, 2 rounds of 256 CUs); M 16384 x N 2048, K 4096
(B 16 MiB, 16 tile columns).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import common

META = {"order": "gemm__schedule_and_locality__02_2_tile_order_across_xcds", "page": "gemm/schedule_and_locality.md",
        "statements": [114, 82]}

C4 = "8-XCD clustering (xcd_remap_pid), GROUP_M 4"
R4 = "round-robin (identity order), GROUP_M 4"
C2 = "8-XCD clustering, GROUP_M 2"
R2 = "round-robin (identity order), GROUP_M 2"
X8 = "4-XCD clustering, GROUP_M 8"
CFGS = {C4: dict(nx=8, gm=4), R4: dict(nx=1, gm=4), C2: dict(nx=8, gm=2), R2: dict(nx=1, gm=2), X8: dict(nx=4, gm=8)}
PLACES = [(8192, 8192, 1024), (8192, 8192, 4096), (8192, 8192, 16384), (8192, 8192, 32768), (4096, 4096, 8192),
          (16384, 2048, 4096)]


def run():
    points, notes = [], []
    specs = []
    for i, (m, n, k) in enumerate(PLACES):
        cfgs = dict(CFGS)
        if i == 1:
            cfgs[C4 + " again"] = CFGS[C4]
        specs.append((f"{m}x{n}x{k}", m, n, k, cfgs))
    readings = common.measure_all(specs, notes)  # one timing call: every round reads every place's arms
    for i, (m, n, k) in enumerate(PLACES):
        t = readings[f"{m}x{n}x{k}"]
        tiles = (m // 256) * (n // 128)
        place = {"op": "gemm", "m": m, "n": n, "k": k, "dtype": "bf16", "tile": "256x128x64", "tiles": tiles,
                 "band_slice_mib_gm4": 4 * 256 * k * 2 / 2 ** 20, "kernel": "triton NT"}
        orig = m == n == 8192 and k >= 4096
        points.append(kb.point(place, t[C4], t[R4], labels=(C4, R4), claim="a" if orig else None,
                               original=orig, line=114))
        points.append(kb.point(place, t[C2], t[R2], labels=(C2, R2),
                               claim="b" if (m == n == 8192 and k == 32768) else None,
                               original=m == n == 8192 and k == 32768, line=114))
        points.append(kb.point(place, t[C4], t[X8], labels=(C4, X8), line=82))
        points.append(kb.point(place, t[C4], t[C2], labels=(C4, C2), line=99))
        if i == 1:
            points.append(kb.point(place, t[C4], t[C4 + " again"], labels=(C4, C4 + " again"), control=True,
                                   line=114))
    return {"points": points, "notes": notes,
            "finding": "8-XCD clustering against round-robin and 4-XCD/GROUP_M 8 on a Triton bf16 NT GEMM over "
                       "band slices of 2-64 MiB (see points)"}
