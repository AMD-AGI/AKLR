"""gemm/grid_pricing.md, section 1, line 87 (evidence E48):

  "On small-M rows that stream a read-once B from HBM a larger grid lost where the base already launched 132-192
   workgroups and won where an untuned base launched 112: (E48) on aiter's FlyDSL bf16 HGEMM at M 8-16, split-K 2,
   split-K 4 and a half-width tile were 7-63% slower on four shapes and 8-11% faster on the fifth. Race a larger
   grid there."

Arms: aiter's FlyDSL HGEMM (flydsl_hgemm). The base at each place is aiter's own tuned configuration for that shape
from its bf16 tuned-GEMM CSVs (gfx950) where one exists, or the untuned 16x64 four-wave tile E48 names for
8x7168x16384 (112 workgroups); the larger grids are the same tile with split-K 2 and 4, and a half-width tile
(block_n / 2, n_waves / 2). Places span the base's grid (64, 112, 132, 192, 224 workgroups) and K (1536-16384).
"""
import sys; sys.path.insert(0, "/exp")
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import common as c

META = {"order": "gemm__grid_pricing__01_1_count_workgroups_and_dispatch_rounds_b", "page": "gemm/grid_pricing.md",
        "statements": [87]}


def cfg(bm, bn, bk, st, sk=1, mw=1, nw=2, kw=1, gm=0):
    return dict(block_m=bm, block_n=bn, block_k=bk, stages=st, split_k=sk, m_waves=mw, n_waves=nw, k_waves=kw,
                group_m=gm, policy="ft")


# (m, n, k, base config, where it comes from, original)
PLACES = [
    (8, 7168, 16384, cfg(16, 64, 128, 4, nw=4), "untuned 16x64 (E48's 112)", True),
    (12, 6144, 7168, cfg(16, 32, 128, 6, nw=2), "aiter tuned M=12", False),
    (10, 6144, 1536, cfg(16, 32, 128, 6, nw=2), "aiter tuned M=10", False),
    (12, 7168, 3584, cfg(16, 32, 64, 8, nw=2), "aiter tuned M=12", False),
    (16, 4224, 7168, cfg(16, 32, 128, 6, nw=2), "aiter's M=12 N=6144 tile at 132 WG", False),
    (16, 2048, 7168, cfg(16, 32, 128, 6, nw=2), "aiter's M=12 N=6144 tile at 64 WG", False),
]


def run():
    points, notes = [], []
    for m, n, k, base, origin, original in PLACES:
        arms = {"base": base, "split-K 2": dict(base, split_k=2), "split-K 4": dict(base, split_k=4),
                "half-width": dict(base, block_n=base["block_n"] // 2, n_waves=max(1, base["n_waves"] // 2))}
        labels = {key: f"{key}: {c.name(v, m, n)}" for key, v in arms.items()}
        times, snr = c.race(n, k, m, {labels[key]: v for key, v in arms.items()})
        place = {"op": "gemm", "m": m, "n": n, "k": k, "base_wg": c.grid(base, m, n)}
        # the statement: the larger grid loses where the base launched 132-192, wins where it launched ~112
        claim = "a" if place["base_wg"] >= 132 else ("b" if place["base_wg"] <= 112 else None)
        built = [key for key in ("split-K 2", "split-K 4", "half-width") if labels[key] in times]
        for key in built:
            points.append(kb.point(place, times[labels["base"]], times[labels[key]],
                                   labels=(labels["base"], labels[key]), claim=claim, original=original, line=87,
                                   base_from=origin, snr_db=snr))
        if original:
            points.append(kb.point(place, times[labels["base"]], times[labels["base"]],
                                   labels=(labels["base"], labels["base"] + " (again)"), control=True, line=87))
        mine = [p for p in points if p["place"] == place and not p.get("control")]
        notes.append(f"m{m} n{n} k{k} base {place['base_wg']} WG: "
                     + ", ".join(f"{key} {p['ratio']:.3f}" for key, p in zip(built, mine)))
    return {"points": points, "finding": "; ".join(notes)}
