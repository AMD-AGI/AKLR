"""gemm/grid_pricing.md, section 1, lines 93 and 107 (evidence E34, E35, E36, E37):

  L93  "At M 256-4096 the tuning runs' final kernels for bf16 launched no more workgroups than CUs, one full round
        wherever the tile count allowed it. ... Leaving the round lost both ways (E35): two rounds of narrower tiles
        (N=2048, m=4096: 37.13 against 30.35 us; N=3584, m=4096: 19.60 against 16.32; ...), and half a round of
        wider ones (N=2048, m=2048 on 128 workgroups: +7.4 and +7.7 us, against 19.8 us for the kernel)."
  L107 "Narrowing to fill a partial last round ... on two bf16 GEMMs at M 256-4096 it lost in all six cases tried:
        (E37) at N=7168, K=512, 224-wide tiles that took m=2048 from 224 to 256 workgroups ... 20.71-21.04 against
        17.38 us ...; at m=4096 (448 to 512 tiles) 37.5-38.5 against 31.7; at N=28672, 224-wide tiles ... lost at
        m=256 / 512 / 1024 / 2048. Race it."

The tuning runs' own kernels are not all here and their alternative tiles were probes, so both arms are aiter's
FlyDSL HGEMM (flydsl_hgemm, 4 waves 2x2, BK 64, 2 stages) at the tiles the evidence names: the relation (one full
round against two rounds of narrower tiles / half a round of wider ones; 224-wide tiles filling a 224-tile round
to 256) measured on one builder. Places: the evidence's shapes, and the same choices at long K (4096-7168) where
the per-tile store and prologue are a smaller share. Counts of workgroups are tiles (one tile per workgroup).
"""
import sys; sys.path.insert(0, "/exp")
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import common as c

META = {"order": "gemm__grid_pricing__01_1_count_workgroups_and_dispatch_rounds_b", "page": "gemm/grid_pricing.md",
        "statements": [93, 107]}


def t(bm, bn):
    return dict(block_m=bm, block_n=bn, block_k=64, stages=2, split_k=1, m_waves=2, n_waves=2, k_waves=1,
                group_m=0, policy="ft")


# (line, n, k, m, arm a = the page's choice, arm b = the alternative, original)
PLACES = [
    (93, 2048, 2048, 4096, t(256, 128), t(128, 128), True),    # one round against two of narrower tiles
    (93, 2048, 2048, 2048, t(128, 128), t(256, 128), True),    # one round against half a round of wider tiles
    (93, 3584, 512, 4096, t(256, 224), t(128, 224), True),
    (93, 2048, 7168, 4096, t(256, 128), t(128, 128), False),
    (93, 4096, 4096, 2048, t(256, 128), t(128, 128), False),
    (93, 4096, 4096, 1024, t(128, 128), t(256, 128), False),
    (107, 7168, 512, 2048, t(256, 256), t(256, 224), True),    # 224 tiles against 224-wide tiles filling 256
    (107, 7168, 512, 4096, t(256, 256), t(256, 224), True),
    (107, 28672, 512, 512, t(256, 256), t(256, 224), True),
    (107, 7168, 7168, 2048, t(256, 256), t(256, 224), False),
    (107, 7168, 4096, 1024, t(128, 256), t(128, 224), False),
]


def run():
    points, notes = [], []
    for line, n, k, m, a, b, original in PLACES:
        la, lb = f"{c.name(a, m, n)}", f"{c.name(b, m, n)}"
        times, snr = c.race(n, k, m, {la: a, lb: b})
        place = {"op": "gemm", "m": m, "n": n, "k": k}
        p = kb.point(place, times[la], times[lb], labels=(la, lb), claim="a", original=original, line=line,
                     snr_db=snr, wg_a=c.grid(a, m, n), wg_b=c.grid(b, m, n))
        points.append(p)
        notes.append(f"L{line} n{n} k{k} m{m}: {c.grid(a, m, n)} WG {p['a_median']:.2f} vs {c.grid(b, m, n)} WG "
                     f"{p['b_median']:.2f} us")
        if (n, k, m) == (2048, 2048, 4096):
            points.append(kb.point(place, times[la], times[la], labels=(la, la + " (again)"), control=True,
                                   line=line))
    return {"points": points, "finding": "; ".join(notes)}
