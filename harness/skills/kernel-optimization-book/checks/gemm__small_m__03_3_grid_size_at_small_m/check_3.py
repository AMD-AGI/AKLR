"""gemm/small_m.md §3 "Grid size at small M", line 124:
"On a wide N, up to ~64 rows, cover M with one M-block: tile_m = align_up(M, 16) (measured at M <= 84 on N = 38720).
Each M-block re-streams all of B; above ~64 rows race two XCD-paired M-blocks ... (E25, E26) At M=24 on a 38720-wide
weight, two M-blocks of 16 took 127.7 us and one block of 32 took 90.4 us; three or more M-blocks were 2-4x slower
than the best kernel recorded for the row."

E25/E26's kernel (aiter fork's FlyDSL tuner kernel) is not here, nor its K. The relation (one M-block of
align_up(M,16) rows against several of 16 or 32 rows, same tile width) is raced on the delivered n1024_k7168 builder
(_build_skw: W waves split K of one TM x TN tile), whose TM takes 16..96, at N=38720 K=6144 (B 476 MB, E19's weight, past the
256 MB MALL) and across the wide/narrow boundary.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as c

META = {"order": "gemm__small_m__03_3_grid_size_at_small_m", "page": "gemm/small_m.md", "statements": [124]}


def run():
    points = []

    def race(n, k, m, a, b, claim, control=False):
        (la, ca), (lb, cb) = a, b
        arms = {la: (ca, None), lb: (cb, None)}
        if control:
            arms[la + " (again)"] = (ca, None)
        t = c.race(n, k, m, arms)
        place = {"op": "gemm", "n": n, "k": k, "m": m}
        points.append(kb.point(place, t[la], t[lb], labels=(la, lb), claim=claim, line=124))
        if control:
            points.append(kb.point(place, t[la], t[la + " (again)"], labels=(la, la + " (again)"), control=True,
                                   line=124))

    N, K = 38720, 6144
    race(N, K, 24, ("1 M-block of 32 rows, 16-col tiles", (4, 16, 4, 32, None, 1)),
         ("2 M-blocks of 16 rows, 16-col tiles", (4, 16, 4, 16, None, 1)), "a", control=True)
    race(N, K, 48, ("1 M-block of 48 rows, 16-col tiles", (4, 16, 4, 48, None, 1)),
         ("3 M-blocks of 16 rows, 16-col tiles", (4, 16, 4, 16, None, 1)), "a")
    race(N, K, 64, ("1 M-block of 64 rows, 16-col tiles", (4, 16, 4, 64, None, 1)),
         ("2 M-blocks of 32 rows, 16-col tiles", (4, 16, 4, 32, None, 1)), "a")
    race(N, K, 96, ("1 M-block of 96 rows, 16-col tiles", (4, 16, 2, 96, None, 1)),
         ("2 M-blocks of 48 rows, 16-col tiles", (4, 16, 2, 48, None, 1)), None)
    # a mid N and a narrow N
    race(7168, 4096, 32, ("1 M-block of 32 rows, 16-col tiles", (4, 16, 4, 32, None, 1)),
         ("2 M-blocks of 16 rows, 16-col tiles", (4, 16, 4, 16, None, 1)), None)
    race(1024, 7168, 24, ("1 M-block of 32 rows, 4-col tiles, 256 WGs", (4, 4, 4, 32, None, 1)),
         ("2 M-blocks of 16 rows, 8-col tiles, 256 WGs", (4, 8, 6, 16, None, 1)), None)
    return {"points": points, "finding": "see verdict lines: one M-block of align_up(M,16) rows against several"}
