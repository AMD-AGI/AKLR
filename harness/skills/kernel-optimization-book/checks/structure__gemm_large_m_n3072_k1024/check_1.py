"""Statement 1 of the candidate text 'Structure at N 3072 x K 1024, m 512-16384' (gemm/mainloop.md, not on the
page): "On N 3072 x K 1024 one builder with four waves and one tile a workgroup at every m (/shared/ab_kernels/p3A;
rings 4/3/3 deep at m <= 2048, a three-stage A ring above, K-start rotation) is faster than aiter's two kernels
(/shared/ab_kernels/p3B: a four-wave multi-stage full tile at m <= 1024, an eight-wave two-stage half-tile ping-pong
above, persistent at m 8192, 16384): by 9-20% at m <= 2048 and 4% above (lane readings)." No evidence ids.

Arms: p3A and p3B, each with its own per-m configuration, at the six m of the task (the original places) and, with
the same per-m configuration, at K 512, 4096, 8192 (K steps per tile 8 / 64 / 128 instead of 16) and at N 6144
(two rounds of 256 tiles at m 2048)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

META = {"order": "structure__gemm_large_m_n3072_k1024", "page": "gemm/mainloop.md", "statements": [1]}
LA = "p3A: four-wave one-tile builder, LDS ring, K-start rotation"
LB = "p3B: aiter four-wave full tile (m<=1024) / eight-wave half-tile ping-pong (m>=2048)"


def run():
    points = []
    places = [(3072, 1024, m, True) for m in (512, 1024, 2048, 4096, 8192, 16384)]
    places += [(3072, 4096, 1024, False), (3072, 512, 4096, False), (3072, 4096, 4096, False),
               (3072, 8192, 4096, False), (6144, 1024, 2048, False)]
    for n, k, m, original in places:
        arms = {LA: c.a_run(c.A_CFG[m]), LB: c.b_run(c.B_ROW[m])}
        place = {"op": "gemm", "n": n, "k": k, "m": m, "tile_A": "%dx%d" % (c.A_CFG[m]["BM"], c.A_CFG[m]["BN"]),
                 "tile_B": "%dx%d" % c.B_ROW[m][:2]}
        c.compare(points, place, arms, labels=(LA, LB), claim="a", line=1, original=original)
    ctl = c.a_run(c.A_CFG[1024])
    c.compare(points, {"op": "gemm", "n": 3072, "k": 1024, "m": 1024}, {LA: ctl, LA + " (again)": ctl},
              labels=(LA, LA + " (again)"), claim=None, line=1, control=True)
    return {"points": points,
            "finding": "p3A against p3B with each one's per-m table, at the task's six m and at K 512-8192, N 6144"}
