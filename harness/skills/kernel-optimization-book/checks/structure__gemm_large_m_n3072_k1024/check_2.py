"""Statement 2 of the candidate text 'Structure at N 3072 x K 1024, m 512-16384' (gemm/mainloop.md, not on the
page): "The eight-wave loop loses to the four-wave loop on this shape at every m from 512 to 16384: where in N, K
and m the eight-wave loop wins instead (the page's section 1 says to race them)." No evidence ids.

The loop alone, in one builder (aiter's FlyDSL GEMM, the p3B copy): the same tile run as a four-wave multi-stage
full tile (as many stages as LDS holds: 4 at 128x192, 2 at 256x192 and 256x256) and as an eight-wave two-stage
half-tile ping-pong (p3B's own rows), at m 1024 ... 16384 (N 3072, K 1024) and at m 4096 with K 512 and 4096.
The four-wave design of p3A against p3B's eight-wave rows is check_1 (same places)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

META = {"order": "structure__gemm_large_m_n3072_k1024", "page": "gemm/mainloop.md", "statements": [2]}

# (m, k, four-wave row, eight-wave row): same tile, same group, the four-wave row with c_store nt and ft_sched 7
FOUR_128x192 = (128, 192, 64, 4, 2, 2, 8, False, False, 0, 2, 7)
FOUR_256x192 = (256, 192, 64, 2, 2, 2, 8, False, False, 0, 2, 7)
FOUR_256x256 = (256, 256, 64, 2, 2, 2, 2, False, False, 0, 2, 7)
PLACES = [
    (1024, 1024, FOUR_128x192, c.B_ROW[2048]),
    (2048, 1024, FOUR_128x192, c.B_ROW[2048]),
    (4096, 1024, FOUR_256x192, c.B_ROW[4096]),
    (16384, 1024, FOUR_256x256, c.B_ROW[16384]),
    (4096, 512, FOUR_256x192, c.B_ROW[4096]),
    (4096, 4096, FOUR_256x192, c.B_ROW[4096]),
]


def run():
    points = []
    for m, k, four, eight in PLACES:
        l4 = "aiter four-wave full tile, %d stages" % four[3]
        l8 = "aiter eight-wave half-tile ping-pong, 2 stages" + (", persistent" if eight[9] else "")
        place = {"op": "gemm", "n": 3072, "k": k, "m": m, "tile": "%dx%d" % four[:2]}
        c.compare(points, place, {l4: c.b_run(four), l8: c.b_run(eight)}, labels=(l4, l8), claim="a", line=2,
                  original=(k == 1024))
    ctl = c.b_run(FOUR_128x192)
    c.compare(points, {"op": "gemm", "n": 3072, "k": 1024, "m": 2048}, {"four": ctl, "four (again)": ctl},
              labels=("four", "four (again)"), claim=None, line=2, control=True)
    return {"points": points, "finding": "aiter's builder, same tile, four-wave full tile against eight-wave half tile"}
