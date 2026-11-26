"""Statements 1 and 2 of the candidate text 'Structure at N 3072 x K 1024, m 512-16384' (gemm/mainloop.md, not on
the page), the K boundary: check_1 found p3B's eight-wave row faster than p3A at m 4096, K 4096 and p3A faster at
K 512, 1024 and 8192. Here: p3A against p3B with each one's per-m table at K 2048 and 4096 for m 2048, 8192,
16384 (N 3072): where along K and m the eight-wave half-tile ping-pong catches up with the four-wave one-tile
builder.

p3A's m 8192 and 16384 knob sets carry NPF 2 (each workgroup's last steps probe the next round's first K blocks):
at K 2048 that variant's output is wrong (SNR 28.6 dB against the baseline, found by this check's first run), so at
m 8192 and 16384 p3A runs here with NPF 0 (its output checked like every arm's)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

META = {"order": "structure__gemm_large_m_n3072_k1024", "page": "gemm/mainloop.md", "statements": [1, 2]}
LA = "p3A four-wave one-tile builder"
LB = "p3B aiter eight-wave half-tile ping-pong"


def run():
    points = []
    for m, k in ((2048, 2048), (2048, 4096), (4096, 2048), (8192, 2048), (8192, 4096), (16384, 4096)):
        cfg = dict(c.A_CFG[m], NPF=0) if c.A_CFG[m].get("NPF") else c.A_CFG[m]
        arms = {LA: c.a_run(cfg), LB: c.b_run(c.B_ROW[m])}
        place = {"op": "gemm", "n": 3072, "k": k, "m": m, "tile_A": "%dx%d" % (c.A_CFG[m]["BM"], c.A_CFG[m]["BN"]),
                 "tile_B": "%dx%d" % c.B_ROW[m][:2], "A_npf": cfg.get("NPF", 0)}
        c.compare(points, place, arms, labels=(LA, LB), claim="a", line=1)
    ctl = c.b_run(c.B_ROW[8192])
    c.compare(points, {"op": "gemm", "n": 3072, "k": 2048, "m": 8192}, {LB: ctl, LB + " (again)": ctl},
              labels=(LB, LB + " (again)"), claim=None, line=1, control=True)
    return {"points": points, "finding": "p3A against p3B at K 2048-4096 for m 2048-16384"}
