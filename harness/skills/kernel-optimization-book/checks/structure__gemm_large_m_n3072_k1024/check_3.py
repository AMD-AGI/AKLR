"""Statement 3 of the candidate text 'Structure at N 3072 x K 1024, m 512-16384' (gemm/mainloop.md, not on the
page): "The tiles per m (64x96, 128x96, 128x192, 256x192, 256x192, 256x256 for m 512 ... 16384) are the fastest of
their neighbours for both loops." No evidence ids.

Each builder (p3A's four-wave one-tile builder; p3B, aiter's builder) at m 512, 1024, 4096, 16384 (N 3072, K 1024)
with its table tile against the neighbouring tiles of its own table, each neighbour with the knobs its builder
uses for that tile (the row of the m the tile belongs to)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

META = {"order": "structure__gemm_large_m_n3072_k1024", "page": "gemm/mainloop.md", "statements": [3]}


def tile_a(m):
    return "p3A four-wave %dx%d (knobs of m=%d)" % (c.A_CFG[m]["BM"], c.A_CFG[m]["BN"], m)


def tile_b(m):
    row = c.B_ROW[m]
    loop = "eight-wave half-tile" if row[7] else "four-wave full-tile"
    return "p3B aiter %s %dx%d (row of m=%d)" % (loop, row[0], row[1], m)


# m -> the m whose tile is a neighbour of this m's tile
NEIGHBOURS = {512: [1024], 1024: [512, 2048], 4096: [16384, 2048], 16384: [8192]}


def run():
    points = []
    for m, others in NEIGHBOURS.items():
        place = {"op": "gemm", "n": 3072, "k": 1024, "m": m, "loop": "p3A four-wave"}
        arms = {tile_a(m): c.a_run(c.A_CFG[m])}
        arms.update({tile_a(o): c.a_run(c.A_CFG[o]) for o in others})
        c.race(points, place, tile_a(m), arms, line=3)
        place = {"op": "gemm", "n": 3072, "k": 1024, "m": m, "loop": "p3B aiter"}
        arms = {tile_b(m): c.b_run(c.B_ROW[m])}
        arms.update({tile_b(o): c.b_run(c.B_ROW[o]) for o in others})
        c.race(points, place, tile_b(m), arms, line=3)
    ctl = c.b_run(c.B_ROW[4096])
    c.compare(points, {"op": "gemm", "n": 3072, "k": 1024, "m": 4096}, {"p3B 256x192": ctl, "p3B 256x192 (again)": ctl},
              labels=("p3B 256x192", "p3B 256x192 (again)"), claim=None, line=3, control=True)
    return {"points": points, "finding": "each builder's table tile against its neighbours at m 512, 1024, 4096, 16384"}
