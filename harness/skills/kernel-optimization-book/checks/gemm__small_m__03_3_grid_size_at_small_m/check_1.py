"""gemm/small_m.md §3 "Grid size at small M":
line 116: "Count workgroups against the 256-CU dispatch round before anything else. (E23) Padding one grid from 246
to 264 workgroups (empty blocks exit at once) made that kernel 50% slower: at an estimated one workgroup per CU, one
round became two. That does not make exactly 256 an optimum: (E24) ..."
line 122: "'Fewer tiles than CUs' is necessary for starvation, not sufficient. A cold, read-once B stream can be
HBM-bound with ~200 blocks; then more blocks do not pay."

Arms: the delivered n1024_k7168 builder (_build_skw, LDS ring, 4 waves split K) with a PAD knob: 'row' lays the real
workgroups out in rows of XR with XP empty workgroups after each (as a 2D grid padded in x, E23's layout), 'tail'
puts the empty ones after the last real one. Empty workgroups execute s_endpgm before any load.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as c

META = {"order": "gemm__small_m__03_3_grid_size_at_small_m", "page": "gemm/small_m.md", "statements": [116, 122]}


def run():
    points = []

    def pl(n, k, m, **extra):
        return {"op": "gemm", "n": n, "k": k, "m": m, **extra}

    # line 116: padding with empty workgroups past one round, at two occupancies (R=6: 72 KiB LDS, 2 WGs fit a CU;
    # R=8: 96 KiB, 1 WG a CU)
    base6, base8 = (4, 4, 6), (4, 4, 8)
    t = c.race(1024, 7168, 8, {
        "256 WGs, 4-col tiles, R=6": (base6, None),
        "256 WGs, 4-col tiles, R=6 (again)": (base6, None),
        "256 real + 8 empty interleaved (rows of 32+1), R=6": (base6, ("row", 32, 1)),
        "256 real + 8 empty at the tail, R=6": (base6, ("tail", 8)),
        "256 WGs, 4-col tiles, R=8": (base8, None),
        "256 real + 8 empty interleaved (rows of 32+1), R=8": (base8, ("row", 32, 1)),
    })
    a = "256 WGs, 4-col tiles, R=6"
    points.append(kb.point(pl(1024, 7168, 8, grid="256 vs 256"), t[a], t[a + " (again)"], labels=(a, a + " (again)"),
                           control=True, line=116))
    for b, extra in (("256 real + 8 empty interleaved (rows of 32+1), R=6", "pad interleaved, 2 WG/CU fit"),
                     ("256 real + 8 empty at the tail, R=6", "pad tail, 2 WG/CU fit")):
        points.append(kb.point(pl(1024, 7168, 8, grid="256 vs 264", pad=extra), t[a], t[b], labels=(a, b), claim="a",
                               line=116))
    a8 = "256 WGs, 4-col tiles, R=8"
    b8 = "256 real + 8 empty interleaved (rows of 32+1), R=8"
    points.append(kb.point(pl(1024, 7168, 8, grid="256 vs 264", pad="pad interleaved, 1 WG/CU fit"), t[a8], t[b8],
                           labels=(a8, b8), claim="a", line=116))
    points.append(kb.point(pl(1024, 7168, 8, grid="256, R=6 vs R=8"), t[a], t[a8], labels=(a, a8), line=116))

    # below one round: 128 -> 136 launched
    t = c.race(1024, 7168, 8, {"128 WGs, 8-col tiles, R=6": ((4, 8, 6), None),
                                "128 real + 8 empty interleaved (rows of 16+1), R=6": ((4, 8, 6), ("row", 16, 1))})
    points.append(kb.point(pl(1024, 7168, 8, grid="128 vs 136", pad="pad interleaved, 2 WG/CU fit"),
                           *t.values(), labels=tuple(t), claim="tie", line=116))
    # short K
    t = c.race(1024, 2048, 8, {"256 WGs, 4-col tiles, R=6": (base6, None),
                                "256 real + 8 empty interleaved (rows of 32+1), R=6": (base6, ("row", 32, 1))})
    points.append(kb.point(pl(1024, 2048, 8, grid="256 vs 264", pad="pad interleaved, 2 WG/CU fit"),
                           *t.values(), labels=tuple(t), claim="a", line=116))
    # two rounds: 512 -> 528
    t = c.race(2048, 7168, 8, {"512 WGs, 4-col tiles, R=6": (base6, None),
                                "512 real + 16 empty interleaved (rows of 32+1), R=6": (base6, ("row", 32, 1))})
    points.append(kb.point(pl(2048, 7168, 8, grid="512 vs 528", pad="pad interleaved, 2 WG/CU fit"),
                           *t.values(), labels=tuple(t), claim="a", line=116))

    # real work across the round: 264 real workgroups (N=1056, 4-col tiles) against 132 (8-col tiles), beside the
    # same pair at N=1024 (256 against 128); R=8 holds one workgroup a CU, R=6 lets two fit
    for n in (1024, 1056):
        for r in (8, 6):
            g4, g8 = n // 4, n // 8
            la, lb = f"{g4} WGs, 4-col tiles, R={r}", f"{g8} WGs, 8-col tiles, R={r}"
            t = c.race(n, 7168, 8, {la: ((4, 4, r), None), lb: ((4, 8, r), None)})
            points.append(kb.point(pl(n, 7168, 8, grid=f"{g4} vs {g8}", occupancy="1 WG/CU" if r == 8 else "2 WG/CU fit"),
                                   t[la], t[lb], labels=(la, lb), claim="a" if g4 <= 256 else "b", line=116))

    # line 122: a cold read-once stream (B 47.7 MB) at 208 workgroups against 416 and 832
    t = c.race(3328, 7168, 16, {"208 WGs, 16-col tiles": ((4, 16, 6, 16, None, 1), None),
                                 "416 WGs, 8-col tiles": ((4, 8, 6, 16, None, 1), None),
                                 "832 WGs, 4-col tiles": ((4, 4, 6, 16, None, 1), None)})
    a = "208 WGs, 16-col tiles"
    for b in ("416 WGs, 8-col tiles", "832 WGs, 4-col tiles"):
        points.append(kb.point(pl(3328, 7168, 16, B_MB=47.7), t[a], t[b], labels=(a, b), claim="a", line=122))
    # contrast, a 14.7 MB B: 64 workgroups against 256
    t = c.race(1024, 7168, 16, {"64 WGs, 16-col tiles": ((4, 16, 6, 16, None, 1), None),
                                 "256 WGs, 4-col tiles": ((4, 4, 6, 16, None, 1), None)})
    points.append(kb.point(pl(1024, 7168, 16, B_MB=14.7), *t.values(), labels=tuple(t), line=122))
    return {"points": points,
            "finding": "see verdict lines: cost of empty-workgroup padding past 256 by occupancy, and block count on a cold stream"}
