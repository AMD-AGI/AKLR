"""A's DMA before B's (gemm/small_m.md §6, order gemm__small_m__06_6_memory_side_knobs):

line 341  "Race issuing each stage's A DMA before its B DMA. (E79) On one `nt`-B kernel (N=3584, K=7168, L2 flushed per
           call) it gained up to 3.4% at M=98 and lost about 0.1% at M 7 and 14; (E143) that kernel's final version
           moved by under 0.5% either way, and at N=2048, K=7168 B first was 0.4-0.5% faster at M 70 and 98. On a
           second kernel it was within 0.1%; on a third ... neutral to 1% slower at M 12-96 ..."

Arms: the delivered N=3584, K=7168 kernel (each stage's emitters A first, then B) and the same with B's first.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c

META = {"order": "gemm__small_m__06_6_memory_side_knobs", "page": "gemm/small_m.md", "statements": [341]}


def run():
    pts = []
    t = c.task(3584, 7168, [7, 14, 56, 98])
    af = ("LDS-DMA ring, each stage A DMA then B (nt)", c.delivered("gemm_n3584_k7168/f3de6a469554a6d5.json"))
    bf = ("same, B DMA then A", c.variant("k7168_b_first"))
    for m, claim in ((7, "tie"), (14, "tie"), (56, "tie"), (98, "tie")):
        c.race(pts, t, m, {"op": "gemm", "n": 3584, "k": 7168, "m": m}, af, bf, claim=claim, original=True, line=341)
    c.control(pts, t, 98, {"op": "gemm", "n": 3584, "k": 7168, "m": 98}, af, line=341)
    return {"points": pts, "finding": "see the per-place lines"}
