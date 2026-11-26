"""Kernarg preload and XCD order (gemm/small_m.md §6, order gemm__small_m__06_6_memory_side_knobs):

line 418  "(E100, E101, E102) Kernel time -0.5 to -1.0% per shape, ~3% on every shape of a 6-10 us kernel; the decode
           step got about 0.45% faster."   (E101: N 7168 x K 1792, +3.41% mean, all 11 cases positive)
line 420  "It was not faster on every kernel: time it per kernel and per M bucket. (E138) At N=1024, K=7168 it paid
           +2.68% with only A's pointer preloaded; at N=2048, K=2048 it paid on the multi-row-tile kernels (m=64
           5.44 -> 5.18 us, m=128 6.51 -> 6.26), was slower at m=16 (4.37 -> 4.40) ..."
line 405  "(E97, E98, E99) On a read-once B with no reuse between tiles (N=163840, K=256), runs of 8 adjacent tiles per
           XCD beat plain order by 0.6-4.6%; one contiguous slice per XCD, or runs of 80+, lost 2-13% against runs
           of 8."

Arm a is the arm the statement says is faster.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c

META = {"order": "gemm__small_m__06_6_memory_side_knobs", "page": "gemm/small_m.md", "statements": [405, 418, 420]}


def run():
    pts = []
    # N=7168, K=1792 (E101's kernel): preload 6 dwords against none
    t = c.task(7168, 1792, [7, 35, 98])
    pre = ("kernarg preload 6 dwords", c.delivered("gemm_n7168_k1792/7d7726114b81911d.json"))
    nop = ("no kernarg preload", c.variant("k1792_no_preload"))
    for m in (7, 35, 98):
        c.race(pts, t, m, {"op": "gemm", "n": 7168, "k": 1792, "m": m}, pre, nop, claim="a", original=True, line=418)
    c.control(pts, t, 7, {"op": "gemm", "n": 7168, "k": 1792, "m": 7}, pre, line=418)
    # N=1024, K=7168 (E138): preload (A's pointer lands) against none
    t = c.task(1024, 7168, [16, 64])
    pre = ("kernarg preload, A pointer", c.delivered("gemm_n1024_k7168/339a1e8f35d37e20.json"))
    nop = ("no kernarg preload", c.variant("n1024_no_preload"))
    for m in (16, 64):
        c.race(pts, t, m, {"op": "gemm", "n": 1024, "k": 7168, "m": m}, pre, nop, claim="a", original=True, line=420)
    # N=6144, K=4096 strip kernel: 3 pointers preloaded against none (not in the evidence)
    t = c.task(6144, 4096, [1, 128])
    pre = ("kernarg preload 3 pointers", c.delivered("gemm_n6144_k4096/c735728bd507cf29.json"))
    nop = ("no kernarg preload", c.variant("k4096_no_preload"))
    for m in (1, 128):
        c.race(pts, t, m, {"op": "gemm", "n": 6144, "k": 4096, "m": m}, pre, nop, claim=None, line=420)
    # N=2048, K=2048 (E138): the delivered kernel preloads only multi-row-tile kernels (m 64, 128); flipped here
    t = c.task(2048, 2048, [4, 16, 64, 128])
    dl = c.delivered("gemm_n2048_k2048/340a6d0c546989bc.json")
    fl = c.variant("n2048_preload_flip")
    for m in (4, 16):
        c.race(pts, t, m, {"op": "gemm", "n": 2048, "k": 2048, "m": m}, ("no kernarg preload", dl),
               ("kernarg preload 16", fl), claim="a" if m == 16 else None, original=(m == 16), line=420)
    for m in (64, 128):
        c.race(pts, t, m, {"op": "gemm", "n": 2048, "k": 2048, "m": m}, ("kernarg preload 16", dl),
               ("no kernarg preload", fl), claim="a", original=True, line=420)
    # N=163840, K=256 (E97-E99): runs of 8 adjacent column tiles per XCD against plain order and runs of 80
    t = c.task(163840, 256, [1, 8, 14])
    g8 = ("runs of 8 adjacent tiles per XCD", c.delivered("gemm_n163840_k256/23e2302f084044da.json"))
    g1 = ("plain order, tiles 8 apart per XCD", c.variant("k256_xcd_runs1"))
    g80 = ("runs of 80 adjacent tiles per XCD", c.variant("k256_xcd_runs80"))
    for m in (1, 8, 14):
        place = {"op": "gemm", "n": 163840, "k": 256, "m": m}
        c.race(pts, t, m, place, g8, g1, claim="a", original=True, line=405)
        if m != 14:
            c.race(pts, t, m, place, g8, g80, claim="a", original=True, line=405)
    return {"points": pts, "finding": "see the per-place lines"}
