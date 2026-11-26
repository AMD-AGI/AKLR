"""A and C cache policy, and L2-prefetch workgroups (gemm/small_m.md §6, order gemm__small_m__06_6_memory_side_knobs):

line 334  "A wants to stay cached: `nt` on A cost 4.5% (E77), 2.9% at m=32 (N=6144, K=4096) and 40% at m=64 (N=512,
           K=4096) (E136). At N=64 ... `nt` on A alone read 4.19 against 4.26 us at m=128 ... it was not kept (E137)."
line 338  "For C it depends on whether C stays in cache: on two skinny kernels (N=7168), `nt` on the C store cost
           0.5-4.3% at M 32-98 when every call rewrote the same C, saved 3.5-4.5% at M 96-112 with a fresh C each
           call, and tied at M 8-16 (E78, E143)"
line 332  "It couples with `block_k`: the same switch took one row from 98 to 159 us at one `block_k` and another from
           153 to 83 us at a different `block_k` (E76)."   Read here as: B sc0 nt against sc0 on the N=6144, K=6144
           strip kernel at m=4 and 8 with K blocks of 256 (delivered), 512 and 1024 (128 does not build: one 32-deep K step per wave needs 256).
line 393  "When the grid leaves CUs idle, give them workgroups that load later K-tiles of B into L2 (cached, not `nt`).
           (E89, E90, E143) On one kernel (N=7168, K=1792) with B cold, dropping them cost 8-13% at M 56-98, and at
           M 7-14 every start tried (50-93% through K) lost"

The ruler flushes the cache before every call: B and C are cold (C is the same tensor every call, but not resident).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c

META = {"order": "gemm__small_m__06_6_memory_side_knobs", "page": "gemm/small_m.md", "statements": [332, 334, 338, 393]}


def run():
    pts = []
    # nt on A: N=6144, K=4096 strip kernel (E136 m=32)
    t = c.task(6144, 4096, [1, 32, 128])
    dl = ("strip LDS-DMA ring, A sc0", c.delivered("gemm_n6144_k4096/c735728bd507cf29.json"))
    ant = ("same, A sc0 nt", c.variant("k4096_a_nt"))
    for m in (1, 32, 128):
        c.race(pts, t, m, {"op": "gemm", "n": 6144, "k": 4096, "m": m}, dl, ant, claim="a", original=(m == 32),
               line=334)
    c.control(pts, t, 32, {"op": "gemm", "n": 6144, "k": 4096, "m": 32}, dl, line=334)
    # N=7168, K=1792 band kernel (E143's K=1792 kernel)
    t = c.task(7168, 1792, [8, 14, 32, 64, 98])
    dl = c.delivered("gemm_n7168_k1792/7d7726114b81911d.json")
    cnt = c.variant("k1792_c_nt")
    for m, claim in ((8, "tie"), (32, None), (98, "a")):
        c.race(pts, t, m, {"op": "gemm", "n": 7168, "k": 1792, "m": m, "c": "same tensor, flushed"},
               ("band kernel, C store nt", cnt), ("same, C store no bits", dl), claim=claim, original=True, line=338)
    pf = c.variant("k1792_pf_flip")
    for m in (64, 98):
        c.race(pts, t, m, {"op": "gemm", "n": 7168, "k": 1792, "m": m, "b": "cold"},
               ("band kernel + idle-CU workgroups prefetching later B tiles to L2", dl), ("same, no prefetch", pf),
               claim="a", original=True, line=393)
    c.race(pts, t, 14, {"op": "gemm", "n": 7168, "k": 1792, "m": 14, "b": "cold"},
           ("band kernel, no prefetch", dl), ("same + 32 workgroups prefetching from tile 7 of 14", pf),
           claim="a", original=True, line=393)
    # nt on B against block_k: N=6144, K=6144 strip kernel at m=4, 8 (delivered BLOCK_K 256, 10 stages)
    t = c.task(6144, 6144, [4, 8])
    arms = {256: (c.delivered("gemm_n6144_k6144/feac6650c272c5eb.json"), c.variant("k6144_b_sc0"))}
    for bk in (512, 1024):
        arms[bk] = (c.variant(f"k6144_bk{bk}_b_nt"), c.variant(f"k6144_bk{bk}_b_sc0"))
    for m in (4, 8):
        for bk, (nt, sc0) in arms.items():
            c.race(pts, t, m, {"op": "gemm", "n": 6144, "k": 6144, "m": m, "block_k": bk},
                   (f"strip ring, K block {bk}, B sc0 nt", nt), (f"strip ring, K block {bk}, B sc0", sc0),
                   claim=None, line=332)
    return {"points": pts, "finding": "see the per-place lines"}
