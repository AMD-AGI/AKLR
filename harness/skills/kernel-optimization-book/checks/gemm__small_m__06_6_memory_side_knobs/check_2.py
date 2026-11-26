"""K-start forms (gemm/small_m.md §6, order gemm__small_m__06_6_memory_side_knobs):

line 344  "Race three K-start forms: none, per block, and grouped. ... On one kernel (N=6144, K=4096) evenly spaced
           starts beat closer ones at m=1 and 4 but not at m=8 (E129)"
line 350  "The tested stagger configurations won on: ... (E127) At N=1024, K=7168, m 16-64 (28 K-lines per wave, R=1):
           m=16 6.54 -> 6.12 us, m=32 8.17 -> 7.38, m=64 9.91 -> 8.58"
line 358  "Per block lost on: ... (E128) the narrow-tile kernels at N 4096-6144, K 2048-6144, where it was timed against a
           grouped start: it lost or tied. At N=6144, K=4096 ... 10.93 against 9.01 us at m=1 and 11.21 against 9.58 at
           m=16 for starts grouped by 32 blocks ... At N=6144, K=6144 it beat none (13.23 against 14.41 us at m=1) and
           lost to `bid >> 3` by 0.9-2.7% at m=1, 4, 16 and 32 ..., tying at m=2 and 8"
line 367  "Grouped starts kept: (E129) at N=6144, K=4096 grouped starts (G 8-32) paid +6.15% on all 8 cases (m=128
           +12.4%) ... (E130) at N=6144, K=6144 `(bid >> 3) mod k_loops` at m <= 32"
line 380  "Fewer distinct starts: ... (E127) at N=1024 a grouped R of 7 over 28 lines (4 starts) lost to per block
           (m=16 6.63 against 6.12 us)."
line 383  "At m <= 8 it did not pay on two kernels: (E127, E131) at N=1024, K=7168 no rotation beat the best
           unrotated kernel at m=4 and 8"

Arms are the delivered kernels and one-knob variants of them (make_variants.py).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c

META = {"order": "gemm__small_m__06_6_memory_side_knobs", "page": "gemm/small_m.md",
        "statements": [344, 350, 358, 367, 380, 383]}


def run():
    pts = []
    # N=6144, K=6144 strip kernel (m <= 32) and split-K 4 (m=128): delivered start (bid >> 3) mod k_loops
    t = c.task(6144, 6144, [1, 4, 32, 128])
    grp = ("start (bid>>3) mod k_loops, one per dispatch round", c.delivered("gemm_n6144_k6144/feac6650c272c5eb.json"))
    none = ("all blocks start at k-tile 0", c.variant("k6144_kstart_none"))
    blk = ("start bid mod k_loops, per block", c.variant("k6144_kstart_block"))
    for m in (1, 4, 32, 128):
        place = {"op": "gemm", "n": 6144, "k": 6144, "m": m}
        c.race(pts, t, m, place, grp, none, claim="a", original=(m <= 32), line=367)
        if m < 128:
            c.race(pts, t, m, place, grp, blk, claim="a", original=True, line=358)
    c.control(pts, t, 4, {"op": "gemm", "n": 6144, "k": 6144, "m": 4}, grp, line=344)
    # N=6144, K=4096 XCD-major strip kernel: delivered grouped start ((t >> log2 G) * R) mod loops, G 8-64
    t = c.task(6144, 4096, [1, 8, 16, 128])
    grp = ("start ((strip>>log2 G)*R) mod loops, grouped", c.delivered("gemm_n6144_k4096/c735728bd507cf29.json"))
    none = ("all strips start at k-tile 0", c.variant("k4096_kstart_none"))
    blk = ("start strip mod loops, per block", c.variant("k4096_kstart_block"))
    for m in (1, 8, 128):
        c.race(pts, t, m, {"op": "gemm", "n": 6144, "k": 4096, "m": m}, grp, none, claim="a", original=True,
               line=367)
    for m in (1, 16):
        c.race(pts, t, m, {"op": "gemm", "n": 6144, "k": 4096, "m": m}, grp, blk, claim="a", original=True,
               line=358)
    # N=1024, K=7168 per-wave LDS ring (28 K-lines per wave): delivered R=1 per block at m 16-64, none at m 4, 8
    t = c.task(1024, 7168, [4, 8, 16, 32, 64])
    dl = c.delivered("gemm_n1024_k7168/339a1e8f35d37e20.json")
    flip = c.variant("n1024_rot_flip")
    for m in (16, 32, 64):
        c.race(pts, t, m, {"op": "gemm", "n": 1024, "k": 7168, "m": m},
               ("K-line start pid*1 mod 28, per block", dl), ("all blocks start at line 0", flip), claim="a",
               original=True, line=350)
    for m in (4, 8):
        c.race(pts, t, m, {"op": "gemm", "n": 1024, "k": 7168, "m": m},
               ("all blocks start at line 0", dl), ("K-line start pid*1 mod 28, per block", flip), claim="a",
               original=True, line=383)
    c.race(pts, t, 16, {"op": "gemm", "n": 1024, "k": 7168, "m": 16},
           ("K-line start pid*1 mod 28, per block", dl),
           ("K-line start ((pid//8)*7) mod 28, 4 starts", c.variant("n1024_rot_g8r7")), claim="a", original=True,
           line=380)
    return {"points": pts, "finding": "see the per-place lines"}
