"""K-start forms on a long-K stream and with A re-read, other start keys, strip order (gemm/small_m.md §6, order
gemm__small_m__06_6_memory_side_knobs):

line 350  "(E87, E108) On one-M-block `nt` streams at K=7168 and K=16384, removing the configured stagger increased time
           by 10.5-12% at M ~ 112 on one kernel and by 4-13% across M1-128 on another (split-K 1 up to M16) ... At M128
           the R16 form does not give every workgroup a distinct start, and R1 was slower: race R per M."
line 387  "The stagger is for B; an A that every block of an XCD re-reads wants the opposite. ... (E109) At M=128 (A 4 MiB)
           per-block starts cost 41% against XCD-uniform ones ...; at M=64 (A 2 MiB) per-block starts still won."
line 378  "Other keys: (E132) at N=512, K=4096, m=64 (four M-blocks per N tile), starting the odd M-blocks half-way
           through their K windows read 4.94 us against 5.07-5.09 for none"
line 407  "(E129) On a strip kernel at N=6144, K=4096, one contiguous slice per XCD lost alone (m=8 10.21 against 9.87 us)
           and paid with the K-start groups numbered by the same XCD-major index (m=8 9.63, m=1 8.74 against 8.94)"
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c

META = {"order": "gemm__small_m__06_6_memory_side_knobs", "page": "gemm/small_m.md", "statements": [350, 378, 387, 407]}


def run():
    pts = []
    # N=6144, K=16384 (E108, E109's kernel): skinny m <= 16 stagger 1; split-K rows stagger 1 (m 32, 64), 3 (m 128)
    t = c.task(6144, 16384, [1, 16, 64, 128])
    dl = c.delivered("gemm_n6144_k16384/bcdd859c59f09017.json")
    s0 = ("all blocks start at k-block 0", c.variant("k16384_stagger0"))
    s16 = ("start (bid*16) mod loops", c.variant("k16384_stagger16"))
    for m, r in ((1, 1), (16, 1), (64, 1), (128, 3)):
        place = {"op": "gemm", "n": 6144, "k": 16384, "m": m}
        c.race(pts, t, m, place, (f"start (bid*{r}) mod loops, per block", dl), s0, claim="a", original=True,
               line=350)
        if m >= 64:
            # E109: R=1 beat R=16 at m=64 (A 2 MiB); R=16 beat per-block R=1/3/5 by 41% at m=128 (A 4 MiB)
            c.race(pts, t, m, place, (f"start (bid*{r}) mod loops, per block", dl), s16,
                   claim="a" if m == 64 else "b", original=True, line=387)
    c.control(pts, t, 16, {"op": "gemm", "n": 6144, "k": 16384, "m": 16}, ("start (bid*1) mod loops", dl), line=350)
    # N=512, K=4096 packed kernel (E132): odd M-blocks start half-way through their K windows
    t = c.task(512, 4096, [16, 64])
    dl = c.delivered("gemm_n512_k4096/2b317e922d5da7e6.json")
    nr = c.variant("n512_no_rot")
    for m in (16, 64):
        c.race(pts, t, m, {"op": "gemm", "n": 512, "k": 4096, "m": m},
               ("odd M-blocks start half-way through K", dl), ("every M-block starts at its K window 0", nr),
               claim="a", original=(m == 64), line=378)
    # N=6144, K=4096 strip kernel (E129): strips numbered XCD-major (one slab per XCD, K groups on it) vs plain order
    t = c.task(6144, 4096, [1, 8])
    dl = c.delivered("gemm_n6144_k4096/c735728bd507cf29.json")
    po = c.variant("k4096_plain_order")
    for m in (1, 8):
        c.race(pts, t, m, {"op": "gemm", "n": 6144, "k": 4096, "m": m},
               ("strips XCD-major, K-start groups on that index", dl),
               ("strips in dispatch order, K-start groups on that index", po), claim="a", original=True, line=407)
    return {"points": pts, "finding": "see the per-place lines"}
