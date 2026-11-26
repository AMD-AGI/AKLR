"""B's cache policy with B cold against B reused (gemm/small_m.md §6, line 320, evidence E146):

line 320  "B's cache policy must be raced per configuration, timed with B as cold or as reused as in deployment. (E146)
           On two LDS-DMA skinny kernels (B 2-128 MiB), `nt` was within 0.2% of the best policy at every point with B
           read cold each call, and cost up to 23% with the same B re-read back to back."
E146's kernels are the N 3584 x K 7168 kernel and the N 6144 x K 1536 kernel; both are delivered here.

Two rulers. Cold: kbcheck's reading (cache flushed before the call). Reused: one reading is 20 back-to-back calls on
the same tensors inside one graph reading (kbcheck flushes once, before the first), divided by 20, so 19 of the 20
calls find whatever of B the previous call left in L2/MALL; it is E146's "graph of 20 calls on the same B".
Arm a is the kernel with `nt` on B, arm b the same kernel without it.

line 344  "... On one kernel (N=6144, K=4096) evenly spaced starts beat closer ones at m=1 and 4 but not at m=8 (E129):
           race the number and spacing of distinct starts too."   Read on that kernel (delivered: groups of 32 strips,
           R=4 at m <= 4, i.e. 8 starts evenly spaced over 32 K blocks; groups of 64, R=7 at m=8) against R=1.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c
import kbcheck as kb

META = {"order": "gemm__small_m__06_6_memory_side_knobs", "page": "gemm/small_m.md", "statements": [320, 344]}
REUSE = 20


def hot(points, t, m, place, arm_a, arm_b, *, claim, line):
    (la, ma), (lb, mb) = arm_a, arm_b
    call = t.kernel_call(f"m={m}")

    def many(mod):
        def f():
            for _ in range(REUSE):
                mod.run(**call)
        return f
    times = kb.time_arms(t, {la: many(ma), lb: many(mb)}, rounds=16)
    a = [x / REUSE for x in times[la]]
    b = [x / REUSE for x in times[lb]]
    p = kb.point(place, a, b, labels=(la, lb), claim=claim, original=True, line=line)
    print(f"  reused: {la} {p['a_median']:.2f} us, {lb} {p['b_median']:.2f} us, gap {p['gap_pct']:+.2f}% -> {p['winner']}",
          flush=True)
    points.append(p)


def run():
    pts = []
    t = c.task(3584, 7168, [56])
    nt = ("LDS-DMA ring, B sc0 nt", c.delivered("gemm_n3584_k7168/f3de6a469554a6d5.json"))
    sc0 = ("same, B sc0", c.variant("k7168_b_sc0"))
    place = {"op": "gemm", "n": 3584, "k": 7168, "m": 56, "b_mib": 49}
    c.race(pts, t, 56, {**place, "b": "cold"}, nt, sc0, claim="a", original=True, line=320)
    try:
        hot(pts, t, 56, {**place, "b": f"reused, {REUSE} calls back to back"}, nt, sc0, claim="b", line=320)
    except Exception as error:  # noqa: BLE001
        print("reused ruler failed:", error)
    c.control(pts, t, 56, {**place, "b": "cold"}, nt, line=320)
    t = c.task(6144, 1536, [64])
    nt = ("band LDS-DMA kernel, B nt", c.delivered("gemm_n6144_k1536/2ad128ac8ad9facc.json"))
    pl = ("same, B no policy bits", c.variant("k1536_b_plain"))
    place = {"op": "gemm", "n": 6144, "k": 1536, "m": 64, "b_mib": 18}
    c.race(pts, t, 64, {**place, "b": "cold"}, nt, pl, claim="a", original=True, line=320)
    try:
        hot(pts, t, 64, {**place, "b": f"reused, {REUSE} calls back to back"}, nt, pl, claim="b", line=320)
    except Exception as error:  # noqa: BLE001
        print("reused ruler failed:", error)
    t = c.task(6144, 4096, [1, 4, 8])
    dl = c.delivered("gemm_n6144_k4096/c735728bd507cf29.json")
    r1 = ("same groups, R=1 (adjacent starts)", c.variant("k4096_kstart_r1"))
    for m, label, claim in ((1, "groups of 32, R=4 (8 starts evenly spaced)", "a"),
                            (4, "groups of 32, R=4 (8 starts evenly spaced)", "a"),
                            (8, "groups of 64, R=7", "tie")):
        c.race(pts, t, m, {"op": "gemm", "n": 6144, "k": 4096, "m": m}, (label, dl), r1, claim=claim, original=True,
               line=344)
    return {"points": pts, "finding": "see the per-place lines"}
