"""B's cache policy (gemm/small_m.md §6, order gemm__small_m__06_6_memory_side_knobs):

line 320  "B's cache policy must be raced per configuration, timed with B as cold or as reused as in deployment.
           (E146) On two LDS-DMA skinny kernels (B 2-128 MiB), `nt` was within 0.2% of the best policy at every
           point with B read cold each call, and cost up to 23% with the same B re-read back to back."
line 321  "`nt` on B was -4.4 to -9.5% on long read-once streams (E71)."
line 322  "On the streamed B of six small-m kernels, `nt` helped at K 4096-6144 (N=6144), was neutral at K 1536-2048
           (N 4096-6144) and hurt on the two at K=512 ... (E133) Dropping `nt` from `sc0 nt` cost 3.4-9.4% at m=1, 2,
           8 and 32 at K=6144 ... 2.2% at m=128 at K=4096; at K 1536-2048 within 0.7%. (E134) ... (E147) On another
           kernel for N=28672, K=512 ... without that `nt` was 1.66-1.69x slower at m 1-16 with B cold."
line 329  "On small or shared B it cost 6-15% (E72-E74); `nt` on every A and B fill cost 28-34% at N=2048, K=2048,
           m 64-128 (E135)."
line 331  "`nt` or `sc1` on an 80 MB B at K=256 cost ~10-20% (E75); `sc0` was neutral."

Arm a is always the kernel WITH `nt` on B (or on every fill), arm b the same kernel without it. The ruler reads B
cold (cache flushed before every call); the hot half of line 320 is not read here.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c

META = {"order": "gemm__small_m__06_6_memory_side_knobs", "page": "gemm/small_m.md",
        "statements": [320, 321, 322, 329, 331]}


def run():
    pts = []
    # N=6144, K=6144 strip / split-K kernel, B 75.5 MB: E133's original place (m=1, 32)
    t = c.task(6144, 6144, [1, 32, 128])
    base, var = c.delivered("gemm_n6144_k6144/feac6650c272c5eb.json"), c.variant("k6144_b_sc0")
    for m, orig in ((1, True), (32, True), (128, False)):
        c.race(pts, t, m, {"op": "gemm", "n": 6144, "k": 6144, "m": m, "b_mib": 72},
               ("strip LDS-DMA ring, B sc0 nt", base), ("same, B sc0", var), claim="a", original=orig, line=322)
    c.control(pts, t, 1, {"op": "gemm", "n": 6144, "k": 6144, "m": 1, "b_mib": 72},
              ("strip LDS-DMA ring, B sc0 nt", base), line=320)
    # N=6144, K=4096 strip kernel, B 50 MB: E133 m=128 (2.2%)
    t = c.task(6144, 4096, [1, 128])
    base, var = c.delivered("gemm_n6144_k4096/c735728bd507cf29.json"), c.variant("k4096_b_sc0")
    for m, orig in ((1, False), (128, True)):
        c.race(pts, t, m, {"op": "gemm", "n": 6144, "k": 4096, "m": m, "b_mib": 48},
               ("strip LDS-DMA ring, B sc0 nt", base), ("same, B sc0", var), claim="a", original=orig, line=322)
    # K=2048 and K=1536: E133 says neutral (within 0.7%)
    t = c.task(4096, 2048, [1, 64])
    base, var = c.delivered("gemm_n4096_k2048/1e5f6ad3b4de2f6f.json"), c.variant("k2048_b_plain")
    for m in (1, 64):
        c.race(pts, t, m, {"op": "gemm", "n": 4096, "k": 2048, "m": m, "b_mib": 16},
               ("band LDS-DMA kernel, B nt", base), ("same, B no policy bits", var), claim="tie", original=True,
               line=322)
    t = c.task(6144, 1536, [1, 128])
    base, var = c.delivered("gemm_n6144_k1536/2ad128ac8ad9facc.json"), c.variant("k1536_b_plain")
    for m in (1, 128):
        c.race(pts, t, m, {"op": "gemm", "n": 6144, "k": 1536, "m": m, "b_mib": 18},
               ("band LDS-DMA kernel, B nt", base), ("same, B no policy bits", var), claim="tie",
               original=(m == 128), line=322)
    # N=28672, K=512 column-strip kernel, B 28 MB: E147 (no nt 1.66-1.69x slower at m 1-16)
    t = c.task(28672, 512, [1, 16])
    base, var = c.delivered("gemm_n28672_k512/9849ffb29977d6f1.json"), c.variant("k512_b_plain")
    for m in (1, 16):
        c.race(pts, t, m, {"op": "gemm", "n": 28672, "k": 512, "m": m, "b_mib": 28},
               ("column strips, B into LDS ring offen nt lds", base), ("same, B offen lds", var), claim="a",
               original=True, line=322)
    # N=2048, K=2048, B 8 MB: E135 (nt on every A and B fill cost 28-34% at m 64-128); m=1, 16 other configs
    t = c.task(2048, 2048, [1, 16, 64, 128])
    base, var = c.delivered("gemm_n2048_k2048/340a6d0c546989bc.json"), c.variant("n2048_all_nt")
    for m in (1, 16, 64, 128):
        c.race(pts, t, m, {"op": "gemm", "n": 2048, "k": 2048, "m": m, "b_mib": 8},
               ("LDS-DMA ring, A and B sc0 nt", var), ("same, A and B sc0", base), claim="b",
               original=m in (64, 128), line=329)
    # N=163840, K=256, B 80 MB read once: E75 (nt on B +15%, sc0 neutral)
    t = c.task(163840, 256, [1, 8])
    base = c.delivered("gemm_n163840_k256/23e2302f084044da.json")
    nt, sc0 = c.variant("k256_b_nt"), c.variant("k256_b_sc0")
    for m in (1, 8):
        place = {"op": "gemm", "n": 163840, "k": 256, "m": m, "b_mib": 80}
        c.race(pts, t, m, place, ("split-K-in-workgroup skinny, B nt", nt), ("same, B no bits", base), claim="b",
               original=True, line=331)
        c.race(pts, t, m, place, ("split-K-in-workgroup skinny, B sc0", sc0), ("same, B no bits", base),
               claim="tie", original=True, line=331)
    return {"points": pts, "finding": "see the per-place lines"}


if __name__ == "__main__":
    import json
    print(json.dumps(run()["finding"]))
