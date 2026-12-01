"""gemm/small_m.md §2 "Classify each call site first: streaming or latency-bound", lines 109, 111, 112.

L111: "Split-K, more blocks | lose: +17-19% on an o_proj row already at an estimated ~7.7 TB/s with 192 blocks
(field, E21); a row that read B well below that won | win: -40% and -16% on two such rows [narrow N, B 1.5-3 MB],
with a 4x larger grid and split-K 8 on one and split-K 16 on the other, B read cached instead of nt on both (E22)"
L112: "`nt` on B | won on some long read-once streams, lost on another | loses [latency-bound]: L2 is reducing latency"
L109: the example rows (o_proj B tens of MB, ~100+ N-blocks; narrow-N projection, B 1.5-3 MB).

Arms: the MFMA-tile/split-K path of the delivered gemm_n6144_k16384 kernel (bcdd859c59f09017), rebuilt per shape with
only N, K, tile_n, split-K and B's cache policy changed (folders v_*; one launch, splits fold by arrival counter,
grid = tiles x split). m = 8 everywhere (the row size of E21 and of the gate row of E22).
"""
import os
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__small_m__02_2_classify_each_call_site_first_streamin", "page": "gemm/small_m.md",
        "statements": [109, 111, 112]}
HERE = os.path.dirname(os.path.abspath(__file__))
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/bcdd859c59f09017.json"
M = 8


def arm(name):
    return kb.load_dir(os.path.join(HERE, name)).run


def place(n, k, **extra):
    d = {"op": "gemm", "m": M, "n": n, "k": k, "B_MiB": round(n * k * 2 / 2**20, 1)}
    d.update(extra)
    return d


def shape(n, k, arms, extra=None):
    task = kb.Task(kb.schema_text(T, axes={"n": n, "k": k}, workloads=[{"m": M}]))
    runs = {label: arm(folder) for label, folder in arms.items()}
    runs.update(extra or {})
    for label, run in runs.items():
        acc = kb.accuracy(task, run, f"m={M}")["out"]
        assert acc["nonfinite_match"] and acc["snr_db"] > 40, (n, k, label, acc)
    return kb.time_kernels(task, f"m={M}", runs)


def run():
    pts = []
    # streaming row: o_proj (8, 6144, 16384), B 192 MiB; tile 32x96 -> 64 tiles
    t = shape(6144, 16384, {
        "s2 128wg": "v_n6144_k16384_t32x96_s2_nt", "s4 256wg": "v_n6144_k16384_t32x96_s4_nt",
        "s8 512wg": "v_n6144_k16384_t32x96_s8_nt", "s4 256wg cached": "v_n6144_k16384_t32x96_s4_cached",
    }, {"delivered": kb.load_impl(T).run})
    ctl = kb.Task(kb.schema_text(T, axes={"n": 6144, "k": 16384}, workloads=[{"m": M}]))
    r = arm("v_n6144_k16384_t32x96_s4_nt")
    c = kb.time_kernels(ctl, f"m={M}", {"x": r, "y": lambda **kw: r(**kw)})
    pts.append(kb.point(place(6144, 16384), c["x"], c["y"], labels=("split-K 4 nt", "split-K 4 nt (same)"),
                        control=True, line=111))
    p = place(6144, 16384, tile="32x96")
    pts.append(kb.point(p, t["s4 256wg"], t["s8 512wg"], labels=("split-K 4, 256 wg (one round)",
                        "split-K 8, 512 wg (two rounds)"), claim="a", original=True, line=111))
    pts.append(kb.point(p, t["s4 256wg"], t["s2 128wg"], labels=("split-K 4, 256 wg", "split-K 2, 128 wg"),
                        claim="a", line=111))
    pts.append(kb.point(p, t["s4 256wg cached"], t["s4 256wg"], labels=("B cached (sc0), split-K 4",
                        "B nt, split-K 4"), line=112))
    bw = [6144 * 16384 * 2 / (x * 1e-6) / 1e12 for x in t["s4 256wg"]]
    pts.append(kb.value(p, bw, what="B read rate of split-K 4, 256 wg (TB/s)", claimed=7.7, unit="TB/s", line=111))
    bw = [6144 * 16384 * 2 / (x * 1e-6) / 1e12 for x in t["delivered"]]
    pts.append(kb.value(place(6144, 16384, kernel="delivered strip kernel, 256 wg, no split"), bw,
                        what="B read rate of the delivered kernel (TB/s)", claimed=7.7, unit="TB/s", line=111))
    # streaming row with a smaller B: 48 MiB (above L2, below MALL), same 64 tiles
    t = shape(6144, 4096, {"s4": "v_n6144_k4096_t32x96_s4_nt", "s8": "v_n6144_k4096_t32x96_s8_nt",
                           "s4c": "v_n6144_k4096_t32x96_s4_cached"})
    p = place(6144, 4096, tile="32x96")
    pts.append(kb.point(p, t["s4"], t["s8"], labels=("split-K 4, 256 wg (one round)", "split-K 8, 512 wg (two rounds)"),
                        claim="a", line=111))
    pts.append(kb.point(p, t["s4c"], t["s4"], labels=("B cached (sc0), split-K 4", "B nt, split-K 4"), line=112))
    # latency-bound rows: B 2 MiB, tile 32x32
    t = shape(128, 8192, {"s2": "v_n128_k8192_t32x32_s2_nt", "s8": "v_n128_k8192_t32x32_s8_nt",
                          "s8c": "v_n128_k8192_t32x32_s8_cached"})
    p = place(128, 8192, tile="32x32")
    pts.append(kb.point(p, t["s8"], t["s2"], labels=("split-K 8, 32 wg", "split-K 2, 8 wg"), claim="a", line=111))
    pts.append(kb.point(p, t["s8c"], t["s8"], labels=("B cached (sc0), split-K 8", "B nt, split-K 8"),
                        claim="a", line=112))
    t = shape(256, 4096, {"s1": "v_n256_k4096_t32x32_s1_nt", "s8": "v_n256_k4096_t32x32_s8_nt",
                          "s8c": "v_n256_k4096_t32x32_s8_cached"})
    p = place(256, 4096, tile="32x32")
    pts.append(kb.point(p, t["s8"], t["s1"], labels=("split-K 8, 64 wg", "no split, 8 wg"), claim="a", line=111))
    pts.append(kb.point(p, t["s8c"], t["s8"], labels=("B cached (sc0), split-K 8", "B nt, split-K 8"),
                        claim="a", line=112))
    # between: B 16 MiB (above L2, below MALL), 32 tiles
    t = shape(1024, 8192, {"s2": "v_n1024_k8192_t32x32_s2_nt", "s8": "v_n1024_k8192_t32x32_s8_nt"})
    p = place(1024, 8192, tile="32x32")
    pts.append(kb.point(p, t["s8"], t["s2"], labels=("split-K 8, 256 wg", "split-K 2, 64 wg"), claim="a", line=111))
    return {"points": pts, "finding": "split-K/grid and nt-vs-cached at m=8 on a 192 MiB o_proj row and 2-16 MiB rows"}
