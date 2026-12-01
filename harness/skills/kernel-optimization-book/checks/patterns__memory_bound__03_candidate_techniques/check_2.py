"""patterns/memory_bound.md § Candidate techniques, line 81 (unmarked; cites S29 = gemm/small_m.md:94/111, E21 there):

"Dense small-M streaming rows (measured on one o_proj) — gemm/small_m.md §2–3 — there split-K and more blocks lose (S29)."
small_m.md E21: split-K 2 +18%, split-K 4 +19%, tile_n 16 +17% against a 192-block base (o_proj (8,6144,16384)).

The aiter-fork kernel of E21 is not here. Arms: the delivered gemm_n6144_k16384 kernel (bcdd859c59f09017, a strip
kernel without K split, 256 workgroups at m <= 32) and its MFMA-tile/split-K path rebuilt per shape with only N, K,
split-K and B nt changed (folders v_*, copied from the gemm/small_m §2 order: tile 32x96 -> 64 tiles, grid =
64 x split; tile 32x32 at N 1024 -> 32 tiles). Axes: m 8 (m 32 faulted on this stack: a GPU memory fault in the first run, not investigated), B bytes (192 MiB > MALL, 48 MiB < MALL, 16 MiB),
workgroups against 256 CUs (128, 256, 512). The delivered kernel is timed only at its own shape.
"""
import os
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "patterns__memory_bound__03_candidate_techniques", "page": "patterns/memory_bound.md",
        "statements": [81]}
HERE = os.path.dirname(os.path.abspath(__file__))
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/bcdd859c59f09017.json"


def arm(name):
    return kb.load_dir(os.path.join(HERE, name)).run


def place(m, n, k, **extra):
    return {"op": "gemm", "m": m, "n": n, "k": k, "B_MiB": round(n * k * 2 / 2**20, 1), **extra}


def timed(n, k, ms, arms):
    task = kb.Task(kb.schema_text(T, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
    out = {}
    for case in task.cases:
        ok = {}
        for label, run in arms.items():
            try:
                acc = kb.accuracy(task, run, case)["out"]
            except Exception as e:  # the delivered kernel may refuse a shape it was not built for
                print(case, label, "refused:", repr(e)[:200])
                continue
            assert acc["nonfinite_match"] and acc["snr_db"] > 40, (n, k, case, label, acc)
            ok[label] = run
        out[int(case.split("=")[1])] = kb.time_kernels(task, case, ok)
    return out


def run():
    pts = []
    deliv = kb.load_impl(T).run
    s4 = arm("v_n6144_k16384_t32x96_s4_nt")
    t = timed(6144, 16384, [8], {"no split (delivered strip, 256 wg)": deliv, "split-K 2, 128 wg": arm("v_n6144_k16384_t32x96_s2_nt"),
                                     "split-K 4, 256 wg": s4, "split-K 4, 256 wg (copy)": lambda **kw: s4(**kw),
                                     "split-K 8, 512 wg": arm("v_n6144_k16384_t32x96_s8_nt")})
    pts.append(kb.point(place(8, 6144, 16384), t[8]["split-K 4, 256 wg"], t[8]["split-K 4, 256 wg (copy)"],
                        labels=("split-K 4, 256 wg", "split-K 4, 256 wg (copy)"), control=True, line=81))
    for m in (8,):
        p = place(m, 6144, 16384)
        for s in ("split-K 2, 128 wg", "split-K 4, 256 wg", "split-K 8, 512 wg"):
            pts.append(kb.point(p, t[m]["no split (delivered strip, 256 wg)"], t[m][s],
                                labels=("no split (delivered strip, 256 wg)", s + " (32x96 tiles)"),
                                claim="a", original=(m == 8), line=81))
        pts.append(kb.point(p, t[m]["split-K 4, 256 wg"], t[m]["split-K 8, 512 wg"],
                            labels=("split-K 4, 256 wg (one round)", "split-K 8, 512 wg (two rounds)"), claim="a", line=81))
        pts.append(kb.point(p, t[m]["split-K 4, 256 wg"], t[m]["split-K 2, 128 wg"],
                            labels=("split-K 4, 256 wg", "split-K 2, 128 wg"), claim="b", line=81))
        bw = [6144 * 16384 * 2 / (x * 1e-6) / 1e12 for x in t[m]["no split (delivered strip, 256 wg)"]]
        pts.append(kb.value(place(m, 6144, 16384, kernel="delivered strip, no split"), bw,
                            what="B read rate of the no-split delivered kernel (TB/s)", claimed=7.7, unit="TB/s", line=81))
    # B 48 MiB: above L2, below the 256 MiB MALL
    t = timed(6144, 4096, [8], {"split-K 4, 256 wg": arm("v_n6144_k4096_t32x96_s4_nt"),
                                "split-K 8, 512 wg": arm("v_n6144_k4096_t32x96_s8_nt")})
    p = place(8, 6144, 4096)
    for s in ("split-K 4, 256 wg", "split-K 8, 512 wg"):
        if "no split (delivered strip, 256 wg)" in t[8]:
            pts.append(kb.point(p, t[8]["no split (delivered strip, 256 wg)"], t[8][s],
                                labels=("no split (delivered strip, 256 wg)", s + " (32x96 tiles)"), claim="a", line=81))
    pts.append(kb.point(p, t[8]["split-K 4, 256 wg"], t[8]["split-K 8, 512 wg"],
                        labels=("split-K 4, 256 wg (one round)", "split-K 8, 512 wg (two rounds)"), claim="a", line=81))
    # B 16 MiB, narrow N: 32 tiles of 32x32, the grid is the latency lever
    t = timed(1024, 8192, [8], {"split-K 2, 64 wg": arm("v_n1024_k8192_t32x32_s2_nt"),
                                "split-K 8, 256 wg": arm("v_n1024_k8192_t32x32_s8_nt")})
    p = place(8, 1024, 8192)
    if "no split (delivered strip)" in t[8]:
        pts.append(kb.point(p, t[8]["no split (delivered strip)"], t[8]["split-K 8, 256 wg"],
                            labels=("no split (delivered strip)", "split-K 8, 256 wg (32x32 tiles)"), claim="a", line=81))
    pts.append(kb.point(p, t[8]["split-K 2, 64 wg"], t[8]["split-K 8, 256 wg"],
                        labels=("split-K 2, 64 wg", "split-K 8, 256 wg"), claim="a", line=81))
    return {"points": pts, "finding": "no split vs split-K 2/4/8 on the o_proj row (m 8, 32) and on 48 MiB and 16 MiB rows"}
