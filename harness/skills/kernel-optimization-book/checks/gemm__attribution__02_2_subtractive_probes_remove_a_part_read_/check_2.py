"""gemm/attribution.md, section 2 "Subtractive probes: remove a part, read the time", on a feed-bound GEMM.

line 58: "| **drop** | do not issue the fills (or reads, stores) of the main body | the whole cost of that stream |"
line 65 (E3): "dropping the main body's fills saved 155 us (18.6%); aliasing them saved roughly half of that. The other
          half was issue and LDS-write cost, which deeper prefetch cannot reach."
line 68 (E4): "A probe gives a bound, not an achievable gain ... Decide only on the real implementation."

Kernel: /shared/ab_kernels/p1A (bf16 GEMM N 896, K 7168, B 12.8 MB: above the 4 MiB L2, read from HBM each call),
its split-K shared-ring path (_build_sr, m 4..256), copied to p1_base/ with compile-time switches: p1_drop/ (main
loop line fills, line R on, not issued), p1_alias/ (the same fills reading the split's first line, in L2), and
p1_ring2/ (the real prefetch change: the ring two lines deeper). Axes: m (4..256: K split 4/8, R 14/8/6/7 lines in
the prologue, main-loop lines 14/6/8/21), the fold (tag wait at m <= 64, arrival counter at m >= 128).
"""
import os
import statistics
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__attribution__02_2_subtractive_probes_remove_a_part_read_", "page": "gemm/attribution.md",
        "statements": [58, 65, 68]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MS = [8, 32, 64, 128, 256]
B_ARM = "p1A split-K ring, all fills"
D_ARM = "p1A split-K ring, main-loop fills dropped"
A_ARM = "p1A split-K ring, main-loop fills aliased to the split's first line"
R_ARM = "p1A split-K ring, ring 2 lines deeper"


def run():
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 896, "k": 7168}, workloads=[{"m": m} for m in MS]))
    arms = {v: kb.load_dir(os.path.join(HERE, "p1_" + v)) for v in ("base", "drop", "alias", "ring2")}
    points, notes = [], []
    for case in task.cases:
        m = int(case.split("=")[1])
        place = {"op": "gemm", "n": 896, "k": 7168, "m": m, "dtype": "bf16", "structure": "split-K LDS ring"}
        use = ["base", "drop", "alias", "ring2"]
        try:
            kb.accuracy(task, arms["ring2"].run, case)
        except AssertionError:   # R + 2 lines exceed the builder's LDS or vmcnt limit at this m
            use.remove("ring2")
            notes.append(f"{case} ring2 does not build")
        for v in use:
            acc = kb.accuracy(task, arms[v].run, case)["out"]
            notes.append(f"{case} {v} snr {acc['snr_db']:.1f} dB")
            if v in ("base", "ring2"):
                assert acc["snr_db"] > 40, (case, v, acc)
            else:
                assert acc["snr_db"] < 20, (case, v, acc)   # the probe compiled in: its output changed
        kernels = {v: arms[v].run for v in use}
        if m == 64:
            kernels["base_again"] = arms["base"].run
        t = kb.time_kernels(task, case, kernels, rounds=16)
        b, d, a = t["base"], t["drop"], t["alias"]
        points.append(kb.point(place, d, b, labels=(D_ARM, B_ARM), claim="a", line=58))
        points.append(kb.point(place, a, b, labels=(A_ARM, B_ARM), claim="a", line=65))
        points.append(kb.point(place, d, a, labels=(D_ARM, A_ARM), claim="a", line=65))
        frac = kb.Readings([(bi - ai) / (bi - di) for bi, ai, di in zip(b, a, d) if bi - di > 0])
        frac.axes = b.axes
        points.append(kb.value(place, frac, what="alias saving / drop saving (paired rounds)", claimed=0.5,
                               unit="ratio", tolerance_pct=40.0, line=65))
        if "ring2" in t:
            r = t["ring2"]
            points.append(kb.point(place, r, b, labels=(R_ARM, B_ARM), claim=None, line=68))
            points.append(kb.point(place, a, r, labels=(A_ARM, R_ARM), claim="a", line=68))
        if "base_again" in t:
            points.append(kb.point(place, b, t["base_again"], labels=(B_ARM, B_ARM + " (again)"), control=True,
                                   line=65))
        notes.append(f"{case} medians " + str({k: round(statistics.median(v), 2) for k, v in t.items()}))
    return {"points": points, "finding": "; ".join(notes)}
