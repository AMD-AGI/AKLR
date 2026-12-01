"""gemm/attribution.md, section 2 "Subtractive probes: remove a part, read the time".

line 58: "| **drop** | do not issue the fills (or reads, stores) of the main body | the whole cost of that stream |"
line 63: "Touch only the main loop body. Keep the prologue and K-tail as they are, so LDS always holds legal data and the
          kernel cannot hang."
line 65 (E3): "On a grouped GEMM, dropping the main body's fills saved 155 us (18.6%); aliasing them saved roughly half of
          that. The other half was issue and LDS-write cost, which deeper prefetch cannot reach."
line 68 (E4): "A probe gives a bound, not an achievable gain ... Decide only on the real implementation."

E3's kernel (gpt-oss grouped fp8 dgrad) is not on this machine. The relation is measured on the bf16 GEMM N 3072,
K 1024 of /shared/ab_kernels/p3A (one tile per workgroup, LDS-DMA ring; RING 4/3/3 at m 512/1024/2048, A3 ring
unrolled at m >= 4096), copied to base/ with two compile-time switches: drop/ (main-loop A and B fills not issued)
and alias/ (the same fill instructions, every one reading the tile's first K block, which stays in L2). Prologue
fills are untouched. ring1/ is the real prefetch change the alias arm prices: one more ring stage (m <= 2048 only).
Axes: m (tiles 1 round of 256 CUs at every m; K steps per tile 16; A bytes 1 MiB..32 MiB against the 4 MiB L2),
the ring structure (RING vs A3).
"""
import os
import statistics
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__attribution__02_2_subtractive_probes_remove_a_part_read_", "page": "gemm/attribution.md",
        "statements": [58, 63, 65, 68]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MS = [512, 1024, 2048, 4096, 8192, 16384]
RING_MS = {512, 1024, 2048}
B_ARM = "p3A ring, all fills"
D_ARM = "p3A ring, main-loop fills dropped"
A_ARM = "p3A ring, main-loop fills aliased to K block 0"
R_ARM = "p3A ring, one more ring stage"


def run():
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 3072, "k": 1024}, workloads=[{"m": m} for m in MS]))
    arms = {v: kb.load_dir(os.path.join(HERE, v)) for v in ("base", "drop", "alias", "ring1")}
    points, notes = [], []
    for case in task.cases:
        m = int(case.split("=")[1])
        place = {"op": "gemm", "n": 3072, "k": 1024, "m": m, "dtype": "bf16",
                 "ring": "RING" if m in RING_MS else "A3"}
        use = ["base", "drop", "alias"] + (["ring1"] if m in RING_MS else [])
        for v in use:
            acc = kb.accuracy(task, arms[v].run, case)["out"]
            notes.append(f"{case} {v} snr {acc['snr_db']:.1f} dB")
            if v in ("base", "ring1"):
                assert acc["snr_db"] > 60, (case, v, acc)   # delivered kernel reads ~90 dB
            else:
                assert acc["snr_db"] < 20, (case, v, acc)   # the probe compiled in: its output changed
        kernels = {v: arms[v].run for v in use}
        if m == 1024:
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
        if m in RING_MS:
            r = t["ring1"]
            points.append(kb.point(place, r, b, labels=(R_ARM, B_ARM), claim=None, line=68))
            points.append(kb.point(place, a, r, labels=(A_ARM, R_ARM), claim="a", line=68))
        if "base_again" in t:
            points.append(kb.point(place, b, t["base_again"], labels=(B_ARM, B_ARM + " (again)"), control=True,
                                   line=65))
        med = {k: round(statistics.median(v), 2) for k, v in t.items()}
        notes.append(f"{case} medians {med}")
    return {"points": points, "finding": "; ".join(notes)}
