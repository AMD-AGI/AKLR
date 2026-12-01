"""patterns/lds_bank_conflicts.md, "Likely causes", line 35 (evidence E2), second kernel:

  "4. Co-resident wave mapping. ... in a double-buffered HIP bf16 GEMM (field, E2) and in LDS->MFMA loops the same
  mapping changed nothing, so the cause is not established: time the bijections."

check_1 measures the relation on weight-streaming HIP GEMMs (HBM-bound). This one measures it on a delivered
FlyDSL bf16 GEMM with more MFMA work per byte: gemm_n6144_k16384 (256x192 tile, 4x2 = 8 waves, A and B in LDS
rings, split-K 8 / 4, m 256 / 512). Its own bijection is n-fastest (warp_m = wid // WN), so waves w and w + 4
(one SIMD) share warp_n: the B fragment, the heavier one (6 B vs 4 A fragments of 16x16 per wave). The variant
fly_share_a/ (two changed lines: warp_m = wid % WM, warp_n = wid // WM) makes the pair share the A fragment.
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "patterns__lds_bank_conflicts__01_likely_causes", "page": "patterns/lds_bank_conflicts.md",
        "statements": [35]}

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/83ba6c53658c6b24.json"
A = "8 waves 4x2, SIMD pair shares A fragment (m-fastest)"
B = "8 waves 4x2, SIMD pair shares B fragment (n-fastest, delivered)"


def run():
    points, acc = [], []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 256}, {"m": 512}]))
    share_b = kb.load_impl(TEMPLATE)
    share_a = kb.load_dir(os.path.join(HERE, "fly_share_a"))
    for case in task.cases:
        m = int(case.split("=")[1])
        for label, kern in (("share_a", share_a), ("share_b", share_b)):
            r = kb.accuracy(task, kern.run, case)["out"]
            acc.append(f"{case} {label} snr {r['snr_db']:.1f} dB")
            assert r["snr_db"] > 60 and r["nonfinite_match"], acc[-1]
        control = m == 256
        arms = {"share_a": share_a.run, "share_b": share_b.run}
        if control:
            arms["share_b_again"] = share_b.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "n": 6144, "k": 16384, "m": m, "wave_grid": "4x2", "a_frags_per_wave": 4,
                 "b_frags_per_wave": 6, "split_k": 8 if m == 256 else 4, "kernel": "flydsl LDS rings 256x192"}
        points.append(kb.point(place, t["share_a"], t["share_b"], labels=(A, B), claim="tie", original=False,
                               line=35))
        if control:
            points.append(kb.point(place, t["share_b"], t["share_b_again"], labels=(B, B + " again"),
                                   control=True, line=35))
    return {"points": points, "accuracy": acc,
            "finding": "co-resident pair sharing the A vs the B fragment in a delivered 8-wave FlyDSL bf16 GEMM"}
