"""gemm/wait_free_fold.md, section "Folding without a counter: launch-tagged slots", line 157 (E10):
"- *(field, E10)* N=2048, K=7168: m=16 7.80 us against 8.49-8.64 (the run's bench harness 8.63 -> 7.91); it lost at
m=8 (7.71 against 7.00); at m=1 it read 7.65 against the whole-K kernel's 6.65, but the latter was a bench-harness
reading, not a reading of the same probe."

Arms, both from the delivered N=2048 K=7168 kernel's builders (n2048_arms/ = gemm_n2048_k7168/7e5f4576d129c6d7 with a
factory added; no change to either builder at mode "full"):
  split 4 across workgroups, per-(tile, wave) tag slots: _compile_skw_sk with the delivered m-bucket config
  whole-K, one workgroup per 16-row x 8-column tile, 4 waves split K in the workgroup: _compile_skw_av
Places: m = 1, 8, 16 (the evidence's), 12 (between), 32, 64 (more row tiles; whole-K's 8-column tiles reread A per tile).
"""
import os, sys; sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2048_k7168/2a721151661b6ac1.json"
META = {"order": "gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_",
        "page": "gemm/wait_free_fold.md", "statements": [157]}
SNR_MIN = 45.0  # the delivered kernel reads 49 dB against the baseline at these cases

# m -> (split-K config (W, TM, TN, S, R), whole-K config ("whole", W, TM, R))
PLACES = {
    1: ((1, 16, 32, 4, 6), ("whole", 4, 16, 10)),
    8: ((1, 16, 32, 4, 6), ("whole", 4, 16, 10)),
    12: ((1, 16, 32, 4, 6), ("whole", 4, 16, 10)),
    16: ((1, 16, 32, 4, 6), ("whole", 4, 16, 10)),
    32: ((1, 32, 32, 4, 6), ("whole", 4, 32, 6)),
    64: ((2, 64, 32, 4, 3), ("whole", 4, 64, 4)),
}
SPLIT = "split 4 across workgroups, per-wave tag slots"


def run():
    mod = kb.load_dir(os.path.join(HERE, "n2048_arms"))
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in PLACES]))
    points, acc = [], {}
    for case in task.cases:
        m = int(case.split("=")[1])
        sk, wk = PLACES[m]
        WHOLE = f"whole K, one workgroup per {wk[2]}x8 tile, 4 waves split K"
        arms = {"split": mod.make_run(m, sk), "whole": mod.make_run(m, wk)}
        for label, fn in arms.items():
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            acc[f"{case} {label}"] = round(snr, 1)
            assert snr >= SNR_MIN, (case, label, snr)
        if m == 16:
            arms["split (copy)"] = arms["split"]
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "n": 2048, "k": 7168, "m": m,
                 "split_cfg": "TM%d TN%d W%d S%d" % (sk[1], sk[2], sk[0], sk[3]), "workgroups_split": ((m + sk[1] - 1) // sk[1]) * (2048 // sk[2]) * sk[3]}
        claim = {1: "b", 8: "b", 16: "a"}.get(m)
        points.append(kb.point(place, t["split"], t["whole"], labels=(SPLIT, WHOLE), claim=claim,
                               original=m in (1, 8, 16), line=157))
        if m == 16:
            points.append(kb.point(place, t["split"], t["split (copy)"], labels=(SPLIT, SPLIT + " (copy)"),
                                   control=True, line=157))
    return {"points": points, "accuracy_snr_db": acc,
            "finding": "split 4 with per-wave tag slots against the same kernel's whole-K builder at N=2048 K=7168, m 1-64"}
