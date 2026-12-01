"""patterns/shape_divergence.md, section "Rule out first", line 39 (unmarked; the page cites S18, S19 =
gemm/measurement.md:179, :181):
  "- **The operating point.** Benchmark the deployment's per-call M (S18), each arm at its own best configuration (S19)."

Two relations a measurement decides, both on the p1 pair of the A/B kernels (bf16 GEMM, N 896, K 7168):
 (S18) the winner between two kernels depends on M, so a benchmark at another M than the deployment's picks the
       wrong kernel: p1A vs p1B, each at its own tuned table, at m 1, 4, 8, 16, 64, 256.
 (S19) a configuration pinned for both arms (here: each arm runs the row it tuned for m=64, at m 8 and 16) changes
       what the comparison says: each arm's cost of pinning, and the pinned ranking beside the best-config ranking.
Arms (copies under this folder): p1A_best / p1B_best are /shared/ab_kernels/p1A, p1B unchanged; p1A_pin64 sets every
_SR_CONFIG row to the m=64 row; p1B_pin64 sets the m 8, 16, 32 rows of _CONFIGS to the m=64 row.
"""
import os
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "patterns__shape_divergence__02_rule_out_first", "page": "patterns/shape_divergence.md",
        "statements": [39]}

HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MS = [1, 4, 8, 16, 64, 256]
PINNED_AT = (8, 16)
MIN_SNR_DB = 30.0

LABEL = {
    "p1A_best": "p1A at its own table (dot2 GEMV m<=2, 16x16 split-4 m 4-8, split-K ring with XCD-local splits)",
    "p1B_best": "p1B at its own table (4x4x128 skinny ring without K split m<=4, 32x32 split-8 m 8-16)",
    "p1A_pin64": "p1A pinned to its m=64 row (64x32 tile, split 8)",
    "p1B_pin64": "p1B pinned to its m=64 row (32x32x128 tile, split 4, 2 k-waves)",
}


def run():
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 896, "k": 7168}, workloads=[{"m": m} for m in MS]))
    arms = {name: kb.load_dir(os.path.join(HERE, name)) for name in LABEL}
    points, snr = [], {}
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        names = list(LABEL) if m in PINNED_AT else ["p1A_best", "p1B_best"]
        for name in names:
            acc = kb.accuracy(task, arms[name].run, case)
            worst = min(o["snr_db"] for o in acc.values())
            snr[f"{name}@m={m}"] = worst
            assert worst >= MIN_SNR_DB, (name, case, acc)
        times = kb.time_kernels(task, case, {n: arms[n].run for n in names})
        place = {"op": "gemm", "n": 896, "k": 7168, "m": m}
        # S18: who wins depends on m; the lanes' own readings had p1B ahead at m <= 4 and p1A ahead at m >= 8.
        points.append(kb.point(dict(place, arms="own tables"), times["p1A_best"], times["p1B_best"],
                               labels=(LABEL["p1A_best"], LABEL["p1B_best"]), claim="b" if m <= 4 else "a",
                               original=False, line=39, part="S18 winner vs m"))
        if m in PINNED_AT:
            pin = dict(place, arms="both pinned to their m=64 rows")
            points.append(kb.point(pin, times["p1A_pin64"], times["p1B_pin64"],
                                   labels=(LABEL["p1A_pin64"], LABEL["p1B_pin64"]), claim=None,
                                   line=39, part="S19 ranking when pinned"))
            for x in ("p1A", "p1B"):
                points.append(kb.point(dict(place, arms=f"{x} own row vs pinned"), times[f"{x}_best"],
                                       times[f"{x}_pin64"], labels=(LABEL[f"{x}_best"], LABEL[f"{x}_pin64"]),
                                       claim="a", line=39, part="S19 cost of pinning"))
        if m == 8:
            points.append(kb.point(dict(place, arms="control"), times["p1A_best"], times["p1A_best"],
                                   labels=("p1A at its own table", "p1A at its own table, second label"),
                                   control=True, line=39))
    return {"points": points, "snr_db": snr,
            "finding": "p1A vs p1B winner by m at own tables; and at m 8, 16 the effect of pinning both to their m=64 rows"}
