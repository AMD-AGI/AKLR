"""gemm/workflow.md § Verifying a change, line 163 (unmarked, no evidence cited):
"2. Re-measure the same shapes as the baseline, in the same session, each arm at its own best configuration."

Kernel: p3A, a bf16 GEMM (N 3072, K 1024) from /shared/ab_kernels with a tuned tile per m (copied to ./p3a, plus a
run_cfg(src_m) entry that compiles any m at the tile tuned for src_m). The aiter baseline is the other arm.
Part "own best configuration": at m = 512, 2048, 4096, 16384, p3A at its own tuned tile and p3A at the tile tuned
for a neighbouring m (one smaller, one larger) are each compared with the baseline: if the verdict against the
baseline changes with the tile, a comparison not made at each arm's own best tile can name the wrong winner.
Part "same session": at m = 2048, the p3A/baseline ratio read paired in this process against the ratio of two
fresh processes that each time one arm alone (one_arm.py, run one after the other while this process waits).
Control: p3A's own tile under two labels at m = 2048.
"""
import json
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__workflow__07_verifying_a_change", "page": "gemm/workflow.md", "statements": [163]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
BORROW = {512: (1024, 4096), 2048: (512, 8192), 4096: (1024, 16384), 16384: (2048, 8192)}
SNR_MIN = 85.0  # p3A reads 90-92 dB at every m under every tile used here


def run():
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 3072, "k": 1024}, workloads=[{"m": m} for m in BORROW]))
    mod = kb.load_dir(HERE / "p3a")
    points, notes = [], []
    for case in task.cases:
        m = int(case.split("=")[1])
        place = {"op": "gemm", "dtype": "bf16", "n": 3072, "k": 1024, "m": m, "kernel": "p3A"}
        own = f"p3A, own tile (tuned for m={m})"
        arms = {own: mod.run}
        for src in BORROW[m]:
            arms[f"p3A, tile tuned for m={src}"] = mod.run_cfg(src)
        if m == 2048:
            arms["p3A own tile, again"] = mod.run
        for label, fn in arms.items():
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            assert snr >= SNR_MIN, (case, label, snr)
        t = kb.time_kernels(task, case, arms, baseline=True)
        base = t["baseline"]
        if m == 2048:
            points.append(kb.point(place, t[own], t["p3A own tile, again"], labels=(own, "p3A own tile, again"),
                                   control=True, line=163))
        points.append(kb.point({**place, "p3a_tile": "own"}, t[own], base, labels=(own, "aiter baseline"),
                               claim=None, line=163))
        for src in BORROW[m]:
            lab = f"p3A, tile tuned for m={src}"
            points.append(kb.point({**place, "p3a_tile": f"m={src}"}, t[own], t[lab], labels=(own, lab),
                                   claim="a", line=163))
            points.append(kb.point({**place, "p3a_tile": f"m={src}"}, t[lab], base, labels=(lab, "aiter baseline"),
                                   claim=None, line=163))
        med = {l: statistics.median(v) for l, v in t.items()}
        notes.append(f"m={m}: baseline {med['baseline']:.2f}us, " + ", ".join(
            f"{l} {med[l]:.2f}us ({100 * (med[l] / med['baseline'] - 1):+.1f}% vs baseline)" for l in arms))

    # same session vs one fresh process per arm, m = 2048
    case = "m=2048"
    place = {"op": "gemm", "dtype": "bf16", "n": 3072, "k": 1024, "m": 2048, "kernel": "p3A"}
    alone = {}
    for arm in ("p3a", "baseline"):
        out = subprocess.run([sys.executable, str(HERE / "one_arm.py"), arm, case], check=True,
                             capture_output=True, text=True, timeout=400).stdout
        alone[arm] = json.loads(out.strip().splitlines()[-1])["median_us"]
    t = kb.time_kernels(task, case, {"p3A": mod.run}, baseline=True)
    inproc = 100.0 * (statistics.median(t["p3A"]) / statistics.median(t["baseline"]) - 1.0)
    cross = 100.0 * (alone["p3a"] / alone["baseline"] - 1.0)
    points.append(kb.point({**place, "ruler": "same process, paired rounds"}, t["p3A"], t["baseline"],
                           labels=("p3A, own tile", "aiter baseline"), claim=None, line=163))
    d = kb.Readings([cross - inproc])
    d.axes = t["p3A"].axes
    points.append(kb.value({**place, "ruler": "one fresh process per arm minus same process"}, d,
                           what="(p3A/baseline - 1) read across two processes minus the same read paired in one, "
                                "percentage points", unit="pp", line=163))
    notes.append(f"m=2048 p3A vs baseline: same process {inproc:+.2f}%, one process per arm {cross:+.2f}% "
                 f"(alone: p3A {alone['p3a']:.2f}us, baseline {alone['baseline']:.2f}us)")
    return {"points": points, "finding": "; ".join(notes)}
