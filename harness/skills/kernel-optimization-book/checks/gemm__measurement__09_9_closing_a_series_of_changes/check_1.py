"""gemm/measurement.md § 9. Closing a series of changes.

line 208: "Ablate every component on the full table, including an all-off arm: BASE -> each one off -> all off ->
BASE again. Turning off one at a time makes two compensating components look like two winners." (E27: two MXFP4
tile pickers off one at a time -1.31% / -0.32%, both off -3.00%, Primus-Turbo backward GEMM, not on this machine)
line 213: "Keep a change only if its price exceeds the BASE-to-BASE drift and its sign agrees across cells.
Re-verify any causal claim made from a single shape on the whole table" (E28, E29: MXFP4 BLOCK_M 192 rule)
line 216: "The best score banked across many attempts is the maximum of a noise distribution; re-measure it."

The MXFP4 training kernels of E27-E29 are not here. The general relations are measured on a kernel that is: the
p3A bf16 GEMM (N 3072, K 1024, m 512..16384, a table of six cells) from /shared/ab_kernels, copied to ./p3a with a
run_with(**knobs) entry. Two of its components are ablated: KROT (XCDs start their K walk at spread points) and
EARLY (epilogue passes issued under the last half K step). Arms per cell: BASE, BASE again (control = the
BASE-to-BASE floor), KROT off, EARLY off, both off. Per cell a value gives the interaction, per paired round
log(both/base) - log(krot/base) - log(early/base) in percent: 0 when the one-at-a-time prices add up.
Line 216: at m=2048 six labels of the identical BASE are "attempts" against a reference label; the best
attempt's banked gain is reported, then that attempt is timed again against the reference in a new call.
"""
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__09_9_closing_a_series_of_changes", "page": "gemm/measurement.md",
        "statements": [208, 213, 216]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MS = (512, 1024, 2048, 4096, 8192, 16384)
SNR_MIN = 85.0  # the delivered-style BASE reads 90.5-91.3 dB at every cell


def run():
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 3072, "k": 1024}, workloads=[{"m": m} for m in MS]))
    mod = kb.load_dir(HERE / "p3a")
    arms = {
        "BASE (KROT + EARLY)": mod.run,
        "BASE again": mod.run,
        "KROT off": mod.run_with(KROT=0, KROT_MODE=0),
        "EARLY off": mod.run_with(EARLY=0),
        "KROT and EARLY off": mod.run_with(KROT=0, KROT_MODE=0, EARLY=0),
    }
    points, notes = [], []
    for case in task.cases:
        m = int(case.split("=")[1])
        place = {"op": "gemm", "dtype": "bf16", "n": 3072, "k": 1024, "m": m, "kernel": "p3A"}
        for label, fn in arms.items():
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            assert snr >= SNR_MIN, (case, label, snr)
        t = kb.time_kernels(task, case, arms)
        base = t["BASE (KROT + EARLY)"]
        points.append(kb.point(place, base, t["BASE again"], labels=("BASE", "BASE again"), control=True,
                               line=213))
        for label in ("KROT off", "EARLY off", "KROT and EARLY off"):
            points.append(kb.point(place, base, t[label], labels=("BASE (KROT + EARLY)", label), claim=None,
                                   line=208, ablation=label))
        lg = lambda x, y: math.log(y / x)
        inter = kb.Readings(100.0 * (lg(b, c) - lg(b, k) - lg(b, e)) for b, k, e, c in
                            zip(base, t["KROT off"], t["EARLY off"], t["KROT and EARLY off"]))
        inter.axes = base.axes
        points.append(kb.value(place, inter, what="interaction: price(both off) - price(KROT off) - "
                               "price(EARLY off), % per paired round", unit="pct", line=208))
        med = {l: statistics.median(v) for l, v in t.items()}
        notes.append(f"m={m}: " + ", ".join(f"{l} {100 * (med[l] / med['BASE (KROT + EARLY)'] - 1):+.2f}%"
                                            for l in arms if l != "BASE (KROT + EARLY)"))

    # line 216: best of six attempts of identical code, then re-measured
    case = "m=2048"
    place = {"op": "gemm", "dtype": "bf16", "n": 3072, "k": 1024, "m": 2048, "kernel": "p3A"}
    attempts = {f"attempt {i}": mod.run for i in range(6)}
    attempts["reference"] = mod.run
    t = kb.time_kernels(task, case, attempts, seed=1)
    ref = statistics.median(t["reference"])
    gains = {l: 100.0 * (ref / statistics.median(v) - 1.0) for l, v in t.items() if l != "reference"}
    best = max(gains, key=gains.get)
    points.append(kb.point(place, t[best], t["reference"], labels=("best of 6 identical attempts, as banked",
                                                                    "reference (same code)"), claim="tie", line=216))
    banked = kb.Readings([gains[l] for l in sorted(gains)])
    banked.axes = t["reference"].axes
    points.append(kb.value(place, banked,
                           what="apparent gain % of each of 6 identical attempts over the reference", unit="pct",
                           line=216))
    t2 = kb.time_kernels(task, case, {best: mod.run, "reference": mod.run}, seed=2)
    points.append(kb.point(place, t2[best], t2["reference"], labels=("best attempt, re-measured",
                                                                      "reference (same code)"), claim="tie",
                           line=216))
    notes.append(f"216: banked best {best} {gains[best]:+.2f}% (all: "
                 + ", ".join(f"{g:+.2f}" for g in gains.values()) + "); re-measured "
                 f"{100 * (statistics.median(t2['reference']) / statistics.median(t2[best]) - 1):+.2f}%")
    return {"points": points, "finding": "; ".join(notes)}
