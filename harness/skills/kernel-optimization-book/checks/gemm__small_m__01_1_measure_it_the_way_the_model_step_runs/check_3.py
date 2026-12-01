"""gemm/small_m.md §1 "Measure it the way the model step runs it", lines 93 (E15) and 95 (E16-E18):

93: "Allocate fresh tensors for each repetition. Eight allocations of one shape and configuration read 3.73-6.19 µs,
bimodally: an address (L2-set) effect, not noise (§6, XCD placement)."
95: "Per-shape noise is large. Per-shape drift of 3-7% while aggregates reproduced to 0.1-1.5%; the first arm of a
probe read 1-2% slow after warm-up. Adopt a per-shape change only above that shape's measured spread. Within one
process, run two arms as A B B A per rep and shuffle the order every rep when there are three or more."

Measured at E15's shape (m 4, N 6144, K 2048) with the delivered FlyDSL kernel for that shape:
the medians of 4 arms on 4 independent allocations against 4 arms on one allocation (the null), hot (one weight
replayed, as E15) and cold (kbcheck's ruler). The first-arm effect: three copies of one arm on one allocation, the
reading of whichever copy kbcheck's shuffle put first in a round against the mean of the other two. Cross-process
drift is read from the three runs' records (each run's medians), not inside a run.
"""
import os
import random
import statistics
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import hotcold

META = {"order": "gemm__small_m__01_1_measure_it_the_way_the_model_step_runs", "page": "gemm/small_m.md",
        "statements": [93, 95]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
ALLOCS = 4  # E15 had 8; 4 + 4 arms keep a run under 15 minutes
KERNEL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k2048/41a72a4141c9d3ef.json"


def spread(t, labels):
    medians = [statistics.median(t[label]) for label in labels]
    return max(medians) / min(medians), medians


def run():
    points, notes = [], []
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 6144, "k": 2048}, workloads=[{"m": 4}]))
    kern = kb.load_impl(KERNEL)
    for case in task.cases:
        m = int(case.split("=")[1])
        acc = kb.accuracy(task, kern.run, case)["out"]
        notes.append(f"n6144 k2048 {case} delivered snr {acc['snr_db']:.1f} dB")
        calls = [task.kernel_call(case) for _ in range(ALLOCS)]
        for temp, wrap in (("hot B (one weight replayed)", hotcold.hot), ("cold B", hotcold.cold)):
            arms = {}
            for i, c in enumerate(calls):
                arms[f"allocation {i}"] = wrap(lambda c=c: kern.run(**c))
            for i in range(ALLOCS):
                arms[f"one allocation, copy {i}"] = wrap(lambda c=calls[0]: kern.run(**c))
            t = kb.time_arms(task, arms)
            fresh, fm = spread(t, [f"allocation {i}" for i in range(ALLOCS)])
            same, sm = spread(t, [f"one allocation, copy {i}" for i in range(ALLOCS)])
            notes.append(f"{case} {temp}: allocations medians {[round(x, 3) for x in fm]}; "
                         f"one allocation, copies {[round(x, 3) for x in sm]}")
            place = {"op": "gemm", "n": 6144, "k": 2048, "m": m, "ruler": temp, "arm": "delivered FlyDSL n6144 k2048"}
            original = m == 4 and temp.startswith("hot")
            points.append(kb.value(place, [fresh], what=f"slowest/fastest median over {ALLOCS} independent allocations",
                                   claimed=6.19 / 3.73, unit="ratio", original=original, line=93))
            points.append(kb.value(place, [same], what=f"slowest/fastest median over {ALLOCS} copies on one allocation",
                                   unit="ratio", original=original, line=93))
            points.append(kb.point(place, t["one allocation, copy 0"], t["one allocation, copy 1"],
                                   labels=("one allocation, copy 0", "one allocation, copy 1"), control=True,
                                   line=93))
            # allocation 0 against the slowest other allocation, paired (the bimodal claim: two allocations differ)
            slow = max(range(1, ALLOCS), key=lambda i: statistics.median(t[f"allocation {i}"]))
            fast = min(range(ALLOCS), key=lambda i: statistics.median(t[f"allocation {i}"]))
            notes.append(f"{case} {temp}: fastest allocation {fast}, slowest {slow}")

        # the first-arm effect (E18): three copies on one allocation, cold
        if m == 4:
            names = ["copy A", "copy B", "copy C"]
            t = kb.time_arms(task, {name: (lambda c=calls[0]: kern.run(**c)) for name in names}, seed=7)
            first_ratio, last_ratio = [], []
            for index in range(16):
                order = random.Random(f"7:{index}").sample(names, k=3)
                r = {name: t[name][index] for name in names}
                first_ratio.append(r[order[0]] / statistics.fmean([r[order[1]], r[order[2]]]))
                last_ratio.append(r[order[2]] / statistics.fmean([r[order[0]], r[order[1]]]))
            place = {"op": "gemm", "n": 6144, "k": 2048, "m": 4, "ruler": "cold B",
                     "arm": "delivered FlyDSL n6144 k2048"}
            points.append(kb.value(place, first_ratio, what="first arm of a round over the mean of the other two",
                                   claimed=1.015, unit="ratio", tolerance_pct=1.0, original=True, line=95))
            points.append(kb.value(place, last_ratio, what="last arm of a round over the mean of the other two",
                                   claimed=1.0, unit="ratio", tolerance_pct=1.0, line=95))
            points.append(kb.point(place, t["copy A"], t["copy B"], labels=("copy A", "copy B"), control=True,
                                   line=95))
    return {"points": points, "notes": notes,
            "finding": "allocation-to-allocation spread against the same-allocation null, hot and cold; the first "
                       "arm's penalty under kbcheck's shuffled rounds"}
