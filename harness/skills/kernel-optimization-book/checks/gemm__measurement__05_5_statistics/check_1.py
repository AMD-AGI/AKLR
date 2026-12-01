"""gemm/measurement.md, section 5 "Statistics".

line 136: "Small-n permutation tests have a floor (2 vs 2: p >= 0.167; 3 vs 3: 0.05; 4 vs 4: 0.014). Hitting the floor
           is the best that design can say, not a refutation."  (no evidence)
line 139: "`min` of N defends against in-process outliers; a paired win count defends against shifts between
           processes; a cell with two modes needs the minimum over many processes."  (no evidence)
line 143: "Paired win-count trial counts that held up on a fused attention backward kernel: |D| > 2% -- 9 trials;
           0.5-2% -- at least 11; < 0.5% -- at least 11 in each of two sessions"  (E30)

E30's kernel (FlyDSL flash-attention backward) is a training kernel and is not on this machine. The relation it states
(how many paired trials a win count needs to keep its sign at a given gap) is a property of the ruler and the gap,
so it is measured here on arms with a known gap: one GEMM (the op's baseline, hipBLASLt bf16) and the same GEMM
followed by a torch.cuda._sleep kernel sized to add 0.3%, 1% or 3% of the GEMM's time (AKLR's graph timer sums the
kernel times of the call, so the sleep adds to the reading). Two places: a ~60 us GEMM and a ~10 us GEMM. Each
place reads all arms in one time_arms call (paired rounds), with an A-vs-A control. Per run it reports the win
count of the slower arm over the first 9 and the first 11 rounds (kb.value), so the three runs are three sessions.
"""
import itertools
import math
import statistics
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__05_5_statistics", "page": "gemm/measurement.md", "statements": [136, 139, 143]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
GAPS = (0.003, 0.01, 0.03)


def permutation_floor(n_a: int, n_b: int) -> float:
    """Smallest one-sided p of an exact two-sample permutation test (difference of means) with n_a vs n_b reads:
    1 / C(n_a + n_b, n_a), reached when every read of one arm is below every read of the other."""
    values = list(range(n_a + n_b))  # perfectly separated arms
    observed = statistics.fmean(values[n_a:]) - statistics.fmean(values[:n_a])
    splits = list(itertools.combinations(range(n_a + n_b), n_a))
    hits = 0
    for low in splits:
        a = [values[i] for i in low]
        b = [values[i] for i in range(n_a + n_b) if i not in low]
        hits += statistics.fmean(b) - statistics.fmean(a) >= observed - 1e-12
    return hits / len(splits)


def wins(slow, fast, n):
    """Rounds among the first n in which the slower arm read slower."""
    return sum(1 for s, f in zip(slow[:n], fast[:n]) if s > f)


def report(points, place, times, pairs, planted):
    """Points of one place: the control, each slower arm against the base, and win counts over 9/11/16 rounds."""
    points.append(kb.point(place, times["gemm"], times["gemm again"], labels=("gemm", "gemm again"),
                           control=True, line=143))
    for slow, gap in [("gemm again", 0.0), ("gemm, other tensors", 0.0)] + pairs:
        if slow != "gemm again":
            # the statement's premise: an arm 2%+ slower is told apart; below 2% kbcheck names no winner.
            # only planted gaps are known in advance; the m+ arms' gaps are whatever they read
            claim = ("a" if gap >= 0.02 else None) if planted else None
            points.append(kb.point(place, times["gemm"], times[slow], labels=("gemm", slow),
                                   claim=claim, line=143, nominal_gap=gap))
        for n_trials in (9, 11, 16):
            points.append(kb.value({**place, "slower_arm": slow, "trials": n_trials},
                                   [float(wins(times[slow], times["gemm"], n_trials))],
                                   what=f"rounds of {n_trials} in which {slow} read slower than gemm (one per run)",
                                   unit="wins", line=143))
    # line 139: across processes, does the min of N move less than the median of N? one value per run
    for label in ("gemm", pairs[1][0]):
        for stat, fn in (("min", min), ("median", statistics.median)):
            points.append(kb.value({**place, "arm_label": label, "estimator": stat}, [fn(times[label])],
                                   what=f"{stat} of 16 readings of {label} (one per run)", line=139))
    slow = pairs[1][0]
    ratio = math.exp(statistics.fmean(math.log(s / f) for s, f in zip(times[slow], times["gemm"])))
    points.append(kb.value({**place, "estimator": "paired ratio", "arm_label": f"{slow} / gemm"}, [ratio],
                           what="paired geometric-mean ratio (one per run)", unit="ratio", line=139))
    points.append(kb.value({**place, "estimator": "min ratio", "arm_label": f"{slow} / gemm"},
                           [min(times[slow]) / min(times["gemm"])],
                           what="ratio of the mins (one per run)", unit="ratio", line=139))


def sleep_place(points, n, k, m):
    """Planted gaps: the GEMM, then a torch.cuda._sleep kernel sized to add 0.3%, 1%, 3% of the GEMM's time."""
    import torch

    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
    case = task.cases[0]
    m = int(kb._case_axes(case)["m"])
    call = task.api_call(case)
    gemm = task.contract.baseline.baseline
    place = {"op": "gemm", "n": n, "k": k, "m": m, "arms": "hipBLASLt bf16 baseline, + sleep kernel"}
    # calibration on the same ruler: the sleep kernel has a floor (~4.3 us), so fit floor and slope
    c1, c2 = 20000, 400000
    cal = kb.time_arms(task, {"gemm": lambda: gemm(**call), "s1": lambda: torch.cuda._sleep(c1),
                              "s2": lambda: torch.cuda._sleep(c2)}, rounds=4)
    base_us = statistics.median(cal["gemm"])
    t1, t2 = statistics.median(cal["s1"]), statistics.median(cal["s2"])
    slope = (t2 - t1) / (c2 - c1)
    other_call = task.api_call(case)  # the same values on a second allocation
    arms = {"gemm": lambda: gemm(**call), "gemm again": lambda: gemm(**call),
            "gemm, other tensors": lambda: gemm(**other_call)}
    pairs = []
    for gap in GAPS:
        cycles = max(1, int(round(c1 + (gap * base_us - t1) / slope)))
        label = f"gemm + sleep {gap:.1%}"
        arms[label] = (lambda c=cycles: (gemm(**call), torch.cuda._sleep(c)))
        pairs.append((label, gap))
    times = {label: kb._at_case(v, case) for label, v in kb.time_arms(task, arms, rounds=16).items()}
    report(points, place, times, pairs, planted=True)
    return base_us


def m_place(points, n, k, m, extra_m):
    """Real small gaps: the same GEMM at a few more rows (more work, maybe another tile count or solution)."""
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
    case = task.cases[0]
    m = int(kb._case_axes(case)["m"])
    gemm = task.contract.baseline.baseline
    call = task.api_call(case)
    other_call = task.api_call(case)  # the same values on a second allocation
    arms = {"gemm": lambda: gemm(**call), "gemm again": lambda: gemm(**call),
            "gemm, other tensors": lambda: gemm(**other_call)}
    pairs = []
    for dm in extra_m:
        other = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m + dm}]))
        more = other.api_call(other.cases[0])
        label = f"gemm at m+{dm}"
        arms[label] = (lambda c=more: gemm(**c))
        pairs.append((label, dm / m))
    place = {"op": "gemm", "n": n, "k": k, "m": m, "arms": "hipBLASLt bf16 baseline, same GEMM at more rows"}
    times = {label: kb._at_case(v, case) for label, v in kb.time_arms(task, arms, rounds=16).items()}
    report(points, place, times, pairs, planted=False)


def run():
    points = []
    for n_a, claimed in ((2, 0.167), (3, 0.05), (4, 0.014), (5, None), (6, None)):
        p = permutation_floor(n_a, n_a)
        points.append(kb.value({"op": "statistics", "design": f"{n_a} vs {n_a} two-sample permutation, one-sided"},
                               [p], what="smallest attainable p", claimed=claimed, unit="p", tolerance_pct=5.0,
                               line=136))
        points.append(kb.value({"op": "statistics", "design": f"{n_a} vs {n_a} two-sample permutation, two-sided"},
                               [min(1.0, 2 * p)], what="smallest attainable p", unit="p", line=136))
        points.append(kb.value({"op": "statistics", "design": f"{n_a} paired rounds, sign-flip, one-sided"},
                               [0.5 ** n_a], what="smallest attainable p", unit="p", line=136))
    base = sleep_place(points, 16384, 16384, 8192)
    m_place(points, 4096, 7168, 2048, (8, 32, 64))
    m_place(points, 1024, 7168, 64, (8, 16, 64))
    return {"points": points,
            "finding": f"planted gaps (sleep kernel after a {base:.0f} us GEMM) and real ones (m+8/32/64 on 96 us "
                       "and 8 us GEMMs): win counts over 9/11/16 paired rounds per run against an A-vs-A control"}
