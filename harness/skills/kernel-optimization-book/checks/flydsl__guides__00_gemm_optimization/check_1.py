"""flydsl/guides.md, section gemm-optimization, line 35 (no evidence cited):
"§8.3 Memory-Bound vs Compute-Bound: instead of the rule "M <= 512 -> memory-bound", compute the intensity for the
shape: on gfx950 the ridge sits nearer M ~ 300, and only when N and K are much larger than M (../gemm/mainloop.md §9)."

Measured on the op's baseline (aiter's tuned GEMM, as AKLR calls it), cache flushed per call: the time t(m) of one
GEMM at a ladder of m, all m of a shape in one time_arms call so the rounds are paired. Below the ridge the time is
set by the weight read and barely moves with m (pair of m's: tie); above it, time grows with m (doubling m nearly
doubles t). Also reported: achieved TFLOP/s and TB/s per m (value points).
fp8 is not measured: its baseline (aiter's a8w8 bpreshuffle ck_tile module) JIT-builds for over 10 minutes.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__guides__00_gemm_optimization", "page": "flydsl/guides.md", "statements": [35]}

BF16 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k4096/8558eb8e9b001462.json"
RIDGE = 300

SHAPES = [  # (dtype, template, n, k, ladder of m)
    ("bf16", BF16, 8192, 8192, [64, 128, 256, 512, 1024, 2048]),
    ("bf16", BF16, 1024, 7168, [64, 128, 256, 512, 1024, 2048]),
    ("bf16", BF16, 16384, 16384, [128, 256, 512, 1024]),
]


def run():
    points = []
    notes = []
    for dtype, template, n, k, ladder in SHAPES:
        task = kb.Task(kb.schema_text(template, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ladder]))
        fn = task.contract.baseline.baseline
        arms = {}
        for case in task.cases:
            call = task.api_call(case)
            arms[case] = (lambda call=call: fn(**call))
        ctrl_case = task.cases[0]
        arms["control:" + ctrl_case] = arms[ctrl_case]
        times = kb.time_arms(task, arms, rounds=16)
        byte_a = 2
        ms = sorted(task.cases, key=lambda c: float(c.split("=")[1]))
        med = {}
        for case in ms:
            m = int(float(case.split("=")[1]))
            t = kb._at_case(times[case], case)
            place = {"op": "gemm", "dtype": dtype, "n": n, "k": k, "m": m}
            med[m] = kb.statistics.median(t)
            flops = 2.0 * m * n * k
            nbytes = m * k * byte_a + n * k * byte_a + m * n * 2
            points.append(kb.value(place, t, what=f"baseline GEMM time, {dtype}", line=35))
            points.append(kb.value(place, [flops / (x * 1e-6) / 1e12 for x in t], what="achieved TFLOP/s",
                                   unit="TFLOP/s", line=35))
            points.append(kb.value(place, [nbytes / (x * 1e-6) / 1e12 for x in t], what="achieved TB/s (min bytes)",
                                   unit="TB/s", line=35, intensity=flops / nbytes))
        for lo, hi in zip(ms, ms[1:]):
            mlo, mhi = int(float(lo.split("=")[1])), int(float(hi.split("=")[1]))
            place = {"op": "gemm", "dtype": dtype, "n": n, "k": k, "m": mhi, "m_from": mlo}
            # the statement: with N, K >> M, below M ~ 300 the GEMM is memory-bound (t flat in m: tie),
            # above it compute-bound (smaller m faster)
            big = n >= 8 * mhi and k >= 8 * mhi
            claim = None
            if big and mhi <= RIDGE:
                claim = "tie"
            elif mlo >= RIDGE:
                claim = "a"
            points.append(kb.point(place, times[lo], times[hi], labels=(f"m={mlo}", f"m={mhi}"),
                                   claim=claim, line=35))
        points.append(kb.point({"op": "gemm", "dtype": dtype, "n": n, "k": k, "m": int(float(ctrl_case.split("=")[1]))},
                               kb._at_case(times[ctrl_case], ctrl_case),
                               kb._at_case(times["control:" + ctrl_case], ctrl_case),
                               labels=("baseline", "baseline again"), control=True, line=35))
        notes.append(f"{dtype} n={n} k={k}: " + ", ".join(f"m={m}:{t:.1f}us" for m, t in med.items()))
    return {"points": points, "finding": "; ".join(notes)}
