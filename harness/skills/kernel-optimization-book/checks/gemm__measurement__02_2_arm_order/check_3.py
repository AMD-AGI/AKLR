"""gemm/measurement.md, section "2. Arm order", line 71 (no evidence cited):

  "One process per arm (whole-score or kernel A/B): `A B`, or `A B A B` for more confidence. No palindromes
   (`A B B A`): with the same four runs, `A B A B` read as two brackets ... cancels a steady drift between processes
   as well ... The mean of the A runs against the mean of the B runs leaves B one slot of it."

The statement rests on a steady drift between consecutive processes. This check looks for one: eight fresh
processes in a row, each one arm (the SAME delivered kernel, so every gap is the apparatus), each reading AKLR's
graph timer 8 times (child_one_arm.py). It reports the per-process medians, the odd processes against the even
ones (what `A B A B` read as two means is exposed to: B one slot later), each process against the mean of its two
neighbours (the bracket reading), and in every window of four consecutive processes the outer two against the inner two (the palindrome's
means; the five windows overlap).
The parent holds the card (kb.take_gpu) and is idle while a child reads.
"""
import json
import os
import statistics
import subprocess
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__02_2_arm_order", "page": "gemm/measurement.md", "statements": [71]}

HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json"
N_PROC = 8


def run():
    kb.take_gpu()
    place = {"op": "gemm", "n": 6288, "k": 7168, "m": 8192, "dtype": "fp8_per_tensor"}
    medians, all_readings = [], []
    for _ in range(N_PROC):
        out = subprocess.run([sys.executable, os.path.join(HERE, "child_one_arm.py"), GEMM, "m", "8192"],
                             capture_output=True, text=True, timeout=300)
        line = [x for x in out.stdout.splitlines() if x.startswith("READINGS ")]
        if not line:
            raise RuntimeError(out.stderr[-2000:])
        readings = json.loads(line[-1][9:])
        all_readings.append(readings)
        medians.append(statistics.median(readings))
    points = []
    odd, even = medians[0::2], medians[1::2]
    points.append(kb.point({**place, "processes": "odd vs even (A B A B as means)"}, odd, even,
                           labels=("same kernel, processes 1,3,5,7", "same kernel, processes 2,4,6,8"),
                           claim="tie", line=71, control=True))
    mid = medians[1:-1]
    nb = [(medians[i - 1] + medians[i + 1]) / 2 for i in range(1, N_PROC - 1)]
    points.append(kb.point({**place, "processes": "each vs mean of neighbours (bracket)"}, nb, mid,
                           labels=("same kernel, mean of neighbouring processes", "same kernel, middle process"),
                           claim="tie", line=71))
    pal_a = [(medians[i] + medians[i + 3]) / 2 for i in range(N_PROC - 3)]
    pal_b = [(medians[i + 1] + medians[i + 2]) / 2 for i in range(N_PROC - 3)]
    points.append(kb.point({**place, "processes": "A B B A as means, every window of 4 processes"}, pal_a, pal_b,
                           labels=("same kernel, outer processes of A B B A", "same kernel, inner processes of A B B A"),
                           claim="tie", line=71))
    first = medians[0]
    slope = statistics.linear_regression(range(N_PROC), medians).slope / statistics.fmean(medians) * 100
    points.append(kb.value({**place, "processes": "drift per process"}, [slope], what="linear drift of the "
                           "per-process median, % per process", unit="%", claimed=None, line=71))
    points.append(kb.value({**place, "processes": "spread between processes"},
                           [100 * (max(medians) - min(medians)) / statistics.median(medians)],
                           what="max-min of the 8 per-process medians, % of median", unit="%", line=71))
    return {"points": points, "medians_us": medians, "readings_us": all_readings,
            "finding": f"8 consecutive processes of one kernel: medians {[round(m, 2) for m in medians]} us, "
                       f"linear drift {slope:+.3f}%/process"}
