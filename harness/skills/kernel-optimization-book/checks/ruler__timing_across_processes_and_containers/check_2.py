"""Ruler order ruler__timing_across_processes_and_containers (the test harness /exp/kbcheck.py), statement 4:

line 4: "For a bf16 GEMM pair (two delivered kernels or a delivered kernel and aiter at one shape) the same conditions
         move the ratio by less than 2%."

The control pair: the delivered FlyDSL bf16 GEMM gemm_n1024_k7168 (339a1e8f) and the op's aiter baseline, at
n=1024, k=7168 (B = 14 MiB: over the 4 MiB L2, under the 256 MiB MALL; a flush before each call), m = 1, 32, 128.
As check_1: each kernel on two copies of the same inputs, four arms in one time_arms call; points for the ruler's
pairing (kernel on copy 1, aiter on copy 2), both on one copy, and each kernel on copy 2 against copy 1 ('tie').
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import _probe as P  # noqa: E402  (imports kbcheck first)
import kbcheck as kb  # noqa: E402

META = {"order": "ruler__timing_across_processes_and_containers", "page": "(the test harness, /exp/kbcheck.py)",
        "statements": [4]}

MS = [1, 32, 128]
X, Y = "flydsl bf16 gemm (339a1e8f)", "aiter baseline"


def run():
    kernel = kb.load_impl(P.GEMM)
    task = P.gemm_task(MS)
    points, notes = [], []
    for case in task.cases:
        m = int(case.split("=")[1])
        place = {"op": "gemm", "n": 1024, "k": 7168, "m": m}
        acc = kb.accuracy(task, kernel.run, case)
        snr = min(v.get("snr_db", 0) for v in acc.values())
        if not snr >= 30.0:
            notes.append(f"{case}: accuracy {acc} below 30 dB, not timed")
            continue
        times, _ = P.read_case(task, case, kernel.run, X)
        points += P.points_of(place, times, X, Y, line=4, snr_db=snr)
    case = task.cases[1]
    (api1, call1), = P.copies(task, case, n=1)
    times = kb.time_arms(task, {"k": lambda: kernel.run(**call1), "k2": lambda: kernel.run(**call1)})
    points.append(kb.point({"op": "gemm", "n": 1024, "k": 7168, "m": 32}, times["k"], times["k2"],
                           labels=(X, f"{X}, 2nd label"), control=True, line=4))
    alloc = [p for p in points if p.get("place", {}).get("pairing") == "allocation"]
    worst = max(alloc, key=lambda p: abs(p["gap_pct"]))
    return {"points": points, "finding": (
        f"bf16 gemm: the same kernel on a second allocation reads at most {worst['gap_pct']:+.2f}% apart "
        f"({worst['labels'][0]}, m={worst['place']['m']}). " + " ".join(notes))}
