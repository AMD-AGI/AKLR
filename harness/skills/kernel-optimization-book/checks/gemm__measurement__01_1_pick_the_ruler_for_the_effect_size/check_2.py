"""gemm/measurement.md section 1, lines 32 and 39, past the MALL: the same code (aiter's baseline bf16 GEMM) read
in one process on two allocations of the inputs (arms interleaved per round) and in four fresh processes, at a
weight of 512 MiB (n=16384, k=16384, m=64: B is twice the 256 MiB MALL; check_1's B is 14 MiB).
line 32: "... A-vs-A read -0.009% (geomean) here ..., while the same code read 0.61% apart over five runs of the
  one-process-per-arm scorer" (E1, E2); line 39: "a bit-identical control cell ... drifted 2.6% in an hour" (E4).
"""
import json, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__01_1_pick_the_ruler_for_the_effect_size", "page": "gemm/measurement.md",
        "statements": [32, 39]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
AXES = {"n": 16384, "k": 16384}
CASE = "m=64"


def run():
    points = []
    spec = {"template": TEMPLATE, "axes": AXES, "cases": {CASE: "baseline"}, "readings": 12}
    procs = []
    for _ in range(4):
        text = subprocess.run([sys.executable, str(HERE / "one_arm.py"), json.dumps(spec)], check=True,
                              capture_output=True, text=True, timeout=400).stdout
        procs.append(json.loads(text.strip().splitlines()[-1])[CASE])
    task = kb.Task(kb.schema_text(TEMPLATE, axes=AXES, workloads=[{"m": 64}]))
    function = task.contract.baseline.baseline
    call1, call2 = task.api_call(CASE), task.api_call(CASE)       # two allocations of the same inputs
    t = kb.time_arms(task, {"alloc1": lambda: function(**call1), "alloc2": lambda: function(**call2)})
    place = {"op": "gemm", **AXES, "m": 64}
    points.append(kb.point({**place, "ruler": "in-process, two allocations"}, kb._at_case(t["alloc1"], CASE),
                           kb._at_case(t["alloc2"], CASE), labels=("aiter baseline GEMM, allocation 1",
                           "aiter baseline GEMM, allocation 2"), claim="tie", control=True, line=32))
    gaps = [100.0 * abs(procs[i + 1] / procs[i] - 1.0) for i in range(3)]
    points.append(kb.value({**place, "ruler": "one process per arm"}, gaps,
                           what="|same-code gap| between two fresh processes, %", unit="%", claimed=0.61,
                           tolerance_pct=1000.0, line=32))
    points.append(kb.value({**place, "ruler": "one process per arm"}, procs, what="per-process median, us", line=39))
    return {"points": points, "finding": "same-code spread in-process vs across processes at a 512 MiB weight"}
