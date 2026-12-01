"""gemm/measurement.md section 1, "Pick the ruler for the effect size".

line 32: "One process, two module instances, arms interleaved per rep ... cancels drift, clocks, allocator state ...
  effects of 0.1-2% that live in the loaded file. (E1, E2) A-vs-A read -0.009% (geomean) here with the machine idle
  ..., while the same code read 0.61% apart over five runs of the one-process-per-arm scorer"
line 39: "Cross-process comparisons of effects under ~3% are unreliable: (E3, E4) the same comparison read +1.66% in one
  pair of processes and -2.2% in another; a bit-identical control cell ... drifted 2.6% in an hour. Bracket each
  candidate with a fresh baseline (A B A) instead of reusing one from earlier."
line 47: the per-kernel CUDA-graph timer, "a kernel reads at least about 4 us" through the tracer.

The MXFP4 training GEMM and grouped MoE GEMM of E1-E4 are not on this machine; the relation (in-process paired
A-vs-A floor vs. the spread of the same code across fresh processes, and an A-vs-B ratio read in-process vs. across
processes) is measured on delivered bf16 FlyDSL GEMMs n=1024 k=7168 on kbcheck's graph timer.
"""
import json, os, statistics, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__01_1_pick_the_ruler_for_the_effect_size", "page": "gemm/measurement.md",
        "statements": [32, 39, 47]}
HERE = Path(__file__).resolve().parent
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/"
RING = IMPLS + "339a1e8f35d37e20.json"     # tuned for m 1..128
BIG = IMPLS + "81bbced6d486e469.json"      # tuned for m 256..1024
AXES = {"n": 1024, "k": 7168}
# (arm A, arm B) per place; B is the aiter baseline (hipBLASLt / aiter bf16 GEMM, on its own tensors)
PAIRS = {"m=8": (RING, "baseline"), "m=256": (BIG, "baseline"), "m=1024": (RING, "baseline")}
NAME = {RING: "FlyDSL ring 339a (m<=128 table)", BIG: "FlyDSL 81bb (m 256-1024 table)",
        "baseline": "aiter baseline GEMM"}


def place(case, **extra):
    return {"op": "gemm", **AXES, "m": int(case.split("=")[1]), **extra}


def one_process(role):
    """A fresh process timing arm A (role 0) or arm B (role 1) alone at every place: {case: median us}."""
    spec = {"template": RING, "axes": AXES, "cases": {c: p[role] for c, p in PAIRS.items()}, "readings": 12}
    text = subprocess.run([sys.executable, str(HERE / "one_arm.py"), json.dumps(spec)], check=True,
                          capture_output=True, text=True, timeout=400).stdout
    return json.loads(text.strip().splitlines()[-1])


def run():
    points = []
    task = kb.Task(kb.schema_text(RING, axes=AXES, workloads=[{"m": int(c.split("=")[1])} for c in PAIRS]))
    loaded = {p: kb.load_impl(p) for p in (RING, BIG)}
    # two module instances of the same source, loaded from two folders (the in-process A-vs-A of line 32)
    twin = {}
    for case in task.cases:
        path = PAIRS[case][0]
        if path not in twin:
            twin[path] = (kb.load_dir(kb.unpack_impl(path)), kb.load_dir(kb.unpack_impl(path)))
    for case in task.cases:
        a, b = PAIRS[case]
        for label, run_ in (("A", loaded[a].run), ("A1", twin[a][0].run), ("A2", twin[a][1].run)):
            acc = kb.accuracy(task, run_, case)
            print(case, label, acc, flush=True)
    # cross-process: four fresh processes, A B A B, before the in-process readings
    procs = [one_process(r) for r in (0, 1, 0, 1)]
    for case in task.cases:
        a, b = PAIRS[case]
        t = kb.time_kernels(task, case, {"inst1": twin[a][0].run, "inst2": twin[a][1].run, "A": loaded[a].run},
                            baseline=True)
        t["B"] = t["baseline"]
        points.append(kb.point(place(case, ruler="in-process, two module instances"), t["inst1"], t["inst2"],
                               labels=(f"{NAME[a]} module instance 1", f"{NAME[a]} module instance 2"),
                               claim="tie", control=True, line=32))
        inproc = kb.point(place(case, ruler="in-process paired"), t["A"], t["B"], labels=(NAME[a], NAME[b]), line=39)
        points.append(inproc)
        A1, B1, A2, B2 = (p[case] for p in procs)
        pc = place(case, ruler="one process per arm")
        # same code, two fresh processes (line 32's 0.61%, line 39's 2.6%)
        points.append(kb.value(pc, [100.0 * abs(A2 / A1 - 1.0), 100.0 * abs(B2 / B1 - 1.0)],
                               what="|same-code gap| between two fresh processes, %", unit="%", claimed=0.61,
                               tolerance_pct=1000.0, line=32))
        # A-vs-B read across processes, against the in-process paired ratio (B over A)
        r_in = inproc["ratio"]
        crossed = [B1 / A1, B1 / A2, B2 / A2]
        points.append(kb.value(pc, [100.0 * (r / r_in - 1.0) for r in crossed],
                               what="cross-process B/A ratio minus in-process paired ratio, % (single pairs A B, B A, A B)",
                               unit="%", line=39))
        points.append(kb.value(pc, [100.0 * (B1 / ((A1 + A2) / 2) / r_in - 1.0)],
                               what="bracketed A B A ratio minus in-process paired ratio, %", unit="%", line=39))
        points.append(kb.value(pc, [100.0 * (B2 / A1 / r_in - 1.0)],
                               what="ratio of B against a baseline from two processes earlier minus in-process ratio, %",
                               unit="%", line=39))
        points.append(kb.value(place(case, ruler="in-process paired"), [100.0 * (r_in - 1.0)],
                               what="in-process B over A gap, %", unit="%", line=39))
    # line 47: the tracer floor -- the smallest GEMM the baseline runs
    tiny = kb.Task(kb.schema_text(RING, axes={"n": 128, "k": 128}, workloads=[{"m": 1}]))
    points.append(kb.value({"op": "gemm", "n": 128, "k": 128, "m": 1, "arm": "aiter baseline"},
                           kb.time_baseline(tiny, "m=1", readings=8), what="graph-timer reading of a tiny GEMM",
                           claimed=4.0, tolerance_pct=25.0, line=47))
    return {"points": points, "finding": "see points"}
