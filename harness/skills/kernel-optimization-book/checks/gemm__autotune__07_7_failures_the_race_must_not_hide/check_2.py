"""gemm/autotune.md, section 7.

Line 198 (unmarked): "A backend that raised once is disqualified for that shape. Do not retry it on later calls."
  Measured here: after a FlyDSL launch over the LDS limit (lds_ring/, 192 KiB, which returns without raising,
  see check_1), which candidate raises: the sticky hipErrorIllegalState is picked up by the next launch that
  checks hipGetLastError. A race that disqualifies "the backend that raised" then drops that next candidate.
  The candidates after it: the delivered in-limit FlyDSL ring, torch.matmul (hipBLASLt), aiter's baseline, a
  torch elementwise op. Each sequence starts with the error cleared (hipGetLastError).

Line 199 (E15): "A timing defect in the race can be load-bearing ... replaying the old timing (fixed order, min
  over 8 reps) on the compiled candidates gave the first-listed candidate a 2.3-2.4% discount".
  E15's kernels (Primus-Turbo MXFP4) are not on this machine. The relation the discount rests on (a race that
  times candidates in a fixed order, warm cache, no warm-up, min over 8 reps, favours the first-listed one) is
  measured on two IDENTICAL candidates (torch.matmul bf16, the op's baseline) at four GEMM shapes, so any ratio
  away from 1 is the race's bias. This is a ruler built inside the check, not AKLR's graph ruler: per call
  torch.cuda.Event around one launch, warm L2/MALL (no flush, as an autotune race runs), synchronize per call,
  inside kbcheck's card()+quiet() (the pad and the worker are stopped). Arm a = first-listed, b = second-listed;
  12 races (paired), each race giving min over 8 reps per candidate. Old race: fixed order, no warm-up. New race
  (as the KB prescribed in E15): 0.30 s wall-clock warm-up per candidate, order reversed each rep, the median
  of per-rep ratios."""
import ctypes
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = tempfile.mkdtemp(prefix="kb_lds_flydsl_")
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__autotune__07_7_failures_the_race_must_not_hide", "page": "gemm/autotune.md",
        "statements": [198, 199]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
RACES = 12  # races per shape and kind, paired
SHAPES = [(16, 4096, 4096), (64, 1024, 7168), (4096, 4096, 4096), (32768, 2880, 5120)]


def _hip():
    import torch
    for name in ("libamdhip64.so", str(Path(torch.__file__).parent / "lib" / "libamdhip64.so")):
        try:
            lib = ctypes.CDLL(name)
            lib.hipGetLastError.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    raise OSError("no libamdhip64")


def _blame(task, case, hip):
    import torch
    points, notes = [], []
    bad = kb.load_dir(HERE / "lds_ring")
    bad._SKW_CONFIG[64] = (8, 16, 6, 16, None, 1)  # 192 KiB of LDS
    good = kb.load_dir(HERE / "lds_ring")         # the delivered (4, 16, 6): 96 KiB
    call = task.kernel_call(case)
    api = task.api_call(case)
    a, b, out = call["a"], call["b"], torch.empty(64, 1024, dtype=torch.bfloat16, device="cuda")
    base = task.contract.baseline.baseline
    nexts = {"delivered FlyDSL ring (96 KiB)": lambda: good.run(**call),
             "torch.matmul (hipBLASLt)": lambda: torch.matmul(a, b.t(), out=out),
             "aiter baseline": lambda: base(**api),
             "torch elementwise (out.zero_)": lambda: out.zero_()}
    for name, fn in nexts.items():  # warm every candidate first, so no build happens inside the sequence
        fn()
    torch.cuda.synchronize()
    m = int(kb._case_axes(case)["m"])
    for name, fn in nexts.items():
        for first in ("over-limit ring (192 KiB)", "nothing"):
            hip.hipGetLastError()
            torch.cuda.synchronize()
            if first != "nothing":
                try:
                    bad.run(**call)
                except Exception:
                    pass
            try:
                fn()
                torch.cuda.synchronize()
                raised = 0
            except Exception:
                raised = 1
            hip.hipGetLastError()
            torch.cuda.synchronize()
            place = {"op": "gemm", "n": 1024, "k": 7168, "m": m, "dtype": "bf16", "candidate": name,
                     "launched_before": first}
            points.append(kb.value(place, kb._at_case([float(raised)], case),
                                   what="this innocent candidate raised (1/0)", unit="flag", line=198))
            notes.append(f"{name} after {first}: raised={raised}")
    # does the over-limit candidate fail again on a retry (is retrying ever useful)?
    fails = 0
    for _ in range(3):
        hip.hipGetLastError()
        call["out"].fill_(float("nan")) if "out" in call else None
        torch.cuda.synchronize()
        bad.run(**call)
        torch.cuda.synchronize()
        fails += int(hip.hipGetLastError() != 0)
    points.append(kb.value({"op": "gemm", "n": 1024, "k": 7168, "m": m, "dtype": "bf16",
                            "candidate": "over-limit ring (192 KiB)", "retries": 3},
                           kb._at_case([float(fails)], case), what="retries that failed again (of 3)",
                           unit="count", line=198))
    notes.append(f"over-limit retries failing: {fails}/3")
    return points, notes


def _race(fns, old: bool, reps=8):
    """One race of the candidates fns (list, in listed order): per-candidate min over reps (old) or the
    per-rep times (new). Event-timed, warm cache, synchronize per call."""
    import torch
    times = [[] for _ in fns]
    if not old:
        for fn in fns:
            t0 = time.time()
            while time.time() - t0 < 0.30:  # 0.30 s of wall clock, synchronized per call
                fn()
                torch.cuda.synchronize()
    for rep in range(reps):
        order = list(range(len(fns)))
        if not old and rep % 2:
            order.reverse()
        for i in order:
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            fns[i]()
            e1.record()
            e1.synchronize()
            times[i].append(e0.elapsed_time(e1) * 1000.0)
    return times


def _bias(hip):
    import torch
    points, notes = [], []
    for m, n, k in SHAPES:
        a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
        o1, o2 = torch.empty(m, n, dtype=torch.bfloat16, device="cuda"), torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        f1 = lambda: torch.matmul(a, b.t(), out=o1)
        f2 = lambda: torch.matmul(a, b.t(), out=o2)
        for _ in range(3):
            f1(); f2()
        torch.cuda.synchronize()
        for old in (True, False):
            first, second = [], []
            with kb.quiet():  # one block per shape and race kind (well under the pad's 240 s)
                races = [_race([f1, f2], old) for _ in range(RACES)]
            for t in races:
                if old:
                    first.append(min(t[0])); second.append(min(t[1]))
                else:  # the median of per-rep ratios, put on the first's scale: second = first * ratio
                    ratio = statistics.median(y / x for x, y in zip(t[0], t[1]))
                    first.append(statistics.median(t[0])); second.append(statistics.median(t[0]) * ratio)
            label = ("fixed order, no warm-up, min of 8" if old
                     else "0.30 s warm-up, order reversed each rep, median of per-rep ratios")
            place = {"op": "gemm", "m": m, "n": n, "k": k, "dtype": "bf16", "race": label,
                     "ruler": "event per call, warm cache"}
            points.append(kb.point(place, first, second,
                                   labels=(f"torch.matmul listed first ({label})", f"same torch.matmul listed second ({label})"),
                                   claim="a" if old else "tie", control=False, line=199))
            notes.append(f"{m}x{n}x{k} {'old' if old else 'new'}: first {statistics.median(first):.2f} us, "
                         f"second {statistics.median(second):.2f} us")
        del a, b, o1, o2
    return points, notes


def run():
    import torch
    hip = _hip()
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 64}]))
    case = task.cases[0]
    with kb.card():
        p1, n1 = _blame(task, case, hip)
        p2, n2 = _bias(hip)
    # the ruler's floor: AKLR's graph ruler, the op's baseline under two labels
    call = task.api_call(case)
    base = task.contract.baseline.baseline
    t = kb.time_arms(task, {"x": lambda: base(**call), "y": lambda: base(**call)})
    ctrl = kb.point({"op": "gemm", "n": 1024, "k": 7168, "m": int(kb._case_axes(case)["m"]), "dtype": "bf16"},
                    kb._at_case(t["x"], case), kb._at_case(t["y"], case),
                    labels=("aiter baseline", "aiter baseline, same arm"), control=True, line=199)
    return {"points": p1 + p2 + [ctrl], "finding": "; ".join(n1 + n2)}
