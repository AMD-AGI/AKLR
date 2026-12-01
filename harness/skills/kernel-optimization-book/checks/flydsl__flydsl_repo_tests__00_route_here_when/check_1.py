"""flydsl/flydsl_repo_tests.md, section "Route here when", line 42 (unmarked, no evidence):
"A kernel of your own is timed per `../gemm/measurement.md`, not by FlyDSL's own suites or `run_benchmark.sh`.
Its source cannot rely on importing `tests.*` either, which resolves only with a FlyDSL checkout on `PYTHONPATH`
(§1); copy what you need."

What decides the instruction: does FlyDSL's own timer (tests/test_common.py `run_perftest` at dd8373349, the
timer every tests/kernels harness and run_benchmark.sh use) read a kernel, and a kernel against its baseline,
the way AKLR's ruler (measurement.md: per-call CUDA-graph timer, cache flushed) does? The FlyDSL ruler is rebuilt
here as its FLYDSL_PERFTEST_USE_EVENTS=1 path: 3 warm-up calls, then 20 eager calls rotating over
min(20, cache-sized) deep copies of the call's arguments (all 20 here), one HIP event pair around the 20 calls,
time / 20. (Its default path reads the same 20 rotated eager calls through torch.profiler and averages device
kernel durations; launch gaps are then excluded.) No flush between calls. Readings are taken inside kbcheck's
card()/quiet(), one quiet block per round, kernel and baseline in shuffled order.
The `tests.*` half is checked by import: no FlyDSL checkout is on this machine, only the flydsl wheel.
"""
import copy
import importlib.util
import random
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__flydsl_repo_tests__00_route_here_when", "page": "flydsl/flydsl_repo_tests.md",
        "statements": [42]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
FLY = "FlyDSL run_perftest ruler, events path (eager, 20 rotated arg copies, no flush, host gaps in)"
FLYP = "FlyDSL run_perftest ruler, default profiler path (device kernel time of 20 rotated eager calls, no flush)"
AKLR = "AKLR graph ruler (flushed, per call)"


def fly_rounds(task, case, run, rounds=16, iters=20, warmup=3, profiler=False):
    import torch
    call = task.kernel_call(case)
    api = task.api_call(case)
    base = task.contract.baseline.baseline
    arms = {
        "kernel": (run, [copy.deepcopy(call) for _ in range(iters - 1)] + [call]),
        "baseline": (lambda **kw: base(**kw), [copy.deepcopy(api) for _ in range(iters - 1)] + [api]),
    }
    out = {"kernel": [], "baseline": []}
    with kb.card():
        for fn, rot in arms.values():
            for _ in range(warmup):
                fn(**rot[-1])
        torch.cuda.synchronize()
        for index in range(-1, rounds):
            with kb.quiet():
                for name in random.Random(f"fly:{index}").sample(list(arms), k=2):
                    fn, rot = arms[name]
                    for _ in range(warmup):
                        fn(**rot[-1])
                    torch.cuda.synchronize()
                    if profiler:
                        import torch.profiler as tpf
                        with tpf.profile(activities=[tpf.ProfilerActivity.CPU, tpf.ProfilerActivity.CUDA]) as prof:
                            for i in range(iters):
                                fn(**rot[i % len(rot)])
                            torch.cuda.synchronize()
                        device = sum(ev.self_device_time_total for ev in prof.events()
                                     if "CUDA" in str(ev.device_type))
                        reading = device / iters
                    else:
                        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        s.record()
                        for i in range(iters):
                            fn(**rot[i % len(rot)])
                        e.record()
                        e.synchronize()
                        reading = s.elapsed_time(e) / iters * 1000.0
                    if index >= 0:
                        out[name].append(reading)
    return {k: kb._at_case(v, case) for k, v in out.items()}


SHAPES = [({"n": 1024, "k": 7168}, [{"m": 1}, {"m": 32}, {"m": 256}, {"m": 2048}]),
          ({"n": 1024, "k": 1024}, [{"m": 1}, {"m": 256}])]


def run():
    points = []
    tests_import = importlib.util.find_spec("tests") is not None and \
        importlib.util.find_spec("tests.test_common") is not None
    kernel = kb.load_impl(TEMPLATE)
    notes = []
    for axes, workloads in SHAPES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes=axes, workloads=workloads))
        for case in task.cases:
            m = int(kb._case_axes(case)["m"])
            place = {"op": "gemm", "n": axes["n"], "k": axes["k"], "m": m}
            acc = kb.accuracy(task, kernel.run, case)
            notes.append(f"{axes} {case} acc {acc}")
            t = kb.time_kernels(task, case, {"delivered": kernel.run, "delivered_again": kernel.run}, baseline=True)
            f = fly_rounds(task, case, kernel.run)
            fp = fly_rounds(task, case, kernel.run, rounds=8, profiler=True)
            snr = {k: v.get("snr_db") if isinstance(v, dict) else v for k, v in acc.items()}
            points.append(kb.point(place, t["delivered"], t["baseline"],
                                   labels=("delivered FlyDSL GEMM, " + AKLR, "aiter baseline, " + AKLR), line=42,
                                   accuracy=str(snr)))
            points.append(kb.point(place, fp["kernel"], fp["baseline"],
                                   labels=("delivered FlyDSL GEMM, " + FLYP, "aiter baseline, " + FLYP), line=42))
            points.append(kb.point(place, fp["kernel"], t["delivered"][:8],
                                   labels=("delivered FlyDSL GEMM, " + FLYP, "same kernel, " + AKLR), line=42))
            points.append(kb.point(place, f["kernel"], f["baseline"],
                                   labels=("delivered FlyDSL GEMM, " + FLY, "aiter baseline, " + FLY), line=42))
            points.append(kb.point(place, f["kernel"], t["delivered"],
                                   labels=("delivered FlyDSL GEMM, " + FLY, "same kernel, " + AKLR), line=42))
            if m == 1 and axes["k"] == 7168:
                points.append(kb.point(place, t["delivered"], t["delivered_again"],
                                       labels=("delivered FlyDSL GEMM", "delivered FlyDSL GEMM again"),
                                       control=True, line=42))
    points.append(kb.value({"op": "any", "what": "import tests.test_common without a FlyDSL checkout"},
                           [1.0 if tests_import else 0.0], what="tests.* importable (1) or not (0)",
                           claimed=None, unit="bool", line=42))
    print("\n".join(notes))
    return {"points": points,
            "finding": "FlyDSL's run_perftest ruler vs AKLR's flushed graph ruler on a delivered bf16 FlyDSL GEMM "
                       "and its aiter baseline; tests.* import without a checkout: "
                       + ("resolves" if tests_import else "fails")}
