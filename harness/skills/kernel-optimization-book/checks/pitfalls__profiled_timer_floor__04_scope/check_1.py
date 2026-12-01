"""pitfalls/profiled_timer_floor.md, Scope, line 57 (unmarked; the page's E1-E5 stand behind it):
"The three timers measured here, on MI355X: a Kineto graph timer with queue profiling forced; CUDA-event timing of
back-to-back graph replays in a process that forces queue profiling; one kernel tracer built on rocprofiler-sdk,
without it. Another profiler-based timer may have another floor or none: time an empty kernel on it. Kernels and
baselines longer than about 5 us read as they do back to back. What a deployment's graph pays per call is the
back-to-back time, not the profiled reading."

A 256-workgroup Triton spin kernel (runtime loop count) and an empty kernel (one-element zero_) are read on four
rulers: (1) kbcheck's own ruler, AKLR's rocprofiler-sdk kernel tracer over graph replays with a cache flush before
each call; (2) back-to-back CUDA graph replay (200 calls, no flush) timed with CUDA events in a child process with
no tracer and no queue profiling: the reference, what a graph pays per call; (3) the same with
GPU_FORCE_QUEUE_PROFILING=1; (4) Kineto (torch.profiler) kernel durations of one replay of a 40-call graph with
GPU_FORCE_QUEUE_PROFILING=1; (5) the tracer of (1) with the cache flush taken out (bench_cudagraph's path
rebuilt here without flush_l2_cache), to tell the tracer's excess from the flush's. A 1-workgroup spin at two
lengths repeats (1) against (2) across the workgroup-count axis. Children run inside kbcheck's card and one quiet block per round."""
import os, subprocess, sys, json, random
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
META = {"order": "pitfalls__profiled_timer_floor__04_scope", "page": "pitfalls/profiled_timer_floor.md",
        "statements": [57]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
COUNTS = [0, 300, 600, 900, 1200, 1500, 1800, 2500, 6000]   # 0 = empty kernel; ~3.5 ns per iteration
ROUNDS = 12
REF = "back-to-back graph replay, CUDA events, no profiler"
RULERS = {
    "tracer": "rocprofiler-sdk kernel tracer over graph replays (kbcheck ruler)",
    "tracer_noflush": "rocprofiler-sdk kernel tracer over graph replays, no cache flush between calls",
    "b2b_forced": "back-to-back graph replay, CUDA events, GPU_FORCE_QUEUE_PROFILING=1",
    "kineto_forced": "Kineto kernel durations of a graph replay, GPU_FORCE_QUEUE_PROFILING=1",
}


def child(mode, forced, grid=256, counts=COUNTS):
    env = dict(os.environ)
    env.pop("GPU_FORCE_QUEUE_PROFILING", None)
    if forced:
        env["GPU_FORCE_QUEUE_PROFILING"] = "1"
    env["MODE"] = mode
    env["KBCHECK_NO_TRACER"] = "1"
    env["SPIN_GRID"] = str(grid)
    p = subprocess.Popen([sys.executable, str(HERE / "b2b.py"), *map(str, counts)], env=env, text=True,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError(f"child {mode} forced={forced} died")
        if line.strip() == "ready":
            return p


def read_child(p, counts=COUNTS):
    out = {n: [] for n in counts}
    for _ in range(ROUNDS):
        with kb.quiet():
            p.stdin.write("go\n"); p.stdin.flush()
            got = json.loads(p.stdout.readline())
        for n in counts:
            out[n].append(got[str(n)])
    p.stdin.write("stop\n"); p.stdin.flush(); p.wait(timeout=60)
    return out


def tracer_noflush(fn, calls=200, replays=10):
    """AKLR's bench_cudagraph with the L2/MALL flush taken out: the tracer's kernel time of fn, calls back to back
    in one graph, the median over the calls."""
    import statistics, uuid, torch
    from aklr.core.utils import testing as t
    t.kernel_tracer()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
        with t._kernel_bench_session() as (profiler, session):
            g = torch.cuda.CUDAGraph()
            prefix = f"aklr.{uuid.uuid4().hex}."
            with t.cuda_graph_without_gc(g, stream=stream):
                for i in range(calls):
                    with profiler.scope(f"{prefix}{i:08d}"):
                        fn()
            torch.cuda.synchronize()
            try:
                for _ in range(replays):
                    g.replay()
                torch.cuda.synchronize()
            finally:
                profiler.deactivate(session, flushing=True)
            times = [x / replays for x in t._collect_scope_times(profiler.get_data(session), prefix)]
    return statistics.median(times) * 1000.0


def run():
    from spin import Spin
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    s = Spin()
    arms = {str(n): s.arm(n) for n in COUNTS}
    arms["control_900"] = s.arm(900)
    kb.take_gpu()
    tracer = kb.time_arms(task, arms, rounds=ROUNDS)
    readings = {"tracer": {n: tracer[str(n)] for n in COUNTS}, "tracer_noflush": {n: [] for n in COUNTS}}
    for index in range(-1, ROUNDS):
        with kb.quiet():
            for n in random.Random(index).sample(COUNTS, k=len(COUNTS)):
                us = tracer_noflush(s.arm(n))
                if index >= 0:
                    readings["tracer_noflush"][n].append(us)
    # one workgroup instead of 256: the same rulers, tracer and back to back, at a short and a long spin
    one = {}
    for n in (300, 2500):
        f = lambda n=n: s.spin(n, grid=1)
        one[n] = kb.time_arms(task, {"tracer": f}, rounds=ROUNDS)["tracer"]
    for key, (mode, forced) in {"ref": ("events", False), "b2b_forced": ("events", True),
                                "kineto_forced": ("kineto", True)}.items():
        try:
            readings[key] = read_child(child(mode, forced))
        except Exception as error:  # noqa: BLE001
            readings[key] = None
            print(f"{key}: {error}", file=sys.stderr)
    points = [kb.point({"op": "timer_floor", "kernel": "spin", "spin_iters": 900, "ruler": RULERS["tracer"]},
                       tracer["900"], tracer["control_900"], labels=("tracer, spin 900", "tracer, spin 900 again"),
                       control=True, line=57)]
    ref = readings["ref"]
    for n in COUNTS:
        kernel = "empty zero_ of one element" if n == 0 else "256-workgroup spin"
        b2b_us = round(sorted(ref[n])[len(ref[n]) // 2], 2)
        place = {"op": "timer_floor", "kernel": kernel, "spin_iters": n}
        points.append(kb.value(dict(place, ruler=REF), ref[n], what="back-to-back time per call", line=57))
        for key, label in RULERS.items():
            r = readings.get(key)
            if r is None or any(x != x for x in r[n]):
                continue
            # the statement: below ~5 us the profiled ruler reads higher (b2b, arm a, 'faster'); above, the same
            claim = "a" if b2b_us < 4.5 else ("tie" if b2b_us > 5.5 else None)
            if key == "kineto_forced" or key == "b2b_forced":
                claim = claim if b2b_us < 4.5 or b2b_us > 5.5 else None
            points.append(kb.point(dict(place, ruler=label), ref[n], r[n], labels=(REF, label), claim=claim, back_to_back_us=b2b_us,
                                   original=(key == "tracer"), line=57))
    p1 = child("events", False, grid=1, counts=(300, 2500))
    ref1 = read_child(p1, counts=(300, 2500))
    for n in (300, 2500):
        b2b_us = round(sorted(ref1[n])[len(ref1[n]) // 2], 2)
        place = {"op": "timer_floor", "kernel": "1-workgroup spin", "spin_iters": n}
        claim = "a" if b2b_us < 4.5 else ("tie" if b2b_us > 5.5 else None)
        points.append(kb.point(dict(place, ruler=RULERS["tracer"]), ref1[n], one[n], labels=(REF, RULERS["tracer"]), back_to_back_us=b2b_us,
                               claim=claim, line=57))
    gaps = {key: {n: round(sorted(r[n])[len(r[n]) // 2] - sorted(ref[n])[len(ref[n]) // 2], 3) for n in COUNTS}
            for key, r in readings.items() if r is not None and key != "ref"}
    return {"points": points, "finding": f"median(ruler) - median(back-to-back) per spin count, us: {gaps}"}
