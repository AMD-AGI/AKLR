"""gemm/measurement.md §6 "Apparatus traps", lines 165, 167, 171 (E22, E23, E39, E40).

165: "Do not trust an arm's first read at a single repetition. On an attention kernel such a read was +15% on a
      +-0.2% ruler; that run also dumped its IR, so the two causes are not separated."
167: "Keep the host out of the GPU window. Time R consecutive calls inside one event pair; a synchronize per call
      puts Python into the measurement (on a grouped GEMM, 650 TF/s read for ~1150 real)."
171: "One call per CUDA/HIP graph reads the launch floor for a kernel shorter than it (5.4 us for spin kernels of up to
      2 us; from 4 us up it added 1.1-1.4 us). Read torch.cuda.current_stream() inside the captured closure, or pass
      it as torch.cuda.graph(g, stream=...): kernels launched on a stream read before capture run during capture and
      the graph replays nothing (0.22 us per call, only an empty-graph warning)."

These statements are about rulers other than AKLR's, so the check builds them, inside kbcheck's card and quiet
blocks (nothing else on the GPU during a reading, one quiet block per reading):
  * event ruler: torch.cuda.Event pair, no cache flush, warm.
  * 171: a one-call graph replayed 100 times inside one event pair, per call, against a 100-call graph replayed
    once, per call (E39's design); kernel = one-wave Triton spin on s_memrealtime for d us (spin/spin.py).
  * 171 (E40): 20 launches of a counter kernel captured in torch.cuda.graph; the device counter tells how many ran
    during capture and how many per replay.
  * 167: torch.mm (hipBLASLt) at three sizes, with and without 300 us of Python in the wrapper before the launch:
    R=50 calls inside one event pair, against an event pair plus synchronize per call (mean of 50).
  * 165: in a fresh process, a FlyDSL GEMM's (and torch.mm's) first single-call event read right after its first
    (compiling) call, against the following single-call reads; and the first AKLR-ruler reading against later ones.
"""
import sys; sys.path.insert(0, "/exp")
import os, time, warnings
import kbcheck as kb

META = {"order": "gemm__measurement__06_6_apparatus_traps", "page": "gemm/measurement.md", "statements": [165, 167, 171]}
HERE = os.path.dirname(os.path.abspath(__file__))
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/83ba6c53658c6b24.json"


def _ev_once(fn):
    import torch
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record(); fn(); e1.record(); e1.synchronize()
    return e0.elapsed_time(e1) * 1000.0


def first_read(points, task):
    import torch, statistics
    # FlyDSL delivered GEMM, built in this process, never called before
    kern = kb.load_impl(T)
    case = [c for c in task.cases if c == "m=512"][0]
    call = task.kernel_call(case)
    with kb.card():
        kern.run(**call); torch.cuda.synchronize()       # the build
        with kb.quiet():
            first = _ev_once(lambda: kern.run(**call))
            rest = [_ev_once(lambda: kern.run(**call)) for _ in range(15)]
    points.append(kb.value({"op": "gemm", "m": 512, "n": 6144, "k": 16384, "kernel": "FlyDSL 83ba6c53",
                            "ruler": "event pair, 1 call, warm"},
                           [100.0 * (first / statistics.median(rest) - 1.0)], unit="%", line=165,
                           what="first single-call read after the build, over the median of the next 15",
                           claimed=15.44))
    points.append(kb.value({"op": "gemm", "m": 512, "n": 6144, "k": 16384, "kernel": "FlyDSL 83ba6c53",
                            "ruler": "event pair, 1 call, warm"}, rest, what="single-call read, calls 2-16",
                           unit="us", line=165))
    # AKLR's ruler: its first reading (the profiler warm-up kbcheck normally throws away) against the next 8
    clock = task.clock()
    with kb.card():
        reads = []
        for _ in range(6):
            with kb.quiet():
                reads.append(clock.graph_reading(lambda: kern.run(**call)) * 1000.0)
    points.append(kb.value({"op": "gemm", "m": 512, "n": 6144, "k": 16384, "kernel": "FlyDSL 83ba6c53",
                            "ruler": "AKLR graph timer"},
                           [100.0 * (reads[0] / statistics.median(reads[1:]) - 1.0)], unit="%", line=165,
                           what="first AKLR reading in the process, over the median of the next 5"))


def graph_floor(points, task):
    import torch, statistics
    sys.path.insert(0, os.path.join(HERE, "spin"))
    import spin as sp
    out = torch.zeros(1, dtype=torch.int64, device="cuda")
    with kb.card():
        for d in (0, 1, 2, 4, 8, 32, 64):
            sp.spin(out, d); torch.cuda.synchronize()
            g1, g100 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(g1):
                sp.spin(out, d)
            with torch.cuda.graph(g100):
                for _ in range(100):
                    sp.spin(out, d)
            one, hundred = [], []
            with kb.quiet():  # one quiet block per d: ten paired readings inside it
              for r in range(10):
                if True:
                    g1.replay(); g100.replay(); torch.cuda.synchronize()
                    e = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                    order = (0, 1) if r % 2 == 0 else (1, 0)
                    for which in order:
                        if which == 0:
                            e[0].record()
                            for _ in range(100):
                                g1.replay()
                            e[1].record()
                        else:
                            e[2].record(); g100.replay(); e[3].record()
                    torch.cuda.synchronize()
                    one.append(e[0].elapsed_time(e[1]) * 10.0)        # ms / 100 calls -> us per call
                    hundred.append(e[2].elapsed_time(e[3]) * 10.0)
            place = {"op": "graph_launch", "spin_us": d, "ruler": "event pair over graph replays"}
            points.append(kb.point(place, hundred, one, labels=("100 calls in one graph", "one call per graph"),
                                   claim="a" if d <= 8 else None, line=171, original=d in (0, 2, 4, 64)))
            points.append(kb.value(place, one, what="one call per graph, us per call", line=171,
                                   claimed=5.4 if d <= 2 else None))
            points.append(kb.value(place, [x - y for x, y in zip(one, hundred)], line=171,
                                   what="one-call-graph minus 100-call-graph, us per call",
                                   claimed=1.25 if d >= 4 else None, tolerance_pct=20.0))
            if d == 4:
                points.append(kb.point(place, hundred, hundred, labels=("100-call graph", "100-call graph (same)"),
                                       control=True, line=171))
        # the same spin kernels on AKLR's ruler
        clock = task.clock()
        for d in (0, 2, 8):
            reads = []
            for _ in range(3):
                with kb.quiet():
                    reads.append(clock.graph_reading(lambda: sp.spin(out, d)) * 1000.0)
            points.append(kb.value({"op": "graph_launch", "spin_us": d, "ruler": "AKLR graph timer"}, reads,
                                   what="AKLR ruler reading of a d-us spin kernel", line=171))


def stream_trap(points):
    import torch
    sys.path.insert(0, os.path.join(HERE, "spin"))
    import spin as sp
    ctr = torch.zeros(1, dtype=torch.int32, device="cuda")
    sp.count(ctr); torch.cuda.synchronize()
    side = torch.cuda.Stream()
    before_default = torch.cuda.current_stream()
    with kb.card():
        for how in ("stream read inside closure", "stream= passed, launched on it", "default stream read before capture",
                    "side stream read before capture"):
            ctr.zero_(); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            err = None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    if how == "stream read inside closure":
                        with torch.cuda.graph(g):
                            s = torch.cuda.current_stream()
                            with torch.cuda.stream(s):
                                for _ in range(20):
                                    sp.count(ctr)
                    elif how == "stream= passed, launched on it":
                        with torch.cuda.graph(g, stream=side):
                            with torch.cuda.stream(side):
                                for _ in range(20):
                                    sp.count(ctr)
                    else:
                        s = before_default if how.startswith("default") else side
                        with torch.cuda.graph(g):
                            with torch.cuda.stream(s):
                                for _ in range(20):
                                    sp.count(ctr)
                except Exception as e:  # noqa: BLE001 - the error is the reading
                    err = f"{type(e).__name__}: {e}"[:200]
            torch.cuda.synchronize()
            during = int(ctr.item())
            per = None
            if err is None:
                ctr.zero_(); torch.cuda.synchronize()
                for _ in range(7):
                    g.replay()
                torch.cuda.synchronize()
                per = int(ctr.item()) / 7.0
            place = {"op": "graph_capture", "stream": how}
            extra = {"error": err, "warnings": [str(w.message)[:120] for w in caught][:3]}
            good = "inside" in how or "passed" in how
            points.append(kb.value(place, [float(during)], unit="kernels", line=171,
                                   what="counter kernels run during capture (of 20; statement: 0 when the stream is "
                                        "read inside or passed, 20 when read before)",
                                   claimed=None if good else 20.0, **extra))
            if per is not None:
                points.append(kb.value(place, [per], unit="kernels", line=171,
                                       what="counter kernels run per replay (of 20; statement: 20 when the stream is "
                                            "read inside or passed, 0 when read before)",
                                       claimed=20.0 if good else None, **extra))


def host_window(points, task):
    import torch
    g = torch.Generator(device="cuda").manual_seed(0)
    with kb.card():
        for M, N, K in ((256, 256, 1024), (1024, 4096, 4096), (4096, 8192, 8192)):
            a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=g)
            b = torch.randn(N, K, device="cuda", dtype=torch.bfloat16, generator=g)
            y = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
            for host_us in (0, 300):
                def fn():
                    if host_us:
                        t = time.perf_counter() + host_us * 1e-6
                        while time.perf_counter() < t:
                            pass
                    torch.mm(a, b.t(), out=y)
                for _ in range(5):
                    fn()
                torch.cuda.synchronize()
                batched, synced = [], []
                with kb.quiet():  # one quiet block per place: ten paired readings inside it
                  for r in range(10):
                    if True:
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                        for _ in range(50):
                            fn()
                        e1.record(); e1.synchronize()
                        batched.append(e0.elapsed_time(e1) * 1000.0 / 50)
                        tot = 0.0
                        for _ in range(50):
                            s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            s0.record(); fn(); s1.record(); torch.cuda.synchronize()
                            tot += s0.elapsed_time(s1) * 1000.0
                        synced.append(tot / 50)
                place = {"op": "gemm", "m": M, "n": N, "k": K, "kernel": "hipBLASLt torch.mm", "host_us_in_wrapper": host_us}
                points.append(kb.point(place, batched, synced,
                                       labels=("50 calls in one event pair", "event pair + synchronize per call"),
                                       claim="a", line=167))
                if host_us == 0:
                    reads = []
                    clock = task.clock()
                    for _ in range(3):
                        with kb.quiet():
                            reads.append(clock.graph_reading(fn) * 1000.0)
                    points.append(kb.value(place, reads, what="AKLR graph timer (cold cache)", line=167))


def run():
    task = kb.Task(kb.schema_text(T, workloads=[{"m": 512}]))
    points = []
    first_read(points, task)
    graph_floor(points, task)
    stream_trap(points)
    host_window(points, task)
    return {"points": points, "finding": "rulers other than AKLR's: first reads, graph launch floor, capture stream, host in the event window"}
