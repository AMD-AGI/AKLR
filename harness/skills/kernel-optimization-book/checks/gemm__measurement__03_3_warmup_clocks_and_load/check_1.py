"""gemm/measurement.md section 3 "Warmup, clocks and load", lines 93 and 99.

line 93 (E9, E42): "Warm up with real-shape load and check that a second pass matches the first. ... A minute-long
  warm-up is not a general requirement: after 5 minutes idle, with the process holding its context, hipBLASLt MXFP4
  and FP8 GEMMs ran within 1.6% of their steady rate from the first batch. Only the first ~20 ms of load after a
  pause read low (up to 10%; 15% at process start): discard those reads."
line 99 (E10): "On a power-capped kernel the first arm of a batch runs slow while the clock policy settles (on an
  attention kernel 0.9-1.7% slower at 3-4% lower sclk). Burn a throwaway arm first, or use the end-of-batch baseline."

Arms: hipBLASLt through torch (bf16 matmul 8192^3, FP8 e4m3 torch._scaled_mm 8192^3 as in E42, and a memory-bound
bf16 m=16 x N 7168 x K 7168). E9's FlyDSL MXFP4 training GEMM and E10's gpt-oss attention forward are not on this
machine.

Two rulers, both inside kbcheck's card and quiet blocks (pad and worker stopped):
  * "window": E42's kind of ruler. A CUDA graph of back-to-back calls (~1 ms, no cache flush) is replayed with an
    event pair around each replay, for 200 ms of continuous load, starting after a pause of P s (GPU idle, the
    process holding its context) or right after 300 ms of the same load (P=0). Reads starting in [0,20) ms and
    [20,50) ms are compared with the steady reads starting in [100,200) ms of the same series.
  * "graph": kbcheck's own reading (AKLR's bench_cudagraph: ~20 ms of calls captured, replayed 10 times, cache
    flushed per call), first reading after a 3 s pause against the next one.
Line 99 is measured on the graph ruler as a check uses it: every round is its own quiet block (the pad runs
between rounds, as in kb.time_arms), the same kernel read in 4 fixed slots; slot 1 against slot 4.
"""
import statistics, sys, time
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__03_3_warmup_clocks_and_load", "page": "gemm/measurement.md",
        "statements": [93, 99]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1280_k7168/67a621bfd7700a60.json"
REPS = 4


def make_kernels():
    import torch
    torch.manual_seed(0)
    out = {}
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    out["bf16 hipBLASLt m8192 n8192 k8192"] = ({"m": 8192, "n": 8192, "k": 8192, "dtype": "bf16"},
                                              lambda a=a, b=b: torch.matmul(a, b))
    a8 = a.to(torch.float8_e4m3fn)
    b8 = b.t().contiguous().to(torch.float8_e4m3fn).t()
    one = torch.ones((), device="cuda", dtype=torch.float32)
    out["fp8 hipBLASLt _scaled_mm m8192 n8192 k8192"] = (
        {"m": 8192, "n": 8192, "k": 8192, "dtype": "fp8_e4m3"},
        lambda: torch._scaled_mm(a8, b8, scale_a=one, scale_b=one, out_dtype=torch.bfloat16))
    x = torch.randn(16, 7168, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(7168, 7168, device="cuda", dtype=torch.bfloat16)
    out["bf16 hipBLASLt m16 n7168 k7168"] = ({"m": 16, "n": 7168, "k": 7168, "dtype": "bf16"},
                                            lambda x=x, w=w: torch.matmul(x, w))
    return out


def batch_graph(fn):
    """A CUDA graph of back-to-back calls of fn lasting ~1 ms; returns (graph, calls per replay)."""
    import torch
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); [fn() for _ in range(10)]; e1.record()
        torch.cuda.synchronize()
        per = max(1, min(500, int(1.0 / max(e0.elapsed_time(e1) / 10, 1e-4))))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(per):
                fn()
    torch.cuda.synchronize()
    g.replay(); torch.cuda.synchronize()  # the first replay uploads the graph
    e0.record(); [g.replay() for _ in range(20)]; e1.record()
    torch.cuda.synchronize()
    g.replay_ms = e0.elapsed_time(e1) / 20
    return g, per


def series(g, per, total_ms=200.0):
    """Replays of g back to back until total_ms of them have run, an event pair around each, synchronized every
    25 replays (a host gap of tens of us): [(start ms, us per call)]."""
    import torch
    out, t = [], 0.0
    while t < total_ms:
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(26)]
        ev[0].record()
        for i in range(25):
            g.replay()
            ev[i + 1].record()
        torch.cuda.synchronize()
        for i in range(25):
            dt = ev[i].elapsed_time(ev[i + 1])
            out.append((t, 1000.0 * dt / per))
            t += dt
    return out


def window(s, lo, hi):
    vals = [us for start, us in s if lo <= start < hi]
    if not vals:
        raise RuntimeError(f"no read starts in [{lo}, {hi}) ms of a {s[-1][0]:.1f} ms series")
    return statistics.fmean(vals)


def run():
    import torch
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1280, "k": 7168}, workloads=[{"m": 64}]))
    kb.take_gpu()
    # ---- process start: the very first load of this process (3 warm-up calls, as E42's calibration) ----
    with kb.card(), kb.quiet():
        kernels = make_kernels()
        first_label = "bf16 hipBLASLt m8192 n8192 k8192"
        shape, fn = kernels[first_label]
        g, per = batch_graph(fn)
        s = series(g, per)
        steady = window(s, 100, 200)
        start_first = s[0][1] / steady
        start_20 = window(s, 0, 20) / steady
    graphs = {label: batch_graph(fn) for label, (shape, fn) in kernels.items()}
    clock = task.clock()
    for label, (shape, fn) in kernels.items():  # builds and the profiler's warm-up, unrecorded
        clock.graph_reading(fn)
    torch.cuda.synchronize()
    base = lambda shape, **extra: {"op": "gemm", **shape, **extra}
    points.append(kb.value(base(kernels[first_label][0], ruler="window 1 ms event pairs", pause="process start"),
                           [start_first], what="first ~1 ms read over steady (time ratio)", claimed=1 / 0.854,
                           unit="x", line=93, original=False))
    points.append(kb.value(base(kernels[first_label][0], ruler="window 1 ms event pairs", pause="process start"),
                           [start_20], what="mean of reads in first 20 ms over steady (time ratio)", unit="x",
                           line=93, original=False))
    # ---- window ruler: pause P, then 200 ms of load ----
    conditions = [(first_label, 0.0), (first_label, 3.0), (first_label, 15.0),
                  ("fp8 hipBLASLt _scaled_mm m8192 n8192 k8192", 0.0),
                  ("fp8 hipBLASLt _scaled_mm m8192 n8192 k8192", 3.0),
                  ("bf16 hipBLASLt m16 n7168 k7168", 0.0), ("bf16 hipBLASLt m16 n7168 k7168", 3.0)]
    for label, pause in conditions:
        shape = kernels[label][0]
        g, per = graphs[label]
        steady, first, w20, w20_50, ctl_a, ctl_b = [], [], [], [], [], []
        with kb.card(), kb.quiet():
            for _ in range(REPS):
                if pause == 0.0:
                    series(g, per, 300.0)  # 300 ms of the same load right before
                else:
                    torch.cuda.synchronize()
                    time.sleep(pause)
                s = series(g, per)
                steady.append(window(s, 100, 200)); first.append(s[0][1])
                w20.append(window(s, 0, 20)); w20_50.append(window(s, 20, 50))
                ctl_a.append(window(s, 100, 150)); ctl_b.append(window(s, 150, 200))
        place = base(shape, ruler="window 1 ms event pairs, no flush", pause_s=pause)
        orig = "fp8" in label and pause > 0
        claim_first = "a" if pause > 0 else "tie"
        points.append(kb.point({**place, "reads": "first 1 ms batch"}, steady, first,
                               labels=("steady reads (100-200 ms)", "first 1 ms batch"), claim=claim_first,
                               line=93, original=orig))
        points.append(kb.point({**place, "reads": "0-20 ms"}, steady, w20,
                               labels=("steady reads (100-200 ms)", "reads 0-20 ms"), claim=claim_first,
                               line=93, original=orig))
        points.append(kb.point({**place, "reads": "20-50 ms"}, steady, w20_50,
                               labels=("steady reads (100-200 ms)", "reads 20-50 ms"), claim="tie",
                               line=93, original=orig))
        if pause == 0.0 and label == first_label:
            points.append(kb.point({**place, "reads": "100-150 vs 150-200 ms"}, ctl_a, ctl_b,
                                   labels=("steady reads 100-150 ms", "steady reads 150-200 ms"),
                                   control=True, line=93))
    # ---- kbcheck's graph ruler: first reading after a 3 s pause against the next ----
    for label, (shape, fn) in kernels.items():
        r1, r2 = [], []
        with kb.card(), kb.quiet():
            for _ in range(REPS):
                torch.cuda.synchronize()
                time.sleep(3.0)
                r1.append(1000.0 * clock.graph_reading(fn))
                r2.append(1000.0 * clock.graph_reading(fn))
        points.append(kb.point(base(shape, ruler="kbcheck graph reading", pause_s=3.0), r2, r1,
                               labels=("second graph reading", "first graph reading after 3 s idle"),
                               line=93))
    # ---- line 99: slot 1 of a round (right after the pad) against slot 4, graph ruler ----
    slots = {label: [[], [], [], []] for label in kernels}
    for r in range(6):
        for label, (shape, fn) in kernels.items():
            with kb.card(), kb.quiet():
                for k in range(4):
                    slots[label][k].append(1000.0 * clock.graph_reading(fn))
    for label, (shape, fn) in kernels.items():
        place = base(shape, ruler="kbcheck graph reading", round="own quiet block, pad between rounds")
        points.append(kb.point({**place, "slots": "1 vs 4"}, slots[label][3], slots[label][0],
                               labels=("slot 4 of the round", "slot 1 of the round"), claim="a", line=99))
        points.append(kb.point({**place, "slots": "2 vs 4"}, slots[label][3], slots[label][1],
                               labels=("slot 4 of the round", "slot 2 of the round"), line=99))
    # ---- control on kbcheck's own rounds: the same arm under two labels ----
    shape, fn = kernels[first_label]
    t = kb.time_arms(task, {"bf16 8192^3 copy 1": fn, "bf16 8192^3 copy 2": fn}, rounds=8)
    points.append(kb.point(base(shape, ruler="kb.time_arms"), t["bf16 8192^3 copy 1"], t["bf16 8192^3 copy 2"],
                           labels=("bf16 8192^3 copy 1", "bf16 8192^3 copy 2"), control=True, line=99))
    return {"points": points, "finding": "see verdict lines"}
