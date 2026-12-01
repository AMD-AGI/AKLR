"""gemm/attribution.md section 3, line 93 (E11), and the launch-pricing use of the line 82 method:

  "The same trick prices a whole launch. `rocprofv3 --kernel-trace` start->end overstated a small kernel of a
   grouped GEMM 2-3.2x against its marginal cost in the stream."

The ruler of kbcheck IS a kernel trace (rocprofiler-sdk, the sum of the start->end of every kernel of a call in a
CUDA graph, flushes taken out). So the two rulers of the statement are built here as follows, both on the same
probe (the kernel launched 1 time and 5 times back to back, right after an L2 flush):
  trace: kb clock graph_reading of fn_k (start->end summed); per-launch trace = reading(fn_1) (the single call an
         author reads), trace slope = (reading(fn_5) - reading(fn_1)) / 4.
  stream: a CUDA graph of R repeats of [flush, fn_k] replayed under kb.quiet(), torch.cuda.Event around the
         replay / R = wall time of one [flush, fn_k] in the stream; marginal = (wall(fn_5) - wall(fn_1)) / 4.
Rounds pair the two rulers: each round (one quiet block) reads both, in a shuffled order.
Places (the axis that decides it: the kernel's own duration against the ~1-2 us of launch/ramp a trace counts):
a 4 KiB fill (tiny), the delivered bf16 GEMM n1024 k7168 at m 1 and 128, aiter's baseline GEMM at m 4096.
The original place (gpt-oss MXFP4 grouped MoE, early-returning tail kernel, kern_0) is not on this machine.
"""
import random
import statistics
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__attribution__03_3_additive_probes_do_it_twice_read_the_m", "page": "gemm/attribution.md",
        "statements": [93, 82]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
ROUNDS = 8


def _wall_graph(fn, k, repeats):
    import torch
    from aklr.core.utils.testing import flush_l2_cache, cuda_graph_without_gc

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            flush_l2_cache()
            for _ in range(k):
                fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with cuda_graph_without_gc(g, stream=stream):
            for _ in range(repeats):
                flush_l2_cache()
                for _ in range(k):
                    fn()
    torch.cuda.synchronize()
    return g, stream


def _wall_us(g, stream, repeats):
    import torch

    with torch.cuda.stream(stream):
        g.replay()  # warm
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        g.replay()
        end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / repeats


def measure(task, fn, repeats):
    """Paired rounds: trace single, trace slope, stream marginal (us per launch)."""
    clock = task.clock()
    fn1 = fn
    fn5 = lambda: [fn() for _ in range(5)]
    out = {"trace_single": [], "trace_slope": [], "stream_slope": [], "stream_single_minus_flush": []}
    with kb.card():
        for _ in range(3):
            fn()
        clock.synchronize()
        g1, s1 = _wall_graph(fn, 1, repeats)
        g5, s5 = _wall_graph(fn, 5, repeats)
        with kb.quiet():
            clock.graph_reading(fn1)
        for index in range(-1, ROUNDS):
            with kb.quiet():
                got = {}
                jobs = [("t1", lambda: clock.graph_reading(fn1) * 1000.0),
                        ("t5", lambda: clock.graph_reading(fn5) * 1000.0),
                        ("w1", lambda: statistics.median(_wall_us(g1, s1, repeats) for _ in range(3))),
                        ("w5", lambda: statistics.median(_wall_us(g5, s5, repeats) for _ in range(3)))]
                for name, job in random.Random(f"r{index}").sample(jobs, k=4):
                    got[name] = job()
            if index >= 0:
                out["trace_single"].append(got["t1"])
                out["trace_slope"].append((got["t5"] - got["t1"]) / 4)
                # a round whose wall slope is not positive (a stall in the w1 replay) is floored at 0.05 us so the
                # paired log-ratio stays defined; the floor is reported as it is, not dropped
                out["stream_slope"].append(max(0.05, (got["w5"] - got["w1"]) / 4))
        del g1, g5
    return out


def run():
    import torch

    points = []
    findings = []
    places = [
        ("fill 4 KiB (torch zero_)", None, {"n": 1024, "k": 7168, "m": 1}, "fill", 4000),
        ("delivered bf16 GEMM ring/GEMV", TEMPLATE, {"n": 1024, "k": 7168, "m": 1}, "gemm", 2000),
        ("delivered bf16 GEMM ring", TEMPLATE, {"n": 1024, "k": 7168, "m": 128}, "gemm", 1000),
        ("aiter baseline bf16 GEMM", None, {"n": 1024, "k": 7168, "m": 4096}, "baseline", 200),
    ]
    delivered = kb.load_impl(TEMPLATE)
    for label, _, axes, kind, repeats in places:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": axes["n"], "k": axes["k"]}, workloads=[{"m": axes["m"]}]))
        case = task.cases[0]
        if kind == "fill":
            buf = torch.empty(1024, dtype=torch.float32, device="cuda")
            fn = lambda buf=buf: buf.zero_()
            place = {"op": "launch", "kernel": "torch fill 4 KiB"}
        elif kind == "gemm":
            call = task.kernel_call(case)
            acc = kb.accuracy(task, delivered.run, case)
            findings.append(f"{case} delivered accuracy {acc}")
            fn = lambda call=call: delivered.run(**call)
            place = {"op": "gemm", "kernel": "delivered flydsl n1024 k7168", "n": 1024, "k": 7168, "m": axes["m"]}
        else:
            api = task.api_call(case)
            base = task.contract.baseline.baseline
            fn = lambda api=api, base=base: base(**api)
            place = {"op": "gemm", "kernel": "aiter baseline", "n": 1024, "k": 7168, "m": axes["m"]}
        r = measure(task, fn, repeats)
        ts, sl, ss = (statistics.median(r[x]) for x in ("trace_single", "trace_slope", "stream_slope"))
        findings.append(f"{label}: trace single {ts:.3f} us, trace slope {sl:.3f}, stream marginal {ss:.3f} "
                        f"(trace/stream {ts / ss:.2f}x)")
        # the statement: the trace start->end of a launch is larger than its marginal cost in the stream
        points.append(kb.point(place, r["stream_slope"], r["trace_single"],
                               labels=("stream marginal per launch (additive probe, event wall)",
                                       "trace start->end of one call"), claim="a", line=93,
                               original=False, ruler="stream: event wall of graph replay; trace: rocprofiler-sdk"))
        points.append(kb.point(dict(place, compare="warm repeats"), r["stream_slope"], r["trace_slope"],
                               labels=("stream marginal per launch (additive probe, event wall)",
                                       "trace slope per launch (same probe)"), claim="a", line=93))
        points.append(kb.value(dict(place, ruler="stream"), r["stream_slope"], what="marginal us per launch", line=93))
        points.append(kb.value(dict(place, ruler="trace"), r["trace_single"], what="trace us of one call", line=93))
        if kind == "gemm" and axes["m"] == 1:
            # control: the same ruler twice (stream marginal from two disjoint halves is not paired; use trace of
            # fn_1 read in two arms by time_arms)
            t = kb.time_arms(task, {"x": fn, "y": fn}, rounds=12)
            points.append(kb.point(dict(place, compare="control"), t["x"], t["y"],
                                   labels=("delivered GEMM", "delivered GEMM again"), control=True, line=93))
    return {"points": points, "finding": "; ".join(findings)}


if __name__ == "__main__":
    import json
    print(json.dumps(run()["finding"]))
