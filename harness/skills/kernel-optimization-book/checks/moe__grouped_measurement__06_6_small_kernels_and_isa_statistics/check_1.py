"""moe/grouped_measurement.md §6, line 149 (E16, E23):
"Price small kernels additively ... by launching them 0, 1, 2 and 4 extra times in one process ... and fitting the
slope. `rocprofv3` start->end gave an idle tail kernel 5.10 us against a marginal 1.58 us ... The inflation is not a
fixed factor (E23): an empty kernel traced at 3.96 us against a 1.6 us marginal, and a ~9 us kernel at its marginal."

Two rulers on the same kernels, in one process, the card held by kbcheck:
  arm a, "trace": kbcheck's own ruler (AKLR bench_cudagraph): rocprofiler-sdk kernel trace Start->End of the call in a
         CUDA graph, L2 flushed before each call, flush taken out. This is the trace ruler the statement warns about.
  arm b, "additive slope": wall clock (CUDA events around 3 replays of a graph of R reps of [flush_l2, k x kernel]),
         per rep, for k = 0, 1, 2, 4; least-squares slope over k = the marginal cost of one more launch.
The kernels: Triton empty / return-at-once / copy / dependent-FMA kernels (E23's set, plus sizes across the
crossover) and aiter's moe_sorting (a real group-offset kernel of MoE, the kind the statement names).
Both are read once per round (16 rounds), so the lists are paired. The original kernels (Turbo fork's gpt-oss MXFP4
grouped MoE tail/preshuffle kernels) are not on this machine; the E23 kernel set is rebuilt here in Triton.
"""
import statistics
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_measurement__06_6_small_kernels_and_isa_statistics",
        "page": "moe/grouped_measurement.md", "statements": [149]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
REPS = 40
KS = (0, 1, 2, 4)
ROUNDS = 16


def _kernels():
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def empty(out, n):
        if tl.program_id(0) < 0:
            tl.store(out, n)

    @triton.jit
    def copy(src, dst, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(dst + offs, tl.load(src + offs, mask=offs < N), mask=offs < N)

    @triton.jit
    def fma_chain(out, a, b, ITERS: tl.constexpr):
        x = tl.arange(0, 256).to(tl.float32)
        for _ in range(ITERS):
            x = x * a + b
        tl.store(out + tl.program_id(0) * 256 + tl.arange(0, 256), x)

    sink = torch.zeros(256 * 256, device="cuda", dtype=torch.float32)
    n16 = 16 * 1024 * 1024 // 4
    src = torch.randn(n16, device="cuda")
    dst = torch.empty_like(src)
    n4 = 4 * 1024 * 1024 // 4
    src4 = torch.randn(n4, device="cuda")
    dst4 = torch.empty_like(src4)
    n64 = 64 * 1024 * 1024 // 4
    src64 = torch.randn(n64, device="cuda")
    dst64 = torch.empty_like(src64)
    from aiter.fused_moe import moe_sorting
    routes = {}
    for tokens in (64, 4096):
        ids = torch.stack([torch.randperm(128, device="cuda")[:8] for _ in range(tokens)]).to(torch.int32)
        routes[tokens] = (ids, torch.rand(tokens, 8, device="cuda"))
    sorting = {
        f"aiter moe_sorting, {t} tokens, 128 experts, topk 8": (
            (lambda t=t: moe_sorting(routes[t][0], routes[t][1], 128, 2048, torch.bfloat16)),
            {"tokens": t, "experts": 128, "topk": 8, "model_dim": 2048}, None, None, None)
        for t in routes
    }
    return {
        **sorting,
        # name: (launch, place extras, claim, claimed trace us, claimed marginal us)
        "empty, grid 1": (lambda: empty[(1,)](sink, 0), {"grid": 1, "bytes": 0}, "b", 3.96, 1.551),
        "return at once, grid 256": (lambda: empty[(256,)](sink, 0), {"grid": 256, "bytes": 0}, "b", 3.96, 1.504),
        "copy 4 MiB": (lambda: copy[(n4 // 4096,)](src4, dst4, n4, BLOCK=4096), {"grid": n4 // 4096, "bytes": 2 * 4 << 20},
                       None, None, None),
        "copy 16 MiB": (lambda: copy[(n16 // 4096,)](src, dst, n16, BLOCK=4096), {"grid": n16 // 4096, "bytes": 2 * 16 << 20},
                        "b", 5.36, 4.216),
        "copy 64 MiB": (lambda: copy[(n64 // 4096,)](src64, dst64, n64, BLOCK=4096), {"grid": n64 // 4096, "bytes": 2 * 64 << 20},
                        None, None, None),
        "dependent FMA chain 1200, grid 256": (lambda: fma_chain[(256,)](sink, 1.0000001, 1e-7, ITERS=1200),
                                               {"grid": 256, "bytes": 0, "iters": 1200}, None, None, None),
        "dependent FMA chain 3300, grid 256": (lambda: fma_chain[(256,)](sink, 1.0000001, 1e-7, ITERS=3300),
                                               {"grid": 256, "bytes": 0, "iters": 3300}, "tie", 9.0, 9.050),
        "dependent FMA chain 8192, grid 256": (lambda: fma_chain[(256,)](sink, 1.0000001, 1e-7, ITERS=8192),
                                               {"grid": 256, "bytes": 0, "iters": 8192}, "tie", None, None),
    }


def _slope(ys):
    mx = statistics.fmean(KS)
    my = statistics.fmean(ys)
    return sum((k - mx) * (y - my) for k, y in zip(KS, ys)) / sum((k - mx) ** 2 for k in KS)


def run():
    import torch
    from aklr.core.utils.testing import flush_l2_cache

    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    kernels = _kernels()
    points = []
    with kb.card():
        clock = task.clock()
        graphs = {}
        stream = torch.cuda.Stream()
        for name, (launch, *_rest) in kernels.items():
            for _ in range(3):
                launch()
            flush_l2_cache()
            torch.cuda.synchronize()
            for k in KS:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    for _ in range(REPS):
                        flush_l2_cache()
                        for _ in range(k):
                            launch()
                graphs[name, k] = g
        torch.cuda.synchronize()

        def wall_us(g):
            g.replay()
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(3):
                g.replay()
            end.record()
            end.synchronize()
            return start.elapsed_time(end) * 1000.0 / (3 * REPS)

        trace = {name: [] for name in kernels}
        control = []
        slope = {name: [] for name in kernels}
        with kb.quiet():
            clock.graph_reading(next(iter(kernels.values()))[0])
        for index in range(-1, ROUNDS):
            with kb.quiet():
                for name, (launch, *_rest) in kernels.items():
                    t = clock.graph_reading(launch) * 1000.0
                    s = _slope([wall_us(graphs[name, k]) for k in KS])
                    if index >= 0:
                        trace[name].append(t)
                        slope[name].append(s)
                    if name == "empty, grid 1":
                        c = clock.graph_reading(launch) * 1000.0
                        if index >= 0:
                            control.append(c)

    labels = ("rocprofiler-sdk trace Start->End (kbcheck ruler)", "additive wall slope, 0/1/2/4 extra launches")
    for name, (_launch, extra, claim, claimed_trace, claimed_marginal) in kernels.items():
        place = {"op": "small_kernel", "kernel": name, **extra}
        points.append(kb.point(place, trace[name], slope[name], labels=labels, claim=claim, line=149))
        points.append(kb.value({**place, "ruler": "trace"}, trace[name], what="traced Start->End us per launch",
                               claimed=claimed_trace, line=149))
        points.append(kb.value({**place, "ruler": "additive slope"}, slope[name], what="marginal us per launch",
                               claimed=claimed_marginal, line=149))
    points.append(kb.point({"op": "small_kernel", "kernel": "empty, grid 1", "grid": 1, "bytes": 0},
                           trace["empty, grid 1"], control, labels=("trace", "trace again"), control=True, line=149))
    med = {n: (statistics.median(trace[n]), statistics.median(slope[n])) for n in kernels}
    return {"points": points,
            "finding": "trace vs additive slope, median us: " + "; ".join(f"{n}: {t:.2f} vs {s:.2f}" for n, (t, s) in med.items())}
