"""gemm/small_m.md §1 "Measure it the way the model step runs it", lines 66 (E4-E9, E140) and 73 (E110-E112):

66: "Time a replayed CUDA graph, and know the floor. An eager aiter call cost 16.7 µs of host time against kernels of
4.6-8 µs. One graph node cost 1.75-1.95 µs even for a 1-element op, so at M <= 16 on a small weight the node is about
a third to a half of the time per call [...] 59% for one at 2.983 µs (1x2048x2048). On the per-kernel CUDA-graph
timer [...] an empty kernel read ~4 µs and a second launch added ~4 µs (a separate split-K fold took M=8 from ~8 to
~11 µs): keep the fold in the GEMM launch [...]"
73: "That ~4 µs is what the per-kernel CUDA-graph timer records per kernel, not a hard floor. [...] a graph of
trivial kernels (each a 64-float load and store) cost ~1.77 µs of wall clock per added kernel, while the timer [...]
recorded 4.05-4.08 µs per added kernel [...] Two bf16 GEMMs read below an empty FlyDSL kernel timed the same way:
4.235-4.254 µs at m=1 against 4.32-4.36 (N=7168, K=512), and 4.07-4.26 µs at m 1-4 against 4.32-4.34 (N=512,
K=4096)."

Two rulers. The per-kernel timer is kbcheck's (AKLR's graph timer: the sum of the call's kernel durations from
AKLR's rocprofiler-sdk tracer, 1 GiB flushed before each call). The wall-clock ruler is built here: a CUDA graph of
n copies of a call, replayed 20 times to warm and then 200 times between two CUDA events, the card held and the
pad quiet (kb.card, kb.quiet), no flush (one weight replayed, as E5/E140 were); per node = elapsed / 200 / n.
"""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb

META = {"order": "gemm__small_m__01_1_measure_it_the_way_the_model_step_runs", "page": "gemm/small_m.md",
        "statements": [66, 73]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"


def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def empty_kernel(x):
        pass

    @triton.jit
    def trivial_kernel(x, y):
        offs = tl.arange(0, 64)
        tl.store(y + offs, tl.load(x + offs))

    return empty_kernel, trivial_kernel


def wall_per_node(fn, nodes, replays=200):
    """Microseconds of wall clock per node of a CUDA graph of ``nodes`` calls of fn (see the docstring)."""
    import torch

    with kb.card():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(nodes):
                    fn()
        torch.cuda.synchronize()
        out = []
        for _ in range(5):
            with kb.quiet():
                for _ in range(20):
                    graph.replay()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(replays):
                    graph.replay()
                end.record()
                torch.cuda.synchronize()
            out.append(start.elapsed_time(end) * 1000.0 / replays / nodes)
        del graph
    return out


def eager_per_call(fn, calls=500):
    """Microseconds of wall clock per eager call, calls issued back to back (host-bound when the host is slower)."""
    import torch

    with kb.card():
        out = []
        for _ in range(5):
            with kb.quiet():
                for _ in range(20):
                    fn()
                torch.cuda.synchronize()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(calls):
                    fn()
                end.record()
                torch.cuda.synchronize()
            out.append(start.elapsed_time(end) * 1000.0 / calls)
    return out


def run():
    import torch

    points, notes = [], []
    empty_kernel, trivial_kernel = _kernels()
    x = torch.randn(64, device="cuda")
    y = torch.empty(64, device="cuda")
    one = torch.zeros(1, device="cuda")

    def empty():
        empty_kernel[(1,)](x)

    def trivial(n=1):
        for _ in range(n):
            trivial_kernel[(1,)](x, y)

    def add1():
        one.add_(1.0)

    # --- 1. the per-kernel timer: an empty kernel, trivial chains of 1 and 8, a 1-element add_
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 7168, "k": 512}, workloads=[{"m": 1}]))
    case = task.cases[0]
    delivered = kb.load_impl(IMPLS + "gemm_n7168_k512/862651698bc1ad5b.json")
    acc = kb.accuracy(task, delivered.run, case)["out"]
    notes.append(f"n7168 k512 m1 delivered snr {acc['snr_db']:.1f} dB")
    call = task.kernel_call(case)
    t = kb.time_arms(task, {
        "empty Triton kernel": empty,
        "empty Triton kernel (copy)": empty,
        "1-element add_": add1,
        "1 trivial kernel": trivial,
        "8 trivial kernels": lambda: trivial(8),
        "delivered FlyDSL GEMM n7168 k512": lambda: delivered.run(**call),
    })
    timer_place = {"op": "launch floor", "ruler": "per-kernel graph timer (kbcheck)"}
    points.append(kb.value(timer_place, t["empty Triton kernel"], what="empty kernel, timer reading",
                           claimed=4.21, original=True, line=66))
    points.append(kb.value(timer_place, t["1-element add_"], what="1-element add_, timer reading",
                           claimed=4.0, line=66))
    slope = [(b - a) / 7 for a, b in zip(t["1 trivial kernel"], t["8 trivial kernels"])]
    points.append(kb.value(timer_place, slope, what="timer per added trivial kernel (8 vs 1 chained)",
                           claimed=4.065, original=True, line=73))
    points.append(kb.point(timer_place, t["empty Triton kernel"], t["empty Triton kernel (copy)"],
                           labels=("empty Triton kernel", "empty Triton kernel (copy)"), control=True, line=66))
    points.append(kb.point({"op": "gemm", "n": 7168, "k": 512, "m": 1, "ruler": "per-kernel graph timer"},
                           t["delivered FlyDSL GEMM n7168 k512"], t["empty Triton kernel"],
                           labels=("delivered FlyDSL GEMM", "empty Triton kernel"), claim="a", original=True,
                           line=73))

    # --- 2. N=512 K=4096 m 1, 4 against the empty kernel (E112)
    task2 = kb.Task(kb.schema_text(GEMM, axes={"n": 512, "k": 4096}, workloads=[{"m": 1}, {"m": 4}]))
    small = kb.load_impl(IMPLS + "gemm_n512_k4096/2b317e922d5da7e6.json")
    for case2 in task2.cases:
        acc = kb.accuracy(task2, small.run, case2)["out"]
        notes.append(f"n512 k4096 {case2} delivered snr {acc['snr_db']:.1f} dB")
        call2 = task2.kernel_call(case2)
        t2 = kb.time_arms(task2, {"delivered FlyDSL GEMM n512 k4096": lambda c=call2: small.run(**c),
                                  "empty Triton kernel": empty})
        m = int(case2.split("=")[1])
        points.append(kb.point({"op": "gemm", "n": 512, "k": 4096, "m": m, "ruler": "per-kernel graph timer"},
                               t2["delivered FlyDSL GEMM n512 k4096"], t2["empty Triton kernel"],
                               labels=("delivered FlyDSL GEMM", "empty Triton kernel"), claim="a", original=True,
                               line=73))

    # --- 3. a second launch after the GEMM (E8, E9): n2112 k7168 m 8, 32, and n6144 k16384 m 8 (a long GEMM)
    for n, k, ms, path in ((2112, 7168, (8, 32), "gemm_n2112_k7168/e5e9b31a93063bdd.json"),
                           (6144, 16384, (8,), "gemm_n6144_k16384/bcdd859c59f09017.json")):
        task3 = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        kern = kb.load_impl(IMPLS + path)
        for case3 in task3.cases:
            acc = kb.accuracy(task3, kern.run, case3)["out"]
            notes.append(f"n{n} k{k} {case3} delivered snr {acc['snr_db']:.1f} dB")
            call3 = task3.kernel_call(case3)
            out3 = call3["out"]
            tail = torch.zeros(out3.shape[-1], dtype=torch.float32, device="cuda")

            def gemm_then_triton(c=call3, o=out3, tl_=tail):
                kern.run(**c)
                trivial_kernel[(1,)](o, tl_)  # one workgroup: 64 elements of the GEMM's output, read and stored

            def gemm_then_add(c=call3, o=out3, tl_=tail):
                kern.run(**c)
                tl_[:8].add_(o[0, :8])  # torch: fp32 += bf16 slice of the output, 8 elements

            seconds = {"GEMM + 1-workgroup Triton kernel": gemm_then_triton,
                       "GEMM + torch add_ (fp32 += bf16, 8 elements)": gemm_then_add}
            t3 = kb.time_arms(task3, {"GEMM, one launch": lambda c=call3: kern.run(**c), **seconds})
            m = int(case3.split("=")[1])
            place = {"op": "gemm", "n": n, "k": k, "m": m, "ruler": "per-kernel graph timer"}
            for label in seconds:
                points.append(kb.point(place, t3["GEMM, one launch"], t3[label], labels=("GEMM, one launch", label),
                                       claim="a", original=(n == 2112 and m == 8), line=66))
                added = [b - a for a, b in zip(t3["GEMM, one launch"], t3[label])]
                points.append(kb.value({**place, "second": label}, added, what="µs added by the second launch",
                                       claimed=4.0, line=66, original=(n == 2112 and m == 8)))

    # --- 4. wall clock per graph node (E5, E6, E110) and the node's share of a small GEMM call (E5, E140)
    wall_place = {"op": "launch floor", "ruler": "graph wall clock (CUDA events, no flush)"}
    w1 = wall_per_node(trivial, 1)
    w16 = wall_per_node(trivial, 16)
    slope_wall = [(16 * b - a) / 15 for a, b in zip(w1, w16)]
    points.append(kb.value(wall_place, slope_wall, what="wall clock per added trivial kernel (16 vs 1 node)",
                           claimed=1.77, original=True, line=73))
    add_node = wall_per_node(add1, 40)
    points.append(kb.value(wall_place, add_node, what="wall clock per 1-element add_ node (graph of 40)",
                           claimed=1.85, original=True, line=66))
    task4 = kb.Task(kb.schema_text(GEMM, axes={"n": 2048, "k": 2048}, workloads=[{"m": 1}, {"m": 16}]))
    base = task4.contract.baseline.baseline
    for case4 in task4.cases:
        api4 = task4.api_call(case4)
        g = wall_per_node(lambda: base(**api4), 40)
        a_ = wall_per_node(add1, 40)
        share = [b / x for x, b in zip(g, a_)]
        m = int(case4.split("=")[1])
        place = {"op": "gemm", "n": 2048, "k": 2048, "m": m, "ruler": "graph wall clock, 40 calls on one weight"}
        points.append(kb.value(place, g, what="aiter gemm_a16w16 wall clock per call", claimed=2.983 if m == 1
                               else None, original=(m == 1), line=66))
        points.append(kb.value(place, share, what="share of a call that is the node (add_ node / GEMM call)",
                               claimed=0.59 if m == 1 else 0.43, unit="fraction", tolerance_pct=25.0,
                               original=(m == 1), line=66))
        if m == 1:
            eager = eager_per_call(lambda: base(**api4))
            points.append(kb.value({**place, "ruler": "eager wall clock per call, back to back"}, eager,
                                   what="aiter gemm_a16w16 eager call", claimed=16.7, line=66))
    return {"points": points, "notes": notes,
            "finding": "timer floor per kernel, wall-clock cost per graph node, a second launch's cost, and small "
                       "GEMMs against an empty kernel"}
