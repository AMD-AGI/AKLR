"""pitfalls/eager_call_host_time.md, section Scope, line 55 (cites E1, unmarked):
"Call sites that replay a CUDA graph do not pay it. The kernel's GPU-side lead held with and without a 1 GiB flush
before each call (E1)."

Kernel: the delivered FlyDSL biased top-16-of-896 router (topk/biased_grouped_topk, ac401aa1545b29d7), against aiter's
biased_grouped_topk (the op's baseline). Two rulers:
  - kbcheck's graph ruler (CUDA-graph replay, cache flushed before each call): the GPU-side lead, line 55 part 2;
  - an eager ruler built here: 50 eager calls back to back with nothing queued, after a synchronize, host wall
    clock (time.perf_counter) over the 50 calls divided by 50, taken inside kbcheck's card()/quiet() so nothing
    else is on the GPU; one reading per arm per round, arms in shuffled order, 16 rounds (E1's eager row).
  - a warm graph ruler built here (E1's "replay without a flush" row): one CUDA graph per arm capturing 100 calls
    back to back, no flush; per reading, 5 replays timed by host wall clock (time.perf_counter, synchronize
    before and after) divided by 500 calls, inside card()/quiet(), arms shuffled per round, 16 rounds.
  "Do not pay it" is read as: the kernel's graph reading is far below its eager per-call time, and its lead over
  aiter in the graph holds where the eager ruler shows it lost.
"""
import random
import sys
import time

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "pitfalls__eager_call_host_time__04_scope", "page": "pitfalls/eager_call_host_time.md",
        "statements": [55]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/topk/impls/flydsl/"
            "biased_grouped_topk_renormalize_n_experts896_topk16/ac401aa1545b29d7.json")
TOKENS = [8, 112, 893, 2732, 9397, 16384]
ORIGINAL = {2732, 16384}
ROUNDS = 16
CALLS = 50


def eager_rounds(task, arms):
    import torch
    out = {name: [] for name in arms}
    with kb.card():
        for fn in arms.values():
            for _ in range(5):
                fn()
        torch.cuda.synchronize()
        for index in range(-1, ROUNDS):
            with kb.quiet():
                for name in random.Random(f"eager:{index}").sample(list(arms), k=len(arms)):
                    fn = arms[name]
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for _ in range(CALLS):
                        fn()
                    torch.cuda.synchronize()
                    if index >= 0:
                        out[name].append((time.perf_counter() - start) * 1e6 / CALLS)
    return out


def warm_graph_rounds(arms, calls=100, replays=5):
    import torch
    graphs = {}
    with kb.card():
        for name, fn in arms.items():
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(calls):
                    fn()
            graph.replay()
            torch.cuda.synchronize()
            graphs[name] = graph
        out = {name: [] for name in arms}
        for index in range(-1, ROUNDS):
            with kb.quiet():
                for name in random.Random(f"warm:{index}").sample(list(arms), k=len(arms)):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for _ in range(replays):
                        graphs[name].replay()
                    torch.cuda.synchronize()
                    if index >= 0:
                        out[name].append((time.perf_counter() - start) * 1e6 / (calls * replays))
    del graphs
    return out


def run():
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": t} for t in TOKENS]))
    router = kb.load_impl(TEMPLATE)
    points = []
    acc = {}
    for case in task.cases:
        n = int(kb._case_axes(case)["n_tokens"])
        acc[n] = kb.accuracy(task, router.run, case)
        print(case, acc[n], flush=True)
        place = {"op": "biased_grouped_topk", "n_experts": 896, "topk": 16, "n_tokens": n}
        graph = kb.time_kernels(task, case, {"router": router.run}, baseline=True, rounds=ROUNDS)
        points.append(kb.point({**place, "ruler": "graph replay, flushed"}, graph["router"], graph["baseline"],
                               labels=("FlyDSL router, one launch", "aiter biased_grouped_topk"), claim="a",
                               original=n in ORIGINAL, line=55))
        if n == 2732:
            points.append(kb.point({**place, "ruler": "graph replay, flushed"}, graph["router"], graph["router"],
                                   labels=("FlyDSL router", "FlyDSL router (same arm)"), control=True, line=55))
        call = task.kernel_call(case)
        api, base = task.api_call(case), task.contract.baseline.baseline
        eager = eager_rounds(task, {"router": lambda: router.run(**call), "baseline": lambda: base(**api)})
        warm = warm_graph_rounds({"router": lambda: router.run(**call), "baseline": lambda: base(**api)})
        wr, wb = kb._at_case(warm["router"], case), kb._at_case(warm["baseline"], case)
        points.append(kb.point({**place, "ruler": "graph replay, warm, no flush"}, wr, wb,
                               labels=("FlyDSL router, one launch", "aiter biased_grouped_topk"), claim="a",
                               original=n in ORIGINAL, line=55))
        points.append(kb.point({**place, "ruler": "router: warm graph replay vs eager"}, wr,
                               kb._at_case(eager["router"], case),
                               labels=("FlyDSL router, warm graph replay per call", "FlyDSL router, eager per call"),
                               claim="a", original=n in ORIGINAL, line=55))
        er, eb = kb._at_case(eager["router"], case), kb._at_case(eager["baseline"], case)
        points.append(kb.point({**place, "ruler": "eager back to back, host wall clock"}, er, eb,
                               labels=("FlyDSL router, eager", "aiter biased_grouped_topk, eager"), claim=None,
                               original=n in ORIGINAL, line=55))
        # graph replay vs eager call of the same kernel: does the replay pay the host time? claim: replay is faster
        points.append(kb.point({**place, "ruler": "router: graph replay vs eager"}, graph["router"], er,
                               labels=("FlyDSL router, graph replay (GPU time)", "FlyDSL router, eager per call"),
                               claim="a", original=n in ORIGINAL, line=55))
        print(case, {k: sorted(v)[len(v) // 2] for k, v in {**graph, "eager_router": er, "eager_base": eb, "warm_router": wr, "warm_base": wb}.items()},
              flush=True)
    return {"points": points, "accuracy": {str(k): str(v) for k, v in acc.items()},
            "finding": "graph-replay (flushed) router vs aiter and the eager back-to-back per-call time of both, "
                       "n_tokens 8..16384"}
