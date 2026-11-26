"""A wall ruler: a CUDA graph of n x (L2 flush; call) replayed between two events, minus the same graph of the
flushes alone, divided by n; arms interleaved per round in a shuffled order, under kb.card / kb.quiet. Unlike
kbcheck's ruler (the sum of the call's kernel times), it charges each graph node its dispatch."""
import random, sys
sys.path.insert(0, "/exp")
import kbcheck as kb
import torch


def _flush_fn():
    from aklr.core.utils.testing import flush_l2_cache
    return flush_l2_cache


def wall_rounds(arms, rounds=16, budget_ms=40.0):
    flush = _flush_fn()
    names = list(arms)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {}
    with kb.card(), torch.cuda.stream(stream):
        for fn in arms.values():
            for _ in range(3):
                fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); [(flush(), arms[names[0]]()) for _ in range(5)]; e.record(); torch.cuda.synchronize()
        n = max(2, int(budget_ms / max(s.elapsed_time(e) / 5, 1e-3)))
        for name in names + ["__flush"]:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                for _ in range(n):
                    flush()
                    if name != "__flush":
                        arms[name]()
            graphs[name] = g
        torch.cuda.synchronize()
        out = {name: [] for name in names}
        for index in range(-1, rounds):
            with kb.quiet():
                order = random.Random(f"wall:{index}").sample(names, k=len(names))
                ms = {}
                for name in order + ["__flush"]:
                    graphs[name].replay()  # warm replay
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(); graphs[name].replay(); b.record(); torch.cuda.synchronize()
                    ms[name] = a.elapsed_time(b)
                if index >= 0:
                    for name in names:
                        out[name].append((ms[name] - ms["__flush"]) / n * 1000.0)
    del graphs
    return out
