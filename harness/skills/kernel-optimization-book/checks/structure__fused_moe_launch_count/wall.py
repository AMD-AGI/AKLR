"""A wall-clock ruler beside AKLR's. AKLR's graph timer sums the durations of a call's kernels, so the time between
two launches of one call (the first kernel's drain, the next one's dispatch and ramp) is not in its reading. Here
a reading is the wall time of one call in a CUDA graph: ``reps`` times [flush, call] are captured in one graph and
timed with CUDA events over its replay, minus the same graph without the call ([flush] ``reps`` times), divided by
``reps``. The flush is AKLR's (1 GiB read, so weights come from HBM). Rounds are paired and shuffled as in
``kbcheck.time_arms``; every round runs inside ``kbcheck.quiet()`` with the card held, so nothing else runs."""
import gc
import random

import torch

import kbcheck as kb


def _graph(stream, body, reps):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for _ in range(reps):
            body()
    return g


def _replay_ms(g, start, end, stream):
    with torch.cuda.stream(stream):
        start.record()
        g.replay()
        end.record()
    end.synchronize()
    return start.elapsed_time(end)


def time_wall(arms: dict, *, rounds: int = 16, reps: int = 40, seed: int = 0) -> dict[str, list[float]]:
    """{label: [microseconds of wall time per call, one per round]}, paired by round."""
    from aklr.core.utils.testing import flush_l2_cache

    names = list(arms)
    out = {name: [] for name in names}
    with kb.card():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for name in names:
                for _ in range(3):
                    arms[name]()
            flush_l2_cache()
        torch.cuda.synchronize()
        graphs = {name: _graph(stream, lambda fn=arms[name]: (flush_l2_cache(), fn()), reps) for name in names}
        empty = _graph(stream, flush_l2_cache, reps)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        was = gc.isenabled()
        gc.disable()
        try:
            for index in range(-1, rounds):
                with kb.quiet():
                    order = random.Random(f"wall:{seed}:{index}").sample(names + ["__flush"], k=len(names) + 1)
                    readings = {}
                    for name in order:
                        g = empty if name == "__flush" else graphs[name]
                        _replay_ms(g, start, end, stream)  # the first replay of a block warms, unrecorded
                        readings[name] = _replay_ms(g, start, end, stream)
                    if index >= 0:
                        for name in names:
                            out[name].append((readings[name] - readings["__flush"]) * 1000.0 / reps)
        finally:
            if was:
                gc.enable()
        del graphs, empty
    return out


def empty_launch():
    """A no-argument function launching one kernel that does nothing (one workgroup, one store-free wave)."""
    import triton
    import triton.language as tl

    @triton.jit
    def _nothing(x):
        pass

    dummy = torch.empty(1, device="cuda")
    return lambda: _nothing[(1,)](dummy)
