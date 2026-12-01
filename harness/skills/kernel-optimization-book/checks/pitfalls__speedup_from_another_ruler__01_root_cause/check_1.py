"""pitfalls/speedup_from_another_ruler.md, section "Root cause", line 41 (unmarked, no evidence id):
"The lower-bound speedup for a size is the one-sided 95% Student-t lower bound of the mean log ratio of baseline
to candidate time, here over 32 rounds. Each round's reading is the median of 10 graph replays of the per-call
GPU kernel time recorded by Kineto, every call preceded by a 1 GiB read that flushes L2 and MALL; the arms
run in a seeded random order each round."

The measurable part: "a 1 GiB read flushes L2 and MALL". AKLR's graph timer (aklr.core.utils.testing.bench_cudagraph)
calls testing.flush_l2_cache() before every captured call. This check swaps that function, per reading, for a read
of 0 B (no flush), 1 GiB (AKLR's own) or 4 GiB, keeping everything else of the ruler, and times a read-only
reduction of a buffer of 2 MiB (< 4 MiB L2), 32 and 128 MiB (< 256 MiB MALL) and 512 MiB (> MALL). If the 1 GiB
read flushes both caches, the 1 GiB and 4 GiB flushes read the same and no flush is faster below 256 MiB.
Also read at the original place of E1 (N 512 x K 4096, b preshuffled, a_scale row-major, m=32 and m=4096): the
baseline/delivered ratio on today's ruler, and how much it moves when the ruler does not flush.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "pitfalls__speedup_from_another_ruler__01_root_cause",
        "page": "pitfalls/speedup_from_another_ruler.md", "statements": [41]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
            "gemm_a8w8_blockwise_scaled_b_shuffled_row_major_a_scale_n512_k4096/28f1ec94b60ce6b4.json")
GIB = 1 << 30
MIB = 1 << 20
_FLUSH = [GIB]


def _install_flush():
    import torch
    import triton
    from aklr.core.utils import testing

    def flush_l2_cache():
        size = _FLUSH[0]
        if size <= 0:
            return
        cache = torch.empty(size // 4, dtype=torch.int32, device="cuda")
        blocks = triton.cdiv(cache.numel(), 4096)
        sums = torch.empty(blocks, dtype=torch.int32, device="cuda")
        testing._flush_l2_cache_kernel[(blocks,)](cache, sums, cache.numel(), 4096)

    testing.flush_l2_cache = flush_l2_cache  # bench_cudagraph looks it up at each call


class _Clock:
    """The task's clock; a reading's flush size is the arm's ``flush`` attribute."""

    def __init__(self, clock):
        self.inner = clock
        self.synchronize = clock.synchronize

    def graph_reading(self, call):
        _FLUSH[0] = getattr(call, "flush", GIB)
        try:
            return self.inner.graph_reading(call)
        finally:
            _FLUSH[0] = GIB


def _arm(fn, flush):
    def call():
        return fn()
    call.flush = flush
    return call


def run():
    import torch

    _install_flush()
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 32}, {"m": 4096}]))
    clock = _Clock(task.clock())
    task.clock = lambda: clock
    kernel = kb.load_impl(TEMPLATE)
    acc = {}
    for case in task.cases:
        acc[case] = kb.accuracy(task, kernel.run, case)
        print(case, acc[case], flush=True)
        m = int(kb._case_axes(case)["m"])
        call, api = task.kernel_call(case), task.api_call(case)
        baseline = task.contract.baseline.baseline
        times = kb.time_arms(task, {
            "delivered": _arm(lambda: kernel.run(**call), GIB),
            "baseline": _arm(lambda: baseline(**api), GIB),
            "delivered_noflush": _arm(lambda: kernel.run(**call), 0),
            "baseline_noflush": _arm(lambda: baseline(**api), 0),
        })
        times = {k: kb._at_case(v, case) for k, v in times.items()}
        place = {"op": "gemm_a8w8_blockwise_scaled", "n": 512, "k": 4096, "m": m}
        ratios = [b / a for a, b in zip(times["delivered"], times["baseline"])]
        points.append(kb.value({**place, "ruler": "flush 1 GiB"}, kb._at_case(ratios, case),
                               what="baseline over delivered (per round)", unit="x",
                               claimed=5.400 if m == 32 else 1.492, original=True, line=41))
        ratios0 = [b / a for a, b in zip(times["delivered_noflush"], times["baseline_noflush"])]
        points.append(kb.value({**place, "ruler": "no flush"}, kb._at_case(ratios0, case),
                               what="baseline over delivered (per round)", unit="x", line=41))
        points.append(kb.point({**place, "arm": "delivered"}, times["delivered_noflush"], times["delivered"],
                               labels=("delivered, no flush", "delivered, 1 GiB flush"), line=41))
        points.append(kb.point({**place, "arm": "baseline"}, times["baseline_noflush"], times["baseline"],
                               labels=("baseline, no flush", "baseline, 1 GiB flush"), line=41))

    # a read-only reduction of one buffer, read under three flush sizes
    for mib in (2, 32, 128, 512):
        src = torch.ones(mib * MIB // 4, dtype=torch.int32, device="cuda")
        out = torch.empty((), dtype=torch.int64, device="cuda")
        fn = lambda src=src, out=out: torch.sum(src, dim=0, dtype=torch.int64, out=out)
        arms = {"none": _arm(fn, 0), "1g": _arm(fn, GIB), "4g": _arm(fn, 4 * GIB)}
        if mib == 32:
            arms["1g_again"] = _arm(fn, GIB)
        times = kb.time_arms(task, arms)
        place = {"op": "read_reduction", "buffer_mib": mib}
        points.append(kb.point(place, times["none"], times["1g"], labels=("no flush", "1 GiB flush"),
                               claim="a" if mib < 256 else "tie", line=41))
        points.append(kb.point(place, times["1g"], times["4g"], labels=("1 GiB flush", "4 GiB flush"),
                               claim="tie", line=41))
        if mib == 32:
            points.append(kb.point(place, times["1g"], times["1g_again"],
                                   labels=("1 GiB flush", "1 GiB flush, again"), control=True, line=41))
        del src
    return {"points": points, "accuracy": acc,
            "finding": "flush size swapped inside AKLR's graph timer: see the points"}
