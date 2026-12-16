"""A forward step's GPU kernels as chains, and what merging launches inside a chain would save.

A chain is what one rank launches back to back between two collectives (all-reduce, all-gather, NCCL): nothing in it
waits for another rank, so its kernels can become fewer launches. A layer launches the same chains step after step;
chains with the same kernel families are one chain with a count per step. A step with no collective (one GPU) is cut
instead at the kernel each layer launches once.

A merge is priced by launches alone: every launch it removes saves `launch_us`, what a launch costs back to back in
a CUDA graph replay (1.5-1.9 us on MI355X: kb attention/split_kv.md). That is a floor on the saving: an intermediate
tensor that is no longer written and read back saves more. The trace cannot give the price itself: a profiler adds
its own cost to every kernel (an empty kernel traces at about 4.2 us), so the lightest kernels' traced time,
`floor_us`, is the tracer's floor; the step without the tracer takes `TRACER_US` less per kernel (calibrated
against client inter-token times).

A step that forks onto a side stream (a MoE's shared expert beside its routed experts) waits on both streams together
until they join: a kernel's alone time there undercounts what the step spends, as the other stream hides it. Such a
fork to its join (`_forks`) has its kernels priced together, by its wall time.
"""

from __future__ import annotations

import bisect
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from itertools import accumulate

COLLECTIVE = re.compile(
    r"cross_device|all_?gather|all_?reduce|reduce_scatter|reduce_gather|ncclDevKernel"  # aiter, torch, NCCL
    r"|^ar_ll|all_?to_?all|_ranks\d+|rank_owned_push",  # aiter's low-latency all-reduce (and vLLM's ddaAllToAllIpc);
    # FlyDSL kernels that name their ranks
    re.IGNORECASE,
)
LAUNCH_US = 1.6  # measured 1.54-1.61 us on MI355X (the slope of k empty kernels in a graph replay)
# what the tracer adds to each kernel of a served graph on the SGLang image: step lengths from traces match the
# client's median inter-token time on four arms of one model at 1-16 requests with this, within 0-8%. The
# difference between the tracer's floor and an empty launch (2.3 us) overstates it: a light kernel of a served
# graph costs about 2.9 us, not 1.6.
TRACER_US = 1.0
WAIT_OVER = 3.0  # a collective's call over this many times its family's fastest tenth waits for another rank
# a step holding a kernel this many times the median step's kernel time, or over STALL_US, stalled under the profiler
# (an all-reduce held 2.6 s in a window of 33 ms steps; a lamport all-reduce of 220 ms in steps of 24): not serving's
# step, and the steps around it are not either. Such steps are left out of a survey, and counted.
STALL_STEPS = 2.0
STALL_US = 1e6
LIGHT_OVER_FLOOR_US = (
    8.0  # a kernel within this of the floor is launch-bound enough to ride in another launch
)


@dataclass(frozen=True)
class Chain:
    names: tuple[str, ...]  # each kernel's family
    per_step: float  # launches of this chain per step, averaged over the steps
    traced_us: tuple[float, ...]  # each kernel's median traced time
    light: tuple[bool, ...]
    alone_us: tuple[float, ...] = ()  # each kernel's median time with no other kernel running (see _alone)
    raw: tuple[
        str, ...
    ] = ()  # each kernel's most frequent raw name (a family drops the shape the raw name keeps)
    forked: tuple[float, ...] = ()  # each kernel's share of its launches between a fork and its join (_forks)


@dataclass(frozen=True)
class Fork:
    """A fork onto a side stream to its join on the main stream, as `_forks` finds them: the step waits on its
    kernels together, so what it costs is its wall time, not its kernels' alone time."""

    names: tuple[str, ...]  # its kernels' families: the main stream's in GPU order, then the side streams'
    side: tuple[bool, ...]  # each kernel on a side stream
    per_step: float
    traced_us: tuple[float, ...]  # each kernel's median traced time
    wall_us: float  # median traced, the first kernel's start to the last one's end
    waits_on: float  # median kernels the wall waits on one after another: each carries the tracer's cost
    idle_us: float  # median time of the wall with none of its kernels running (the join's wait, mostly)


@dataclass(frozen=True)
class Survey:
    chains: list[Chain]  # heaviest first
    steps: int
    kernels_per_step: float
    traced_us_per_step: float
    floor_us: float  # the tracer's floor: its lightest kernels
    launch_us: float
    # the collectives the chains are cut at, one a (before, collective, after) site: names those three, traced_us
    # and alone_us the collective's alone (see survey)
    collectives: tuple = ()
    waits: dict = field(
        default_factory=dict
    )  # (before, collective, after): its traced time, where it waits (survey)
    stalled: int = 0  # steps left out: they held a stall (STALL_STEPS)
    stall_us: float = 0.0  # the longest kernel of those steps
    forks: tuple = ()  # Fork, heaviest first: a trace that names no streams has none

    def stall_note(self) -> str:
        """A line for a window with stalled steps, or nothing."""
        if not self.stalled:
            return ""
        return (
            f"(!) {self.stalled} of {self.steps + self.stalled} steps of this window stalled under the profiler (a "
            f"kernel of {self.stall_us / 1e3:.0f} ms): left out; the window is not a clean picture of serving, "
            "capture it again or rank with another capture of this concurrency"
        )

    @property
    def step_us(self) -> float:
        """The step's GPU time without the tracer's cost per kernel."""
        return self.traced_us_per_step - self.kernels_per_step * self.tracer_us

    @property
    def tracer_us(self) -> float:
        """The tracer's share of each kernel's traced time (never more than the floor leaves above a launch)."""
        return min(TRACER_US, max(self.floor_us - self.launch_us, 0.0))


@dataclass(frozen=True)
class Merge:
    chain: Chain
    run: int  # where the run of light kernels starts: a run's merges are alternatives
    start: int
    stop: int  # kernels [start, stop) of the chain become one launch
    kind: (
        str  # "light run": light kernels only; "into neighbour": the run rides in the heavy kernel beside it
    )
    launches_saved: int  # per occurrence of the chain
    saved_us_per_step: float
    share: float  # of Survey.step_us


def _kernels(step) -> list[tuple[str, float]]:
    """(name, traced us) of a step's kernels in GPU order; `step.activities` as op_census.trace.Step has them."""
    kernels = sorted((a for a in step.activities if a[0] == "kernel"), key=lambda a: a[2])
    return [(a[1], float(a[3])) for a in kernels]


def _alone(step) -> list[float]:
    """Each kernel's traced us with no other kernel running, in `_kernels`' order: what removing it can save. A
    kernel on a side stream beside a longer one has none, whatever its own time."""
    spans = [
        (float(a[2]), float(a[2]) + float(a[3]))
        for a in sorted((a for a in step.activities if a[0] == "kernel"), key=lambda a: a[2])
    ]
    edges = sorted({t for span in spans for t in span})
    depth = [0] * len(edges)
    for start, end in spans:
        depth[bisect.bisect_left(edges, start)] += 1
        depth[bisect.bisect_left(edges, end)] -= 1
    running = list(accumulate(depth))  # kernels running in [edges[k], edges[k + 1])
    alone = []
    for start, end in spans:
        lo, hi = bisect.bisect_left(edges, start), bisect.bisect_left(edges, end)
        alone.append(sum(edges[k + 1] - edges[k] for k in range(lo, hi) if running[k] == 1))
    return alone


def _forks(step, collective: re.Pattern = COLLECTIVE) -> tuple[list[int | None], list[dict]]:
    """Where the step forks onto a side stream and joins back. The main stream is the one most of its kernels run on;
    a side stream's kernels are one visit until a main-stream kernel runs wholly between two of them. A visit's
    fork is its kernels, the main stream's kernels that run while it does, and, when the main stream waited for
    it (none of those ends after it), the main stream's next kernel: the join's consumer (a MoE's add of the routed
    and the shared output). A collective is never in a fork: its wait for the other ranks is its own line's, and a
    fork's wall leaves its time out.

    Returns, in `_kernels`' order, the fork each kernel is in (an index into the second list) or None, and each
    fork as {"kernels": indices, the main stream's in GPU order then the side's, "side": flags, "wall_us",
    "waits_on", "idle_us"} (Fork's fields). A trace that names no streams has one stream and no forks."""
    kernels = sorted((a for a in step.activities if a[0] == "kernel"), key=lambda a: a[2])
    streams = [a[5] if len(a) > 5 else None for a in kernels]
    found: list[dict] = []
    within: list[int | None] = [None] * len(kernels)
    if len(set(streams)) < 2:
        return within, found
    main = Counter(streams).most_common(1)[0][0]
    spans = [(float(a[2]), float(a[2]) + float(a[3])) for a in kernels]
    on_main = [i for i, s in enumerate(streams) if s == main]  # one queue: in order of start and of end
    starts, ends = [spans[i][0] for i in on_main], [spans[i][1] for i in on_main]
    visits: list[list[int]] = []
    for i in (i for i, s in enumerate(streams) if s != main):
        if visits:
            gap = spans[visits[-1][-1]][1], spans[i][0]
            j = bisect.bisect_left(starts, gap[0])
            if not (j < len(on_main) and ends[j] <= gap[1]):
                visits[-1].append(i)
                continue
        visits.append([i])

    def apart(i: int) -> bool:
        return bool(collective.search(kernels[i][1]) or collective.search(family(kernels[i][1])))

    for visit in visits:
        lo, hi = min(spans[i][0] for i in visit), max(spans[i][1] for i in visit)
        j = bisect.bisect_right(ends, lo)
        beside = []
        while j < len(on_main) and starts[j] < hi:
            beside.append(on_main[j])
            j += 1
        if j < len(on_main) and all(spans[i][1] <= hi for i in beside):
            beside.append(on_main[j])  # the join's consumer: it waited on the side stream
        cut = [i for i in beside if apart(i)]
        members = [i for i in beside if not apart(i)] + visit
        first, last = min(spans[i][0] for i in members), max(spans[i][1] for i in members)
        busy, reach = 0.0, first
        for start, end in sorted(spans[i] for i in members):
            busy += max(end - max(start, reach), 0.0)
            reach = max(reach, end)
        waits, k = 1, max(members, key=lambda i: spans[i][1])
        while True:
            before = [i for i in members if spans[i][1] <= spans[k][0] + 0.1 and spans[i][1] < spans[k][1]]
            if not before:
                break
            k, waits = max(before, key=lambda i: spans[i][1]), waits + 1
        held = sum(max(min(spans[i][1], last) - max(spans[i][0], first), 0.0) for i in cut)
        for i in members:
            within[i] = len(found)
        found.append(
            {
                "kernels": members,
                "side": [streams[i] != main for i in members],
                "wall_us": last - first - held,
                "waits_on": waits,
                "idle_us": max(last - first - held - busy, 0.0),
            }
        )
    return within, found


def _layer_mark(kernels: list[tuple]) -> str | None:
    """The heaviest of the kernels a step launches most often together: the count shared by several kernels that
    covers the most launches (count x kernels), so that a hybrid model's every-fourth-layer attention does not set
    the cut (Qwen3.8: 15 attention kernels x 13 names against 101 pre-norms x 2, which cut each layer into its
    attention and its MoE half, as a collective would); None if nothing repeats."""
    count, time = Counter(), Counter()
    for name, dur, *_ in kernels:
        count[name] += 1
        time[name] += dur
    repeats = Counter(n for n in count.values() if n >= 3)
    if not repeats:
        return None
    shared = {n: k for n, k in repeats.items() if k >= 2} or repeats
    layers = max(shared, key=lambda n: (n * shared[n], n))
    return max((name for name in count if count[name] == layers), key=lambda name: time[name])


def _cut(kernels: list[tuple], collective: re.Pattern) -> list[list[tuple]]:
    chains, chain = [], []

    def ends(name: str) -> bool:
        return bool(collective.search(name) or collective.search(family(name)))

    if any(ends(name) for name, *_ in kernels):
        for kernel in kernels:
            if ends(kernel[0]):
                chains.append(chain)
                chain = []
            else:
                chain.append(kernel)
    else:
        mark = _layer_mark(kernels)
        for kernel in kernels:
            if kernel[0] == mark:
                chains.append(chain)
                chain = []
            chain.append(kernel)
    chains.append(chain)
    return [c for c in chains if c]


def survey(steps, launch_us: float = LAUNCH_US, collective: re.Pattern = COLLECTIVE) -> Survey:
    """The chains of `steps` (one phase of one rank: steps of one kind, e.g. a server's decode steps)."""
    per_step, found_by_step = [], []  # each step's (name, dur, alone, its fork or None), and its forks
    for step in steps:
        within, forks = _forks(step, collective)
        kernels = [(n, dur, alone, at) for (n, dur), alone, at in zip(_kernels(step), _alone(step), within)]
        if kernels:
            per_step.append(kernels)
            found_by_step.append(forks)
    if not per_step:
        raise ValueError("no step with GPU kernels")
    sums = sorted(sum(dur for _, dur, *_ in kernels) for kernels in per_step)
    median_step = sums[len(sums) // 2]
    stalls = [
        max(dur for _, dur, *_ in kernels)
        for kernels in per_step
        if max(dur for _, dur, *_ in kernels) > min(STALL_STEPS * median_step, STALL_US)
    ]
    if stalls and len(stalls) < len(per_step):
        kept = [
            max(dur for _, dur, *_ in kernels) <= min(STALL_STEPS * median_step, STALL_US)
            for kernels in per_step
        ]
        per_step = [kernels for kernels, keep in zip(per_step, kept) if keep]
        found_by_step = [forks for forks, keep in zip(found_by_step, kept) if keep]
    durations = sorted(dur for kernels in per_step for _, dur, *_ in kernels)
    floor_us = durations[len(durations) // 50]  # the lightest 2%: below it are the tracer's own outliers
    seen: dict[tuple[str, ...], list[list[tuple[float, float, bool]]]] = {}
    raws: dict[tuple[str, ...], list[Counter]] = {}
    for kernels in per_step:
        for chain in _cut(kernels, collective):
            key = tuple(family(name) for name, *_ in chain)
            seen.setdefault(key, []).append([(dur, alone, at is not None) for _, dur, alone, at in chain])
            for counter, (name, *_) in zip(raws.setdefault(key, [Counter() for _ in chain]), chain):
                counter[name] += 1
    cuts: dict[tuple[str, str, str], list[tuple[float, float]]] = {}
    cut_raws: dict[tuple[str, str, str], Counter] = {}
    for kernels in per_step:
        for i, (name, dur, alone, _) in enumerate(kernels):
            if collective.search(name) or collective.search(family(name)):
                before = family(kernels[i - 1][0]) if i > 0 else "|"
                after = family(kernels[i + 1][0]) if i + 1 < len(kernels) else "|"
                key = (before, family(name), after)
                cuts.setdefault(key, []).append((dur, alone))
                cut_raws.setdefault(key, Counter())[name] += 1
    by_family: dict[str, list[float]] = {}
    for (_, name, _), calls in cuts.items():
        by_family.setdefault(name, []).extend(dur for dur, _ in calls)
    fastest = {name: sorted(durs)[len(durs) // 10] for name, durs in by_family.items()}
    collectives, waits = [], {}
    for names, calls in cuts.items():
        # a collective's traced time is its own plus its wait for the last rank to arrive, which the profiler
        # stretches (Kimi-K3 SGLang at 8 requests: the MoE tail's all-reduce 17.4 us median traced, 13.3 in a
        # graph replay without it, 13.8 at its 10th percentile): the calls this rank arrived last at, the fastest
        # tenth, are its time
        durations = sorted(dur for dur, _ in calls)
        own = durations[len(durations) // 10]
        # one that waits at every call is where the ranks meet after the host (Kimi-K3 vLLM at 8 requests: a step's
        # first all-reduce, 2.7 ms at 1 a step, its family's other calls 5-7 us): its family's time, up to 3x for a
        # larger payload, and the rest a wait
        if own > WAIT_OVER * fastest[names[1]]:
            waits[names] = own
            own = WAIT_OVER * fastest[names[1]]
        share = statistics.median(a / d if d else 1.0 for d, a in calls)
        raw = cut_raws[names].most_common(1)[0][0]
        collectives.append(Chain(names, len(calls) / len(per_step), (own,), (False,), (own * share,), (raw,)))
    chains = []
    for names, occurrences in seen.items():
        columns = list(zip(*occurrences))
        traced = tuple(statistics.median(dur for dur, *_ in column) for column in columns)
        alone = tuple(statistics.median(a for _, a, _ in column) for column in columns)
        light = tuple(dur <= floor_us + LIGHT_OVER_FLOOR_US for dur in traced)
        raw = tuple(c.most_common(1)[0][0] for c in raws[names])
        inside = tuple(statistics.fmean(at for *_, at in column) for column in columns)
        chains.append(Chain(names, len(occurrences) / len(per_step), traced, light, alone, raw, inside))
    chains.sort(key=lambda c: -c.per_step * sum(c.traced_us))
    found: dict[tuple, list] = {}  # (families, side flags): each time a step has that fork
    for kernels, forks in zip(per_step, found_by_step):
        for fk in forks:
            key = tuple(family(kernels[i][0]) for i in fk["kernels"]), tuple(fk["side"])
            found.setdefault(key, []).append(([kernels[i][1] for i in fk["kernels"]], fk))
    forks = [
        Fork(
            names,
            side,
            len(times) / len(per_step),
            tuple(statistics.median(column) for column in zip(*(durs for durs, _ in times))),
            *(statistics.median(fk[k] for _, fk in times) for k in ("wall_us", "waits_on", "idle_us")),
        )
        for (names, side), times in found.items()
    ]
    forks.sort(key=lambda fk: -fk.per_step * fk.wall_us)
    return Survey(
        chains=chains,
        steps=len(per_step),
        kernels_per_step=statistics.fmean(len(kernels) for kernels in per_step),
        # the median step, as each kernel's time is its median: one step stalled under the profiler (Kimi-K3 vLLM at
        # 16 requests, a GEMM held 27 s) made the mean 2599 ms and every share of that concurrency worthless
        traced_us_per_step=statistics.median(sum(dur for _, dur, *_ in kernels) for kernels in per_step),
        floor_us=floor_us,
        launch_us=launch_us,
        collectives=tuple(collectives),
        waits=waits,
        stalled=len(stalls) if len(stalls) < len(sums) else 0,
        stall_us=max(stalls) if stalls and len(stalls) < len(sums) else 0.0,
        forks=tuple(forks),
    )


@dataclass(frozen=True)
class Change:
    family: str
    before: tuple[float, float]  # launches and traced us per step
    after: tuple[float, float]

    @property
    def launches(self) -> float:
        return self.after[0] - self.before[0]

    @property
    def traced_us(self) -> float:
        return self.after[1] - self.before[1]


# torch's generic kernels and runtime copies: they only move, cast or fill data
_MOVER = re.compile(
    r"copy|CatArray|FillFunctor|elementwise_kernel|index_kernel|index_put|gather_kernel|masked|UnaryFunctor"
    r"|BinaryFunctor|CUDAFunctor",
    re.IGNORECASE,
)


def movers(steps, floor_us: float, launch_us: float = LAUNCH_US) -> tuple[float, float, float]:
    """Per step, the kernels that only move, cast or fill data (torch's generic kernels, by name): how many, their
    microseconds with the tracer's share removed, and what the launch floor alone would count for them. At small
    batches the two agree; at large ones a copy is real work and the floor undercounts it several times."""
    found = {name: v for name, v in families(steps).items() if _MOVER.search(name)}
    count = sum(v[0] for v in found.values())
    traced = sum(v[1] for v in found.values())
    return count, traced - count * min(TRACER_US, max(floor_us - launch_us, 0.0)), count * launch_us


def families(steps) -> dict[str, tuple[float, float]]:
    """Each kernel family's launches and traced microseconds per step."""
    per_step = [kernels for kernels in map(_kernels, steps) if kernels]
    count, time = Counter(), Counter()
    for kernels in per_step:
        for name, dur in kernels:
            count[family(name)] += 1
            time[family(name)] += dur
    return {name: (count[name] / len(per_step), time[name] / len(per_step)) for name in count}


def changes(before, after, least: float = 0.5) -> list[Change]:
    """The families two servings of a point launch a different number of times per step (by `least` or more),
    the largest change first: what a fused kernel took out of the step and what it put in."""
    none = (0.0, 0.0)
    found = [Change(name, before.get(name, none), after.get(name, none)) for name in {*before, *after}]
    return sorted((c for c in found if abs(c.launches) >= least), key=lambda c: (-abs(c.launches), c.family))


def retimed(before, after, least_us: float = 20.0) -> list[Change]:
    """The families launched as often in both servings whose time a step changed by `least_us` or more, the
    largest change first: a kernel made faster in place (a new mode of the same kernel) that `changes` misses."""
    both = [Change(name, before[name], after[name]) for name in before.keys() & after.keys()]
    kept = (c for c in both if abs(c.launches) < 0.5 and abs(c.traced_us) >= least_us)
    return sorted(kept, key=lambda c: (-abs(c.traced_us), c.family))


def collective_counts(steps, collective: re.Pattern = COLLECTIVE) -> dict[str, float]:
    """The cross-rank kernels of the steps, by family, per step: where the chains were cut."""
    per_step = [kernels for kernels in map(_kernels, steps) if kernels]
    count: Counter = Counter()
    for kernels in per_step:
        for name, _ in kernels:
            if collective.search(name) or collective.search(family(name)):
                count[family(name)] += 1
    return {name: n / len(per_step) for name, n in count.most_common()}


def merges(survey: Survey) -> list[Merge]:
    """Every run of light kernels in every chain, as one launch of its own and as part of the heavy kernel beside it
    (the one after it if there is one: a prologue; else the one before: an epilogue). Most saved per step first."""
    found = []

    def add(chain, run, start, stop, kind, launches):
        saved = launches * survey.launch_us * chain.per_step
        found.append(Merge(chain, run, start, stop, kind, launches, saved, saved / survey.step_us))

    for chain in survey.chains:
        i, n = 0, len(chain.names)
        while i < n:
            if not chain.light[i]:
                i += 1
                continue
            j = i
            while j < n and chain.light[j]:
                j += 1
            if j - i >= 2:
                add(chain, i, i, j, "light run", j - i - 1)
            if j < n:
                add(chain, i, i, j + 1, "into neighbour", j - i)
            elif i > 0:
                add(chain, i, i - 1, j, "into neighbour", j - i)
            i = j
    return sorted(found, key=lambda m: -m.saved_us_per_step)


_TUNING = re.compile(r"_M?[tT]\d+x\d+.*$|_(?:HAS_BIAS|BLOCK_SIZE)_.*$")
_SIZE = re.compile(r"[a-z]{1,3}\d{2,}$")  # h6144, i768, d128
_KNOB = re.compile(r"[a-z]{1,3}\d$")  # m1, n2, s4: three in a row
_DTYPE = re.compile(
    r"(?:[aw]?(?:mxfp|nvfp|fp|bf|f|i|u)|[aw])(?:4|8|16|32|64)$"
)  # bf16, afp8, wfp4, a16, w16: kept
_INSTANCE = re.compile(r"(?<=[a-z])_\d{1,2}$")  # FlyDSL numbers the kernels of a module: producer_0, gemm_0
_INDEX = re.compile(r"index_elementwise_kernel<.*?(index\w*_kernel_impl)")
_ELEMENTWISE = re.compile(r"elementwise_kernel<[^,]*,\s*([\w:]+)")


def label(name: str) -> str:
    """A kernel's own name out of its mangled or templated symbol."""
    name = name.removesuffix(".kd").replace("(anonymous namespace)::", "")
    m = _INDEX.search(name) or _ELEMENTWISE.search(name)
    if m:
        return m[1].rsplit("::", 1)[-1]
    if name.startswith("_ZN"):
        parts, i = [], 3
        while i < len(name) and name[i].isdigit():
            j = i
            while name[j].isdigit():
                j += 1
            length = int(name[i:j])
            parts.append(name[j : j + length])
            i = j + length
        return parts[-1] if parts else name
    head = re.split(r"[<(]", name, maxsplit=1)[0]
    return head.split()[-1].rsplit("::", 1)[-1] if head.strip() else name


_CONSTEXPRS = re.compile(r"(?:_[A-Z][A-Z0-9]*)+_\d+(?:_[A-Za-z0-9]+)*$")


def family(name: str) -> str:
    """A kernel's label without the shape and tuning words of its build (tile and block sizes, `_h6144_i768_...`,
    `_m1_n2_s4_...`): a kernel built per shape is one family, so a chain keeps one identity across the layers and
    batch sizes that pick different builds."""
    # a Triton kernel specialized on its constexprs carries them as NAME_value pairs (_H_5120_BLOCK_M_16_...)
    base = _CONSTEXPRS.sub("", label(name))
    words = _INSTANCE.sub("", _TUNING.sub("", base)).split("_")
    for i in range(1, len(words)):
        ahead = words[i : i + 3]
        knobs = len(ahead) == 3 and all(_KNOB.match(w) and not _DTYPE.match(w) for w in ahead)
        if (knobs or (_SIZE.match(words[i]) and not _DTYPE.match(words[i]))) and any(words[:i]):
            return "_".join(words[:i])
    return "_".join(words)


def best(merges: list[Merge]) -> list[Merge]:
    """One merge per run of light kernels: the alternative that saves the most."""
    by_run: dict[tuple, Merge] = {}
    for merge in merges:
        key = (merge.chain.names, merge.run)
        if key not in by_run or merge.launches_saved > by_run[key].launches_saved:
            by_run[key] = merge
    return sorted(by_run.values(), key=lambda m: -m.saved_us_per_step)


# What a kernel's work lets it share a launch with. Its weight is measured (`light`); what it needs of its input is
# read off its family name, a first guess that a catalogue corrects: (pattern, kind) pairs from reading the kernels
# of a model's chains, first match wins (`catalogue()` loads one).
COLLECTIVE_KIND = "collective"  # reads other ranks' memory: a chain ends in front of it (catalogue only)
ONCE = "once"  # light work that may run once only (it writes state, or sums a bank into the stream): catalogue only
HEAVY = "heavy"  # its output is split over the workgroups: GEMMs, experts, attention, however small
WHOLE = (
    "whole"  # needs whole rows of its input: norms, top-k, sorts, quantizers that scale per group, reductions
)
EACH = "each"  # element by element: casts, activations, adds, copies
_HEAVY = re.compile(
    r"gemm(?!a)|gemv|Cijk|mfma|moe1|moe2|fmoe|smallm|bmm|sparse_mla|attn|attention|mqa|logits|conv1d|delta_rule"
    r"|decode|score|verify|partial|stage\d|experts?(?:_|$)|mxpsh|mxfp\d_?gemm|a\d+w\d+|wvsplitk",
    re.I,
)
_WHOLE = re.compile(r"norm|topk|sort|softmax|argmax|gating|select|rout(?:e|ing)|hist|quant", re.I)
_REDUCE = re.compile(r"reduce|merge|combine|finali[sz]e|finish|fold|PostGSU", re.I)
Catalogue = list[tuple[re.Pattern, str]]


def catalogue(kernels: dict[str, str | dict]) -> Catalogue:
    """A catalogue file's "kernels" table, {family pattern: kind or {"kind": kind, ...}}, ready for `kind`."""
    pairs = []
    for pattern, entry in kernels.items():
        k = entry if isinstance(entry, str) else entry["kind"]
        if k not in (HEAVY, WHOLE, EACH, ONCE, COLLECTIVE_KIND):
            raise ValueError(f"{pattern}: kind {k!r} is not one of heavy, whole, each, once, collective")
        pairs.append((re.compile(pattern), k))
    return pairs


def collectives(known: Catalogue, base: re.Pattern = COLLECTIVE) -> re.Pattern:
    """`base` and the kernels a catalogue calls collectives: a kernel that folds the cross-rank step into its own
    work has no collective's name, and only its source says so. The catalogue's patterns are matched against
    the family name."""
    extra = [pattern.pattern for pattern, k in known if k == COLLECTIVE_KIND]
    return base if not extra else re.compile(f"{base.pattern}|{'|'.join(extra)}", re.IGNORECASE)


def kind(family_name: str, light: bool, known: Catalogue = ()) -> str:
    for pattern, k in known:
        if pattern.search(family_name):
            return k
    if not light:
        return HEAVY
    if _REDUCE.search(family_name):  # the light tail of a split kernel: it reads every part
        return WHOLE
    if _HEAVY.search(family_name):  # a small GEMM still splits its output over the workgroups
        return HEAVY
    return WHOLE if _WHOLE.search(family_name) else EACH


def partition(chain: Chain, known: Catalogue = ()) -> list[int]:
    """Where the chain's launches start (kernel indices, the first is 0) when its workgroups share nothing: a
    launch is cheap work every workgroup repeats (on data complete when it starts), then one heavy kernel, then
    element-wise work on each workgroup's own share of that kernel's output. Whatever needs the heavy kernel's
    whole output, and the next heavy kernel, start a new launch. Work that may run once only cannot be repeated
    by a heavy kernel's workgroups: it stays in a launch of light kernels in front of that kernel."""
    starts, has_heavy, once_pending = [0], False, False
    for i, (name, light) in enumerate(zip(chain.names, chain.light)):
        k = kind(name, light, known)
        if has_heavy and k != EACH:
            starts.append(i)
            has_heavy, once_pending = False, False
        once_pending = once_pending or k == ONCE
        if k == HEAVY:
            if once_pending and starts[-1] != i:
                starts.append(i)
            has_heavy, once_pending = True, False
    return starts


def launches_without_waits(chain: Chain, known: Catalogue = ()) -> int:
    """The fewest launches the chain's kernels fit in when its workgroups share nothing (`partition`)."""
    return len(partition(chain, known))


def launches_last_finisher(chain: Chain, known: Catalogue = ()) -> int:
    """The fewest launches when the workgroup that finishes a heavy kernel last (an atomic counter tells it; nobody
    spins) goes on alone with the light work that needs the whole output: a reduction of split parts, a norm, a
    top-k, a quantizer, a write of state. Then only a heavy kernel starts a new launch: one launch per heavy
    kernel, the light kernels before the first in its prologue, unless one of them may run once only: those are
    a launch of their own."""
    kinds = [kind(name, light, known) for name, light in zip(chain.names, chain.light)]
    heavy = kinds.count(HEAVY)
    first = kinds.index(HEAVY) if heavy else len(kinds)
    return max(1, heavy + (ONCE in kinds[:first] and heavy > 0))
