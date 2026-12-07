"""Pace: does a trace show a step the GPU limits?

Every price in this skill assumes the step is as long as its kernels: a graph replay hands the whole step to the
GPU and the host is out of the way. `pace` checks that a trace shows that: one trace per rank in, and per rank
where the step's time goes on the GPU (kernels at work, collectives, no kernel running), how long the host spends
inside the graph launch, and, with several ranks, how far apart they reach each collective and who is last.

A trace that fails the check (the launch lasts as long as the step, one rank's GPU has no kernel running, the
others wait for it inside their collectives) is not yet a finding about serving: on the vLLM image the profiler
itself makes the runtime submit a graph node by node. Serve the recipe without profiler windows and compare the
client's numbers before believing it. Such a trace still gives the kernels, their order and each one's own time.
"""

from __future__ import annotations

import statistics as st
from collections import Counter, defaultdict
from dataclasses import dataclass

from . import chains

GRAPH_LAUNCH = ("hipGraphLaunch", "cudaGraphLaunch")


def _union(intervals) -> float:
    total, end = 0.0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total, end = total + (b - a), b
        elif b > end:
            total, end = total + (b - end), b
    return total


@dataclass(frozen=True)
class Occupancy:
    kernels: float  # a step
    collectives: float  # a step
    span_us: float  # first kernel's start to the last one's end
    work: float  # share of the span with a kernel that is not a collective running
    waiting: float  # share inside collectives (they last until the last rank arrives)
    idle: float  # share with no kernel running: the host has not launched the next one
    collective_us: float  # each

    @property
    def host_paced(self) -> bool:
        """The GPU sits idle for a fifth of the step or more, or waits that long for another rank that does."""
        return self.idle >= 0.2 or (self.waiting >= 0.3 and self.collective_us >= 30.0)


def occupancy(steps, collective=chains.COLLECTIVE) -> Occupancy | None:
    """Medians over the steps; a step is its activities as (kind, name, gpu start us, duration us, ...)."""
    rows = []
    for activities in steps:
        acts = [(a[2], a[2] + a[3], bool(collective.search(a[1]))) for a in activities]
        if len(acts) < 2:
            continue
        span = max(b for _, b, _ in acts) - min(a for a, _, _ in acts)
        coll = [(a, b) for a, b, c in acts if c]
        rows.append(
            (
                len(acts),
                len(coll),
                span,
                _union((a, b) for a, b, c in acts if not c) / span,
                _union(coll) / span,
                1.0 - _union((a, b) for a, b, _ in acts) / span,
                sum(b - a for a, b in coll) / max(len(coll), 1),
            )
        )
    if not rows:
        return None
    return Occupancy(*(st.median(r[i] for r in rows) for i in range(7)))


def host_calls(events, spans, cats) -> dict[str, tuple[float, float]]:
    """{runtime call: (calls a step, ms inside it a step)} for the calls made inside the steps' CPU spans
    [(start, end)], from a trace's events; `cats` are the trace's runtime categories."""
    import bisect

    spans = sorted(spans)
    starts = [a for a, _ in spans]
    count, inside = Counter(), Counter()
    for e in events:
        if e.get("ph") != "X" or e.get("cat", "") not in cats:
            continue
        i = bisect.bisect_right(starts, e["ts"]) - 1
        if i >= 0 and e["ts"] <= spans[i][1]:
            count[e["name"]] += 1
            inside[e["name"]] += e.get("dur", 0)
    n = max(len(spans), 1)
    return {name: (count[name] / n, inside[name] / n / 1e3) for name in count}


@dataclass(frozen=True)
class Sync:
    collectives: int
    apart_us: float  # how far apart the ranks start a collective (median)
    lasts_us: float  # how long a rank's collective kernel lasts (mean)
    tail_us: float  # from the last rank's start to the end (median): the collective's own work
    last: dict[int, float]  # rank -> share of the collectives it reached last
    own_us: dict[int, float]  # rank -> its own time between two collectives (mean)


def sync(per_rank, collective=chains.COLLECTIVE) -> Sync | None:
    """`per_rank[r]` is rank r's steps (activities each), the steps matched across ranks by their order. Steps
    whose collectives do not line up (another count, a start seconds apart) are left out."""
    n = min(len(steps) for steps in per_rank)
    apart, lasts, tail, last, own = [], [], [], Counter(), defaultdict(list)
    for i in range(n):
        rows = []
        for steps in per_rank:
            acts = sorted((a[2], a[2] + a[3], a[1]) for a in steps[i])
            rows.append([(a, b) for a, b, name in acts if collective.search(name)])
        if len({len(r) for r in rows}) != 1:
            continue
        for k in range(len(rows[0])):
            starts = [r[k][0] for r in rows]
            if max(starts) - min(starts) > 5000:
                break
            apart.append(max(starts) - min(starts))
            lasts.append(st.mean(r[k][1] - r[k][0] for r in rows))
            tail.append(st.mean(r[k][1] for r in rows) - max(starts))
            last[starts.index(max(starts))] += 1
            if k:
                for rank, r in enumerate(rows):
                    own[rank].append(r[k][0] - r[k - 1][1])
    if not apart:
        return None
    total = sum(last.values())
    return Sync(
        collectives=len(apart),
        apart_us=st.median(apart),
        lasts_us=st.mean(lasts),
        tail_us=st.median(tail),
        last={rank: last[rank] / total for rank in range(len(per_rank))},
        own_us={rank: st.mean(v) for rank, v in sorted(own.items())},
    )


def _launch_ms(calls) -> float:
    """The host's milliseconds a step inside the graph launch (0 when the step is not a graph replay)."""
    return next((v[1] for k, v in calls.items() if k in GRAPH_LAUNCH), 0.0)


def render(names, occupancies, calls, synced: Sync | None) -> str:
    lines = [
        "where a decode step's time goes on each rank's GPU (medians over the steps):",
        "  rank trace                        kernels  span ms   at work  in collectives (us each)  no kernel running"
        "   graph launch (host ms a step)",
    ]
    for name, o, c in zip(names, occupancies, calls):
        if o is None:
            lines.append(f"  {name[:32]:32s} no step")
            continue
        launch = next((v for k, v in c.items() if k in GRAPH_LAUNCH), None)
        lines.append(
            f"  {name[:32]:32s} {o.kernels:7.0f} {o.span_us / 1e3:8.2f} {100 * o.work:8.0f}% "
            f"{100 * o.waiting:9.0f}% ({o.collective_us:5.1f}) {100 * o.idle:17.0f}%   "
            + (f"{launch[1]:.2f} ms in {launch[0]:.1f} calls" if launch else "no graph launch: eager")
        )
    paced = [
        n
        for n, o, c in zip(names, occupancies, calls)
        if o and (o.host_paced or _launch_ms(c) * 1e3 >= 0.2 * o.span_us)
    ]
    if not any(occupancies):
        lines.append("  no step of this phase and stage in these traces: they tell nothing about the pace")
    elif paced:
        busy = [
            n
            for n, o, c in zip(names, occupancies, calls)
            if o and not o.host_paced and o.idle < 0.05 and n in paced
        ]
        if busy:  # only the launch call says so: it returns as the replay runs where the GPU is not waiting
            lines.append(
                "  (on these the GPU is idle under 5% and only the time in the graph launch says host: if the served "
                "step without windows is within about 10% of the trace's, the GPU paces them; DeepSeek-V4.1 on vLLM at "
                "32 requests: 25.6 ms traced, 23.7 served, the GPU idle 2%)"
            )
        lines.append(
            "  the host paces these steps in this trace: a rank's GPU has no kernel running, or waits in its "
            "collectives for one that has, or the host spends a fifth of the step inside the graph launch. Serve without profiler windows before believing it (on the vLLM image "
            "the profiler does this); from this trace take kernels, order and each kernel's own time only."
        )
    else:
        lines.append(
            "  the GPU paces these steps: a kernel's time and a launch's cost in a replay are the prices."
        )
    if synced:
        lines += [
            f"across the ranks, at {synced.collectives} collectives: the ranks start one {synced.apart_us:.1f} us "
            f"apart (median); a rank's collective kernel lasts {synced.lasts_us:.1f} us, {synced.tail_us:.1f} us "
            "of it after the last rank has arrived",
            "  last to arrive (traces in the order above): "
            + ", ".join(f"{100 * s:.0f}%" for s in synced.last.values()),
            "  own time between two collectives (mean us):  "
            + ", ".join(f"{v:.0f}" for v in synced.own_us.values()),
        ]
    return "\n".join(lines)
