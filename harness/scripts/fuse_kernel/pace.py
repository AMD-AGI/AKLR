"""Pace: does a trace show a step the GPU limits?

Every price in this skill assumes the step is as long as its kernels: a graph replay hands the whole step to the
GPU and the host is out of the way. `pace` checks that a trace shows that: one trace per rank in, and per rank
where the step's time goes on the GPU (kernels at work, collectives, no kernel running), how long the host spends
inside the graph launch, and, with several ranks, how far apart they reach each collective and who is last.

A trace that fails the check (one rank's GPU has no kernel running, the others wait for it inside their
collectives) is not yet a finding about serving: on the vLLM image the profiler itself makes the runtime submit a
graph node by node. Serve the recipe without profiler windows and compare the client's numbers before believing it.
Such a trace still gives the kernels, their order and each one's own time. A long graph launch alone is no such
failure: on ROCm its host time grows with the graph's kernels while the replay runs; the served step decides.

It also prints the host floor, the host's time a step, below which no change on the GPU takes the step, and the
heaviest waits with no kernel running, named by the kernels on both sides.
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
    gaps_us: float = 0.0  # a step: the stretches of over GAP_US with no kernel running, summed

    @property
    def host_paced(self) -> bool:
        """The GPU sits idle for a fifth of the step or more, or waits that long for another rank that does."""
        return self.idle >= 0.2 or (self.waiting >= 0.3 and self.collective_us >= 30.0)


GAP_US = 5.0  # a hand-off inside a graph replay takes 1-2 us; a stretch longer than this is a wait (a join, a sync)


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
                sum(g for g, _, _ in _gaps(activities)),
            )
        )
    if not rows:
        return None
    return Occupancy(*(st.median(r[i] for r in rows) for i in range(8)))


def _gaps(activities):
    """(us, kernel before, kernel after) for every stretch of over GAP_US with no kernel running, on all streams
    together: inside a graph replay these are the waits where one stream joins another, or a sync."""
    out, end, before = [], None, None
    for a, b, name in sorted((a[2], a[2] + a[3], a[1]) for a in activities):
        if end is not None and a - end > GAP_US:
            out.append((a - end, before, name))
        if end is None or b > end:
            end, before = b, name
    return out


def waits(steps, top=3) -> list[tuple[float, float, str, str]]:
    """The heaviest kinds of wait: (us a step, times a step, kernel before, kernel after), summed over the steps
    and divided by their number."""
    us, n = Counter(), Counter()
    count = 0
    for activities in steps:
        if len(activities) < 2:
            continue
        count += 1
        for g, before, after in _gaps(activities):
            key = (before[:48], after[:48])
            us[key] += g
            n[key] += 1
    return [(us[k] / count, n[k] / count, *k) for k, _ in us.most_common(top)] if count else []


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


def render(names, occupancies, calls, synced: Sync | None, step_ms=None, hosts=None, waited=None) -> str:
    """`step_ms` is the served step without profiler windows (survey's), `hosts` each rank's host milliseconds a
    step (the step's CPU span), `waited` each rank's heaviest waits (`waits`)."""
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
    rows = [(n, o, c) for n, o, c in zip(names, occupancies, calls) if o]
    idle_paced = [n for n, o, _ in rows if o.host_paced]
    # On ROCm the host's time inside hipGraphLaunch grows with the graph's kernels (about 5 us each on MI355X) and
    # the call returns while the replay runs: a long launch alone says nothing of who paces the step (a TP2 MoE
    # model at 16 requests: 8.3 ms of a 19.8 ms step inside the launch, the GPU idle 5%, the served step 18.8 ms).
    long_launch = [n for n, o, c in rows if n not in idle_paced and _launch_ms(c) * 1e3 >= 0.2 * o.span_us]
    near = step_ms is not None and all(abs(o.span_us / 1e3 - step_ms) <= 0.1 * step_ms for _, o, _ in rows)
    if not rows:
        lines.append("  no step of this phase and stage in these traces: they tell nothing about the pace")
    elif idle_paced:
        lines.append(
            "  the host paces these steps in this trace: a rank's GPU has no kernel running for a fifth of the step, "
            "or waits in its collectives for one that has. Serve without profiler windows before believing it (on "
            "the vLLM image the profiler does this); from this trace take kernels, order and each kernel's own time only."
        )
    elif long_launch and not (near and all(o.idle < 0.05 for _, o, _ in rows)):
        lines.append(
            "  the host spends a fifth of the step inside the graph launch, and "
            + (
                "no served step was given (--step-ms): within about 10% of the trace's, with the GPU idle under "
                "5%, the GPU paces them"
                if step_ms is None
                else f"the served step ({step_ms:.2f} ms) is not within 10% of the trace's: the host may pace these steps"
                if not near
                else f"the GPU has no kernel running {100 * max(o.idle for _, o, _ in rows):.0f}% of the step: the host "
                "may pace these steps"
            )
            + "."
        )
    else:
        lines.append(
            "  the GPU paces these steps: a kernel's time and a launch's cost in a replay are the prices"
            + (
                f" (the graph launch holds the host {max(_launch_ms(c) for _, _, c in rows):.1f} ms a step but runs "
                f"ahead of the GPU: idle under 5%, the served step {step_ms:.2f} ms within 10% of the trace's)."
                if long_launch
                else "."
            )
        )
    if hosts and any(hosts):
        h = max(x for x in hosts if x)
        launch = max(_launch_ms(c) for _, _, c in rows) if rows else 0.0
        kernels = max(o.kernels for _, o, _ in rows) if rows else 0
        lines.append(
            f"  host floor: the host works {h:.2f} ms a step (the step's CPU span), {launch:.2f} ms of it inside the "
            f"graph launch ({1e3 * launch / max(kernels, 1):.1f} us a kernel of the step's {kernels:.0f}): no change "
            "on the GPU takes the step below it unless the host's work shrinks with it (fewer kernels in the graph, "
            "fewer launches outside it)"
        )
    if waited and any(waited):
        o = next(o for _, o, _ in rows)
        lines.append(
            f"  waits with no kernel running (over {GAP_US:.0f} us each): {o.gaps_us / 1e3:.2f} ms a step on the "
            "first rank; the heaviest kinds:"
        )
        for us, n, before, after in next(w for w in waited if w):
            lines.append(
                f"    {us / 1e3:6.3f} ms a step, {n:6.2f}x {us / max(n, 1e-9):7.1f} us: {before} > {after}"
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
