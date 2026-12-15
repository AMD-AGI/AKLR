"""The steps that carry a prefill, priced: where a served window's time goes outside its pure decode steps.

  fuse_kernel mixed TRACE --concurrency C --model M --tp N [--catalogue J] [--hits H] [--served RESULT[:LOG]]
                    [--step-ms MS] [--min-tokens N] [--json FILE]

`price` prices decode steps. A served pass at 16-48 requests also spends a third to a half of its wall in steps that
carry a prefill (vLLM's mixed steps, a chunk of a new request's prompt beside the running requests' decode; SGLang's
prefill batches), where a decode step's rows serve nothing. A window taken under a steady load holds both kinds
(serve_trace's windows hold decode steps only: take one by hand, the load running, before reading this). The window's
steps are told apart by their names (the step's context and generation tokens), and each kind's share of the
window's GPU time is given, beside the served pass's decode share (`--served`: price.served_share) where given.

Their share of the wall is read on the bench where `--served` gives the level's pass: its prompt tokens a second
times a step's time a token (the step on the GPU's timeline where the trace has one), what the daily bench spends in
them. Without it the window's share is said, with a warning: a window, or 1 - the pass's decode share, counts the
gaps and the queueing too: a window's share can be twice the bench's, and a candidate priced on it came back
negative (pitfalls.md has the numbers).

The steps that carry a prefill are priced as `price` prices a level, at their median tokens a step: a line's time
with no other kernel running against its floor. The all-reduces carry every token's row (8K tokens of a 6144-wide
model: 96 MiB, against a decode step's 0.4), their floor the payload over the links; the experts read every expert at
those rows, their floor the larger of the bytes and the matrix work; the dense weights likewise. The attention is not
priced (a prefill's attention is matrix work over the context, sparse or not as the kernel is): its time is listed,
its room left at 0. The GPU's idle share of these steps is listed apart: they run eager where the graphs stop (vLLM
captures up to 2048 tokens), and the launches' gaps are host time. Each line is named for the work it opens:
the collectives for an all-reduce overlapped with the experts (lossless) or quantized (lossy: needs an accuracy sign-off), the
experts for a prefill MoE kernel, the rest for what a profile of them shows.

A window's steps that carry a prefill differ in size (a chunk of one prompt, or of several), and two windows' medians
are of different steps: `--min-tokens N` reads only those of N tokens or more, priced and on the GPU's timeline (a
prefill all-reduce's workgroup sweep: at 32768-token steps 256 / 128 / 96 / 64 / 48 workgroups read 408.8 /
371.8 / 363.6 / 345.7 / 369.1 ms, where every step's median put 96 ahead, its window's steps the smaller).
"""

from __future__ import annotations

import argparse
import bisect
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from . import chains, price

# what each line of the steps that carry a prefill opens (MiniMax-M3.1's c16 / c48 table names them so)
OPENS = {
    "collective": "the prefill's all-reduce: overlapped with the experts' chunks (lossless), or quantized (lossy: needs an "
    "accuracy sign-off)",
    "experts": "a prefill MoE kernel at these rows",
    "dense": "the prefill's dense GEMMs at these rows",
    "attention": "the prefill attention (not priced here)",
    "light": "norms, routing, casts: launches a fusion takes",
    "whole layer": "a whole-layer kernel's prefill",
}


def kind(step) -> str:
    """decode, mixed (a prefill beside decoding requests), prefill (a prefill alone) or other."""
    if step.stage == "DRAFT":
        return "other"
    return {"decode": "decode", "mixed": "mixed", "prefill": "prefill"}.get(step.phase, "other")


def span_us(step) -> tuple[float, float]:
    """(first kernel's start to last kernel's end, the time any kernel ran in it) of a step, us."""
    spans = sorted((float(a[2]), float(a[2]) + float(a[3])) for a in step.activities if a[0] == "kernel")
    if not spans:
        return 0.0, 0.0
    busy, reach = 0.0, spans[0][0]
    for start, end in spans:
        busy += max(end - max(start, reach), 0.0)
        reach = max(reach, end)
    return reach - spans[0][0], busy


def tokens(step) -> int:
    return (step.context_tokens + step.generation_tokens) or step.tokens or step.bs


# a share of the steps with no kernel running past which the window reads host time (a profiled window's eager
# launches), and each line's share of the GPU's busy time is the one to read
IDLE_HOST = 0.5
# a share of the step with the all-reduce running alone past which a compute line's room is said to be capped by it:
# read off one campaign's c8, a default (--ar-alone)
AR_ALONE = 0.25


@dataclass
class Mixed:
    concurrency: int
    shares: dict  # kind: (steps, share of the window's GPU span)
    rows: int  # the steps that carry a prefill: median tokens a step
    span_ms: float  # their median GPU span
    idle: float  # their share with no kernel running
    level: price.Level | None  # those steps priced at `rows`
    served: tuple | None = None  # (decode share of the pass, how)
    notes: list = field(default_factory=list)
    split: int = 0  # of those steps, those of dbo_tokens or more: the framework's microbatches overlap their all-reduce
    dbo_tokens: int = (
        0  # the framework's dual-batch overlap threshold, 0 where not given (nothing is said of it)
    )
    timeline: dict | None = None  # on_gpu's: those steps on the GPU's timeline
    min_tokens: int = 0  # only the steps that carry a prefill of this many tokens or more read
    every: int = 0  # the steps that carry a prefill, whatever their tokens
    kept: int = 0  # of them, those read
    prompts: tuple | None = None  # (the served pass's prompt tokens a second, how): their share on the bench


def _union(spans: list) -> list:
    out: list = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _length(spans: list) -> float:
    return sum(b - a for a, b in spans)


def _overlap(x: list, y: list) -> float:
    i = j = 0
    total = 0.0
    while i < len(x) and j < len(y):
        total += max(0.0, min(x[i][1], y[j][1]) - max(x[i][0], y[j][0]))
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return total


def on_gpu(steps, events: list[dict], min_tokens: int = 0) -> dict | None:
    """The steps that carry a prefill on the GPU's timeline: each one's GPU annotation (``gpu_user_annotation`` of the
    step's name, the first starting at or after its CPU start) and every kernel the GPU ran in it, clipped to it, not
    only those its own thread launched (vLLM 0.35's dual-batch overlap launches its microbatches and their all-reduces
    from other threads: at c48, 326 of 3804 kernels and 2 of 244 NCCL kernels were the step's own, and its idle read 91%
    on them where the GPU idled 2.5%). The medians a step, ms: its span, the all-reduces' union, the compute's union,
    the two at once, and the GPU idle; None where the trace has no GPU annotation of these steps. `min_tokens`: only
    the steps of that many tokens or more."""
    gpu = sorted(
        (float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0)), str(e.get("name", "")).startswith("nccl"))
        for e in events
        if e.get("ph") == "X" and e.get("cat") == "kernel"
    )
    starts = [g[0] for g in gpu]
    notes: dict[str, list] = {}
    for e in events:
        if e.get("ph") == "X" and e.get("cat") == "gpu_user_annotation" and e.get("name"):
            notes.setdefault(e["name"], []).append((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0))))
    rows = []
    for step in steps:
        if kind(step) == "decode" or tokens(step) < min_tokens:
            continue
        window = next((n for n in sorted(notes.get(step.name, [])) if n[0] >= step.cpu_start - 1.0), None)
        if window is None:
            continue
        a, b = window
        sel = gpu[bisect.bisect_left(starts, a - 1e6) : bisect.bisect_right(starts, b)]
        clip = [(max(s, a), min(e, b), nccl) for s, e, nccl in sel if e > a and s < b]
        ar = _union([(s, e) for s, e, nccl in clip if nccl])
        compute = _union([(s, e) for s, e, nccl in clip if not nccl])
        both = _overlap(ar, compute)
        idle = (b - a) - _length(_union([(s, e) for s, e, _ in clip]))
        rows.append((b - a, _length(ar), _length(compute), both, idle))
    if not rows:
        return None
    keys = ("span", "all_reduce", "compute", "both", "idle")
    return {k: statistics.median(r[i] for r in rows) / 1e3 for i, k in enumerate(keys)} | {"steps": len(rows)}


def analyse(
    steps,
    concurrency: int,
    book: dict,
    w: price.Weights,
    tp: int,
    hit: dict,
    served=None,
    min_tokens: int = 0,
    dbo_tokens: int = 0,
) -> Mixed:
    """The window's steps by kind, and those that carry a prefill priced (see the module's doc); `min_tokens`: only
    those of that many tokens or more; `dbo_tokens`: the framework's dual-batch overlap threshold (a step of that many
    tokens or more has its all-reduce run beside the other microbatch's compute), counted where given."""
    by: dict[str, list] = {}
    for s in steps:
        if any(a[0] == "kernel" for a in s.activities):
            by.setdefault(kind(s), []).append(s)
    total = sum(span_us(s)[0] for group in by.values() for s in group) or 1.0
    shares = {k: (len(v), sum(span_us(s)[0] for s in v) / total) for k, v in sorted(by.items())}
    carry = by.get("mixed", []) + by.get("prefill", [])
    every = len(carry)
    carry = [s for s in carry if tokens(s) >= min_tokens]
    if not carry:
        said = "no step of the window carries a prefill"
        if every:
            said += f" of {min_tokens} tokens or more ({every} under)"
        return Mixed(
            concurrency, shares, 0, 0.0, 0.0, None, served, [said], min_tokens=min_tokens, every=every
        )
    rows = int(statistics.median(tokens(s) for s in carry))
    spans = [span_us(s) for s in carry]
    span = statistics.median(a for a, _ in spans)
    idle = 1.0 - sum(b for _, b in spans) / sum(a for a, _ in spans)
    known = chains.catalogue(book.get("kernels", {}))
    survey = chains.survey(carry, collective=chains.collectives(known))
    level = price.price(survey, book, w, tp, concurrency, rows, span / 1e3, None, hit, 0.0)
    for line in level.lines:  # a prefill's attention: its own matrix work, not priced here
        if line.name == "attention" or line.parent == "attention":
            line.floor_us = line.real_us = line.sprint_us = line.kernel_us
            line.why = "not priced: a prefill's attention is matrix work over the context"
    level.notes = [n for n in level.notes if not n.startswith("attention reads")]
    split = sum(tokens(s) >= dbo_tokens for s in carry) if dbo_tokens else 0
    return Mixed(
        concurrency,
        shares,
        rows,
        span / 1e3,
        idle,
        level,
        served,
        split=split,
        dbo_tokens=dbo_tokens,
        min_tokens=min_tokens,
        every=every,
        kept=len(carry),
    )


def prompt_rate(result: Path) -> tuple[float, str]:
    """A pass's prompt tokens a second (infx.bench_serving's JSON: total_input_tokens over duration), and how."""
    r = json.loads(Path(result).read_text())
    tokens, seconds = float(r["total_input_tokens"]), float(r["duration"])
    return tokens / seconds, f"{tokens:.0f} prompt tokens in {seconds:.1f} s"


def wall_share(m: Mixed) -> tuple[float, str]:
    """The steps that carry a prefill's share of the wall and how it was read: on the bench (the pass's prompt tokens
    a second x a step's time a token, on the GPU's timeline where there is one), else 1 - the pass's decode share,
    else the window's."""
    if m.prompts and m.rows:
        span = m.timeline["span"] if m.timeline else m.span_ms
        where = "on the GPU's timeline" if m.timeline else "its own thread's"
        share = min(m.prompts[0] * span / 1e3 / m.rows, 1.0)
        return share, f"the bench: {m.prompts[1]}, a step of {m.rows} tokens {span:.1f} ms {where}"
    if m.served:
        return 1.0 - m.served[0], "1 - the served pass's decode share"
    return sum(share for k, (_, share) in m.shares.items() if k in ("mixed", "prefill")), "this window"


def render(m: Mixed, ar_alone: float = AR_ALONE) -> str:
    out = [
        f"c{m.concurrency}: the window's steps by kind (share of their GPU span): "
        + ", ".join(f"{k} {n} steps {100 * share:.0f}%" for k, (n, share) in m.shares.items())
    ]
    if m.served:
        out.append(f"  the served pass's decode steps: {100 * m.served[0]:.0f}% of its wall ({m.served[1]})")
    if m.level is None:
        return "\n".join(out + [f"  {n}" for n in m.notes])
    lv = m.level
    wall, how = wall_share(m)
    out.append(
        f"  the steps that carry a prefill: {m.rows} tokens a step (median), {m.span_ms:.2f} ms each, the GPU idle "
        f"{100 * m.idle:.0f}% of them on their own thread's kernels; {100 * wall:.0f}% of the wall ({how})"
    )
    if not m.prompts:
        out.append(
            "  (!) not on the bench: give --served RESULT, the level's pass (its prompt tokens and duration); a "
            "window's share, or 1 - the decode share, counts the gaps and the queueing too, and can be twice the "
            "bench's (pitfalls.md)"
        )
    carried = sum(m.shares.get(k, (0, 0.0))[0] for k in ("mixed", "prefill"))
    if m.min_tokens:
        carried = m.kept
        out.append(
            f"  read: those of {m.min_tokens} tokens or more, {m.kept} of the {m.every} steps that carry a prefill "
            "(--min-tokens); the lines and the timeline are theirs"
        )
    if m.dbo_tokens:
        out.append(
            f"  {m.split} of {carried} of them of {m.dbo_tokens} tokens or more: the framework's dual-batch overlap "
            "runs their all-reduce beside the other microbatch's compute"
        )
    t = m.timeline
    if t:
        out.append(
            f"  on the GPU's timeline ({t['steps']} steps, every kernel in each one's GPU annotation, the medians): a step "
            f"{t['span']:.1f} ms, all-reduce running {100 * t['all_reduce'] / t['span']:.0f}%, compute "
            f"{100 * t['compute'] / t['span']:.0f}%, both at once {100 * t['both'] / t['span']:.0f}%, all-reduce alone "
            f"{100 * (t['all_reduce'] - t['both']) / t['span']:.0f}%, idle {100 * t['idle'] / t['span']:.1f}%: the lines "
            "below read only the kernels the step's own thread launched; price on the timeline"
        )
        if t["all_reduce"] - t["both"] >= ar_alone * t["span"]:
            out.append(
                f"  (!) the all-reduce alone {100 * (t['all_reduce'] - t['both']) / t['span']:.0f}% of a step: a compute "
                "line's saving shortens the step only as far as the all-reduce lets it: price it at what the all-reduce "
                "leaves"
            )
    elif m.idle >= IDLE_HOST:
        busy = sum(l.alone_us for l in lv.lines) or 1.0
        out.append(
            f"  (!) the GPU idle {100 * m.idle:.0f}% of them: a profiled window's eager launches, host-bound as a served "
            "step is not; each line's share of the GPU's busy time: "
            + ", ".join(
                f"{l.name} {100 * l.alone_us / busy:.0f}%"
                for l in sorted(lv.lines, key=lambda l: -l.alone_us)[:4]
            )
        )
    w = max([11, *(len(l.name) for l in lv.lines)])
    out.append(
        f"  {'line':{w}s}  of them  of the wall   floor ms   room 80% / 90%  (of them; of the wall)   opens"
    )
    s = lv.step_ms * 1e3
    for l in sorted(lv.lines, key=lambda l: -l.alone_us):
        real, sprint = l.room("real") / s, l.room("sprint") / s
        out.append(
            f"  {l.name:{w}s}  {100 * l.alone_us / s:6.1f}%  {100 * wall * l.alone_us / s:6.1f}%    "
            f"{l.floor_us / 1e3:7.2f}   {100 * real:4.1f} / {100 * sprint:4.1f}%  ({100 * wall * real:.1f} / "
            f"{100 * wall * sprint:.1f}% of the wall)   {OPENS.get(l.parent or l.name, '')}"
        )
        if l.why:
            out.append(f"      {l.why}")
    room = sum(l.room("real") for l in lv.lines) / s
    out.append(
        f"  every line at its realistic floor: these steps {100 * room:.0f}% shorter, the wall "
        f"{100 * (1 / (1 - wall * room) - 1):+.0f}% throughput"
    )
    return "\n".join(out + [f"  {n}" for n in lv.notes])


def main(argv: list[str] | None = None) -> int:
    from op_census import trace

    ap = argparse.ArgumentParser(prog="fuse_kernel mixed", description=__doc__.split("\n\n")[0])
    ap.add_argument("trace", help="one rank's window, taken under load")
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tp", type=int, required=True)
    ap.add_argument("--catalogue", type=Path)
    ap.add_argument("--hits", type=Path)
    ap.add_argument(
        "--served",
        help="RESULT[:SERVER_LOG] of the level's pass: the share of the wall on the bench; with --step-ms its decode "
        "share too",
    )
    ap.add_argument(
        "--step-ms", type=float, default=0.0, help="the pass's decode step (survey.sh's served step)"
    )
    ap.add_argument(
        "--min-tokens",
        type=int,
        default=0,
        help="only the steps that carry a prefill of this many tokens or more (two windows' steps alike)",
    )
    ap.add_argument(
        "--dbo-tokens",
        type=int,
        default=0,
        help="the framework's dual-batch overlap threshold, in tokens (vLLM 0.35's --dbo-prefill-token-threshold; "
        "the daily recipe's 16384): the steps of that many tokens or more have their all-reduce run beside the other "
        "microbatch's compute, and are counted; 0, the default, says nothing of it",
    )
    ap.add_argument(
        "--ar-alone",
        type=float,
        default=AR_ALONE,
        help="the share of a step the all-reduce running alone must reach to be said to cap a compute line's room "
        f"({AR_ALONE}: read off one campaign's c8, a default; give your model's)",
    )
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    book = json.loads(args.catalogue.read_text()) if args.catalogue else {}
    w = price.weights(args.model)
    hit = price.hits_of(args.hits.read_text(), (w.experts.count, w.draft_experts.count)) if args.hits else {}
    events = trace.load_events(args.trace)
    steps = trace.analyse(events, args.trace).steps
    timeline = on_gpu(steps, events, args.min_tokens)
    served = prompts = None
    if args.served:
        result, *log = args.served.split(":", 1)
        prompts = prompt_rate(Path(result))
        if args.step_ms:  # the decode share beside it
            served = price.served_share(
                Path(result), args.concurrency, args.step_ms, Path(log[0]) if log else None
            )
    m = analyse(steps, args.concurrency, book, w, args.tp, hit, served, args.min_tokens, args.dbo_tokens)
    m.timeline, m.prompts = timeline, prompts
    print(render(m, args.ar_alone))
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "concurrency": m.concurrency,
                    "shares": m.shares,
                    "rows": m.rows,
                    "min_tokens": m.min_tokens,
                    "steps_read": [m.kept, m.every],
                    "span_ms": m.span_ms,
                    "idle": m.idle,
                    "served": m.served,
                    "wall_share": wall_share(m) if m.level else None,
                    "gpu_timeline": timeline,
                    "level": price.as_json(m.level) if m.level else None,
                },
                indent=1,
                default=str,
            )
            + "\n"
        )
    return 0 if m.level else 1
