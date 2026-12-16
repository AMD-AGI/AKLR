"""Where a kernel family runs in a served step, for `scaffold --from-trace`: its calls a step at each row count the
traces hold, its raw name, and the families launched right before and after it on its own stream (a few deep, with
every family's launches a step and time a launch: the neighbours an op could fuse, hook_rule.neighbours).

A trace of CUDA graph replays names kernels and streams but carries no input shapes: shapes come from a capture of
the framework function's calls or from the model's adapter, never from here. What the trace gives is the kernel to
look for in the framework's source, how often a step runs it at each row count (the rows a step's calls see: a
vLLM step's scheduled tokens, a SGLang step's tokens, else its requests) and its neighbour on the same stream: the
kernel a preprocessing call in front of it launches (a quantizer before a GEMM), which picks the framework caller
whose prologue launches that kernel among the callers of the same launcher.

`gaps --also-json` lines (survey's `c<N>/gaps.jsonl`) stand in for a trace: their `site` names the neighbours and
`per_step` the calls; they carry no rows, which `--rows` then gives.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from op_census import trace

from . import chains


@dataclass
class Site:
    family: str  # the kernel family (chains.family), as gaps and segments name it
    raw: str  # its most frequent raw name in the traces
    label: str  # the raw name's own name (chains.label): the def to look for in source
    per_step: dict[int, float] = field(default_factory=dict)  # rows a call -> calls a step
    steps: dict[int, int] = field(default_factory=dict)  # rows a call -> steps read
    before: Counter = field(default_factory=Counter)  # family right before it on its stream -> calls
    after: Counter = field(default_factory=Counter)
    framework: str = ""  # vllm / sglang, from the steps' names
    sources: list[str] = field(default_factory=list)
    # the families on its stream before and after each call, nearest first (`NEAR` deep): a call's neighbours
    # past the kernels its own call launches too
    runs_before: Counter = field(default_factory=Counter)
    runs_after: Counter = field(default_factory=Counter)
    # every family the steps read launch: {"raw", "per_step": {rows: launches a step}, "us": mean time a launch}
    kernels: dict[str, dict] = field(default_factory=dict)

    @property
    def rows(self) -> list[int]:
        return sorted(self.per_step)

    def predecessor(self, least: float = 0.8) -> str | None:
        """The family in front of nearly every call (`least` of them), else None."""
        if not self.before:
            return None
        name, n = self.before.most_common(1)[0]
        return name if name != "|" and n >= least * sum(self.before.values()) else None

    def as_json(self) -> dict:
        return {
            "family": self.family,
            "raw": self.raw,
            "label": self.label,
            "per_step": {str(r): round(v, 2) for r, v in sorted(self.per_step.items())},
            "before": dict(self.before.most_common(4)),
            "after": dict(self.after.most_common(4)),
            "framework": self.framework,
            "sources": self.sources,
        }


class SiteError(ValueError):
    pass


NEAR = 4  # kernels kept on each side of a call


def _matches(pattern: str, raw: str) -> bool:
    """`pattern` names a family exactly (its family or its label), else is searched as a regular expression."""
    return pattern in (chains.family(raw), chains.label(raw))


def _rows(step) -> int:
    return step.tokens or step.bs


def from_traces(paths: list[str], pattern: str, phase: str = "decode", stage: str = "") -> Site:
    """The site of the kernel family `pattern` names in the steps of `phase` (and `stage`) of the traces."""
    raws: Counter = Counter()
    calls: dict[int, int] = defaultdict(int)
    steps: dict[int, int] = defaultdict(int)
    before: Counter = Counter()
    after: Counter = Counter()
    frameworks: Counter = Counter()
    seen_families: Counter = Counter()
    runs_before: Counter = Counter()
    runs_after: Counter = Counter()
    launched: dict[int, Counter] = defaultdict(Counter)  # rows -> family -> launches
    time: Counter = Counter()  # family -> us
    raw_of: dict[str, Counter] = defaultdict(Counter)
    exact = None
    for path in paths:
        events = trace.load_events(path)
        stream = {}  # (name, ts) -> stream
        for e in events:
            if e.get("ph") == "X" and e.get("cat") == "kernel":
                stream[(e.get("name", ""), e["ts"])] = (e.get("args") or {}).get("stream", e.get("tid"))
        for step in trace.analyse(events, path).steps:
            if step.phase != phase or (stage and step.stage != stage) or not step.activities:
                continue
            if not stage and step.stage == "DRAFT":
                continue
            kernels = sorted((a for a in step.activities if a[0] == "kernel"), key=lambda a: a[2])
            rows = _rows(step)
            for a in kernels:
                name = chains.family(a[1])
                seen_families[name] += 1
                launched[rows][name] += 1
                time[name] += a[3]
                raw_of[name][a[1]] += 1
            if exact is None:
                exact = any(_matches(pattern, a[1]) for a in kernels)
            hit = (
                (lambda raw: _matches(pattern, raw))
                if exact
                else (lambda raw, rx=re.compile(pattern): bool(rx.search(chains.family(raw))))
            )
            frameworks[step.framework] += 1
            steps[rows] += 1
            by_stream: dict = defaultdict(list)
            for a in kernels:
                by_stream[stream.get((a[1], a[2]))].append(a)
            for line in by_stream.values():
                for i, a in enumerate(line):
                    if not hit(a[1]):
                        continue
                    raws[a[1]] += 1
                    calls[rows] += 1
                    before[chains.family(line[i - 1][1]) if i else "|"] += 1
                    after[chains.family(line[i + 1][1]) if i + 1 < len(line) else "|"] += 1
                    runs_before[tuple(chains.family(b[1]) for b in reversed(line[max(0, i - NEAR) : i]))] += 1
                    runs_after[tuple(chains.family(b[1]) for b in line[i + 1 : i + 1 + NEAR])] += 1
    if not raws:
        near = [f for f, _ in seen_families.most_common() if pattern.lower() in f.lower()][:5]
        raise SiteError(
            f"no kernel of {pattern!r} in the {phase} steps of {', '.join(map(str, paths))}"
            + (f" (families with that word: {', '.join(near)})" if near else "")
        )
    raw = raws.most_common(1)[0][0]
    families = {chains.family(r) for r in raws}
    if len(families) > 1:
        raise SiteError(
            f"{pattern!r} matches {len(families)} families ({', '.join(sorted(families))}): name one"
        )
    return Site(
        family=families.pop(),
        raw=raw,
        label=chains.label(raw),
        per_step={r: calls[r] / steps[r] for r in calls},
        steps=dict(steps),
        before=before,
        after=after,
        framework=frameworks.most_common(1)[0][0] if frameworks else "",
        sources=[str(p) for p in paths],
        runs_before=runs_before,
        runs_after=runs_after,
        kernels={
            name: {
                "raw": raw_of[name].most_common(1)[0][0],
                "per_step": {r: launched[r][name] / steps[r] for r in sorted(steps) if launched[r][name]},
                "us": time[name] / n,
            }
            for name, n in seen_families.items()
        },
    )


def from_gaps(paths: list[str], pattern: str, rows: list[int]) -> Site:
    """The site from `gaps --also-json` lines: one file a row count, in `rows`' order."""
    if len(rows) != len(paths):
        raise SiteError(f"{len(paths)} gaps files and {len(rows)} --rows: one row count a file")
    site = None
    for path, count in zip(paths, rows):
        lines = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        found = [g for g in lines if pattern in (g.get("family"), chains.label(g.get("raw", "")))]
        if not found:
            raise SiteError(f"no site of {pattern!r} in {path}")
        if site is None:
            raw = found[0].get("raw", "")
            site = Site(
                family=found[0]["family"], raw=raw, label=chains.label(raw) if raw else found[0]["family"]
            )
        site.per_step[count] = sum(g.get("per_step", 0) for g in found)
        site.steps[count] = 1
        site.sources.append(str(path))
        for g in found:
            words = g.get("site", "").split(">")
            site.before[words[0] if len(words) == 3 else "|"] += g.get("per_step", 0)
            site.after[words[-1] if len(words) == 3 else "|"] += g.get("per_step", 0)
    assert site is not None
    return site


def find(
    paths: list[str], pattern: str, rows: list[int] | None = None, phase: str = "decode", stage: str = ""
) -> Site:
    """Traces (.json, .json.gz) or gaps lines (.jsonl), not both. `rows` overrides the traces' row counts (a step's
    rows a call where the trace's token count is not it), and is the gaps files' only source of them."""
    gaps_files = [p for p in paths if str(p).endswith(".jsonl")]
    if gaps_files and len(gaps_files) != len(paths):
        raise SiteError("give traces or gaps lines, not both")
    if gaps_files:
        return from_gaps(gaps_files, pattern, rows or [])
    site = from_traces(paths, pattern, phase, stage)
    if rows:
        if len(rows) != len(site.per_step):
            raise SiteError(
                f"--rows gives {len(rows)} row counts, the traces hold {len(site.per_step)} "
                f"({', '.join(map(str, site.rows))}): one a trace's row count, in order"
            )
        held = site.rows
        site.per_step = {r: site.per_step[t] for r, t in zip(rows, held)}
        site.steps = {r: site.steps[t] for r, t in zip(rows, held)}
    return site
