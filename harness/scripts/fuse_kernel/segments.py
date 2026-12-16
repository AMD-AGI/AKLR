"""Segments: the unit a framework plugin's op replaces.

A segment is what one rank launches between two cross-rank collectives (a chain of `chains.py`), taken whole: a
MoE forward, an attention prepare, a KV write. A route of the SGLang or vLLM plugin replaces a stretch of a
framework function with one AKLR op, and that stretch lies inside one segment. `segments` ranks a step's segments
by their share of the step's time and says who runs each one today:

  plugin    kernels of an AKLR op of the SGLang or vLLM plugin (a fused op is serving the stretch)
  provider  kernels of an AKLR op behind aiter's plugin interface (single functions of aiter replaced)
  baseline  kernels of the framework or aiter that some AKLR op lists as what it replaces: an op exists for this
            kind of stretch and is not serving here (its route fell back, or no route reaches it on this model);
            split by whether an op of the SGLang or vLLM plugin knows them, or only a provider op
  other     kernels of the framework or aiter no AKLR op knows

Who owns a kernel comes from a launch census of the AKLR checkout (`fuse_kernel census`): the kernels each op's
kernel launches and the kernels its baseline launches, by name. Names are a first guess: a short name (`_merge`,
`gemm`) can belong to several ops, and torch's generic kernels are never counted as anybody's baseline.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from . import chains

# what a segment is, by the kernels in it: the first label whose pattern matches one of its kernel families. A
# catalogue's "segments" table replaces these guesses with names read from the model's source.
LABELS = (
    ("whole layer", re.compile(r"monokernel|_mono(_|$)|mono_layer|spark_layer", re.I)),
    ("moe", re.compile(r"moe|expert|gemm[12]_a\d", re.I)),
    ("attention", re.compile(r"mla|attn|attention|delta_rule|mqa|rope", re.I)),
)


@dataclass(frozen=True)
class Segment:
    names: tuple[str, ...]
    per_step: float
    us: tuple[float, ...]  # each kernel's time with the tracer's share removed
    share: float  # of the step's time
    plugin: float  # shares of the segment's time
    provider: float
    baseline: float  # framework kernels that an op of the SGLang or vLLM plugin lists as its baseline
    baseline_provider: float  # framework kernels only provider ops (aiter's plugin interface) list
    ops: tuple[str, ...]  # AKLR ops whose kernels run in it
    known_to: tuple[str, ...]  # AKLR ops that list its framework kernels as their baseline
    label: str = "other"  # moe, attention, ... (LABELS or the catalogue's "segments")
    launches_fused: int = 0  # launches left when each light kernel rides with a heavy one (chains.partition)
    saved: float = 0.0  # share of the step those launches are worth at the launch cost alone
    absorbed: float = (
        0.0  # share of the step the kernels that would ride take today: the launch and their work
    )
    alone: float = 1.0  # share of the segment's time with no other kernel running: the most its removal saves


def owners(census_lines, framework: str | None = None) -> dict[str, dict[str, set[tuple[str, str]]]]:
    """{kernel family: {"op": {(where, contract)}, "baseline": {(where, contract)}}} from census records; `where` is
    sglang, vllm or aiter (the plugin the op's schema lives under). `framework`: the run's (`framework_of`); the
    other framework's plugin records are left out, so a census of both reads right for either."""
    found: dict[str, dict[str, set[tuple[str, str]]]] = defaultdict(lambda: {"op": set(), "baseline": set()})
    for line in census_lines:
        if not line.strip():
            continue
        record = json.loads(line)
        parts = Path(record.get("schema", "")).parts
        where = parts[2] if len(parts) > 2 and parts[:2] == ("aklr", "plugins") else "?"
        if framework and where in _FRAMEWORKS and where != framework:
            continue
        contract = record.get("contract", "?").split("@")[0]
        for role, key in (("op", "kernel"), ("baseline", "baseline")):
            for name, _ in (record.get(key) or {}).get("kernels", []):
                family = chains.family(name)
                if role == "baseline" and chains._MOVER.search(family):
                    continue  # torch's generic kernels: glue around every baseline, nobody's own
                if role == "baseline" and _LIBRARY_GEMM.search(family) and not _GEMM_OP.search(contract):
                    # a library GEMM in the baseline of an op that is not a GEMM is its torch.matmul: owning the
                    # family would hand it every GEMM of that library in the step (Qwen3.8's lm_head went to hc_mix)
                    continue
                found[family][role].add((where, contract))
    return found


def census_cut(census_lines) -> list[str]:
    """The census runs in these lines that began and never finished (a lock's time limit, a fault): the directories
    whose kernels then read as nobody's, or as another op's baseline. Shards (--shard I/N) joined pair by shard."""
    cut, open_runs = [], []
    for line in census_lines:
        if not line.strip() or "census_" not in line:
            continue
        record = json.loads(line)
        key = (tuple(record.get("under", [])), record.get("shard", "0/1"))
        if "census_begun" in record:
            open_runs.append((key, record))
        elif "census_done" in record:
            match = [i for i, (k, _) in enumerate(open_runs) if k == key]
            if match:
                open_runs.pop(match[-1])
    for (_, shard), record in open_runs:
        part = "" if shard == "0/1" else f", shard {shard}"
        cut.append(f"{', '.join(record.get('under', []))} ({record['census_begun']} schemas{part})")
    return cut


_FRAMEWORKS = ("sglang", "vllm")
_LIBRARY_GEMM = re.compile(r"^Cijk_|hipblaslt|rocblas|wv_?splitk|_gemm_a16_w16|hgemm", re.I)
_GEMM_OP = re.compile(r"gemm|linear|matmul|proj|mm\b")


def framework_of(log_lines) -> str | None:
    """The framework a server log's AKLR lines name (`[aklr plugin] ... framework=vllm`, or SGLang's `aklr hooks 36
    sglang functions on ...` when only op lines are traced), None if none do."""
    for line in log_lines:
        if "[aklr plugin]" in line and (found := re.search(r"\bframework=(\w+)", line)):
            return found.group(1)
        if found := re.search(r"\baklr hooks \d+ (\w+) functions on\b", line):
            return found.group(1)
    return None


def served_contracts(log_lines) -> set[str]:
    """The contracts AKLR served at least one point of in a run (its `AKLR_TRACE=all` lines)."""
    from . import served

    _, ops, _ = served.parse(log_lines)
    return {op.contract.split("@")[0] for op in ops if op.points.get("served")}


def labels(table: dict[str, str] | None) -> tuple[tuple[str, re.Pattern], ...]:
    """A catalogue's "segments" table, {label: pattern on kernel family names}, in its order; LABELS without one."""
    return tuple((label, re.compile(pattern)) for label, pattern in table.items()) if table else LABELS


def table(
    survey: chains.Survey,
    known,
    serving: set[str] | None = None,
    kinds: chains.Catalogue = (),
    named: tuple[tuple[str, re.Pattern], ...] = LABELS,
) -> list[Segment]:
    """The step's segments, largest share first. With `serving` (the contracts the run's log shows served), a
    kernel counts as an op's only if that op served in this run: a name an op shares with the framework's own
    kernel (an op that reuses aiter's stage kernels) is otherwise taken for the framework's. `kinds` is the
    catalogue's kernel kinds, for the launches a fused op would leave."""
    over = survey.tracer_us
    out = []
    for chain in survey.chains:
        starts = chains.partition(chain, kinds)
        fused = len(starts)
        label = next((l for l, pattern in named if any(pattern.search(n) for n in chain.names)), "other")
        us = tuple(max(t - over, 0.0) for t in chain.traced_us)
        total = sum(us) or 1e-9
        alone = sum(min(a, t) for a, t in zip(chain.alone_us, us)) / total if chain.alone_us else 1.0
        plugin = provider = baseline = baseline_provider = 0.0
        ops, known_to = set(), set()
        for name, t in zip(chain.names, us):
            owner = known.get(name)
            mine = set(owner["op"]) if owner else set()
            if serving is not None:
                mine = {o for o in mine if o[1] in serving}
            elif owner and owner["baseline"]:
                mine = set()  # no log to tell: a name on both sides is taken for the framework's
            if mine:
                framework = [o for o in mine if o[0] in ("sglang", "vllm")]
                if framework:
                    plugin += t
                    ops |= {f"{w}:{c}" for w, c in framework}
                else:
                    provider += t
                    ops |= {f"{w}:{c}" for w, c in mine}
            elif owner and (owner["baseline"] or owner["op"]):
                knowing = owner["baseline"] | owner["op"]
                if any(w in ("sglang", "vllm") for w, _ in knowing):
                    baseline += t
                else:
                    baseline_provider += t
                known_to |= {f"{w}:{c}" for w, c in knowing}
        out.append(
            Segment(
                names=chain.names,
                per_step=chain.per_step,
                us=us,
                share=chain.per_step * sum(us) / survey.step_us,
                plugin=plugin / total,
                provider=provider / total,
                baseline=baseline / total,
                baseline_provider=baseline_provider / total,
                ops=tuple(sorted(ops)),
                known_to=tuple(sorted(known_to)),
                label=label,
                launches_fused=fused,
                saved=chain.per_step * (len(chain.names) - fused) * survey.launch_us / survey.step_us,
                # in each fused launch the heaviest kernel stays; what the others take today is the most the
                # fusion can return without a faster heavy kernel
                absorbed=chain.per_step
                * sum(sum(us[a:b]) - max(us[a:b]) for a, b in zip(starts, [*starts[1:], len(us)]))
                / survey.step_us,
                alone=alone,
            )
        )
    return sorted(out, key=lambda s: -s.share)


def who(segment: Segment) -> str:
    other = max(0.0, 1.0 - segment.plugin - segment.provider - segment.baseline - segment.baseline_provider)
    parts = []
    if segment.plugin >= 0.005:
        parts.append(f"plugin {100 * segment.plugin:.0f}%")
    if segment.provider >= 0.005:
        parts.append(f"provider {100 * segment.provider:.0f}%")
    if segment.baseline >= 0.005:
        parts.append(f"plugin-op baseline {100 * segment.baseline:.0f}%")
    if segment.baseline_provider >= 0.005:
        parts.append(f"provider-op baseline {100 * segment.baseline_provider:.0f}%")
    if other >= 0.005:
        parts.append(f"other {100 * other:.0f}%")
    return ", ".join(parts)


def ledger(
    rows: list[Segment],
) -> list[tuple[str, float, float, float, float, float, float, tuple[float, ...]]]:
    """Per label: share of the step, segments a step, kernels a segment, launches a segment once fused (both
    averaged over the segments), the share of the step the removed launches are worth at the launch cost, the
    share the absorbed kernels take today, and the label's time by who runs it (plugin, provider, plugin-op
    baseline, provider-op baseline, other)."""
    out = []
    for label in dict.fromkeys(s.label for s in rows):
        mine = [s for s in rows if s.label == label]
        share = sum(s.share for s in mine)
        count = sum(s.per_step for s in mine) or 1e-9
        split = [
            sum(s.share * getattr(s, f) for s in mine)
            for f in ("plugin", "provider", "baseline", "baseline_provider")
        ]
        out.append(
            (
                label,
                share,
                count,
                sum(s.per_step * len(s.names) for s in mine) / count,
                sum(s.per_step * s.launches_fused for s in mine) / count,
                sum(s.saved for s in mine),
                sum(s.absorbed for s in mine),
                tuple(x / (share or 1e-9) for x in (*split, max(0.0, share - sum(split)))),
            )
        )
    return sorted(out, key=lambda row: -row[1])


def _unnamed(rows: list[Segment], named) -> list[str]:
    """A line when 5% of the step or more is in segments no label names: a catalogue written for another image
    files a new kernel family under "other" without a word."""
    other = [s for s in rows if s.label == "other"]
    share = sum(s.share for s in other)
    if share < 0.05 or named is LABELS:
        return []
    time = defaultdict(float)
    for s in other:
        for name, t in zip(s.names, s.us):
            time[chains.family(name)] += s.per_step * t
    heaviest = ", ".join(f for f, _ in sorted(time.items(), key=lambda kv: -kv[1])[:4])
    return [
        f'{100 * share:.1f}% of the step is in segments the catalogue\'s "segments" table names nothing in (heaviest '
        f"families: {heaviest}): add them, or the kinds below leave them out"
    ]


def _unowned(rows: list[Segment], known) -> list[str]:
    """The heaviest families no census record names, when they are a fifth of the step or more: the framework's
    own kernels, or the kernels of an op whose directory the census was not run over."""
    time, share = defaultdict(float), 0.0
    for s in rows:
        other = max(0.0, 1 - s.plugin - s.provider - s.baseline - s.baseline_provider)
        share += s.share * other
        for name, t in zip(s.names, s.us):
            if not known.get(name):
                time[chains.family(name)] += s.per_step * t
    if share < 0.2:
        return []
    heaviest = ", ".join(f for f, _ in sorted(time.items(), key=lambda kv: -kv[1])[:4])
    return [
        f"{100 * share:.1f}% of the step is kernels no census record names (heaviest: {heaviest}): the framework's "
        "own, or an op's whose directory the census did not cover"
    ]


def render(
    survey: chains.Survey,
    known,
    top: int = 12,
    serving: set[str] | None = None,
    kinds: chains.Catalogue = (),
    named: tuple[tuple[str, re.Pattern], ...] = LABELS,
) -> str:
    rows = table(survey, known, serving, kinds, named)
    lines = [
        *([survey.stall_note()] if survey.stalled else []),
        f"{survey.steps} steps: {survey.kernels_per_step:.0f} kernels, {survey.step_us / 1e3:.2f} ms a step without "
        f"the tracer; {len(rows)} distinct segments between collectives",
        "share of the step by who runs it: "
        + ", ".join(
            f"{label} {100 * sum(s.share * getattr(s, field) for s in rows):.1f}%"
            for label, field in (
                ("AKLR plugin ops", "plugin"),
                ("AKLR provider ops", "provider"),
                ("framework kernels a plugin op knows", "baseline"),
                ("framework kernels only a provider op knows", "baseline_provider"),
            )
        )
        + ", other "
        + f"{100 * sum(s.share * max(0.0, 1 - s.plugin - s.provider - s.baseline - s.baseline_provider) for s in rows):.1f}%"
        + f"; collectives {100 * (1 - sum(s.share for s in rows)):.1f}%",
        *(
            [
                f"{100 * beside:.1f}% of the step is kernels running beside another stream's: the shares add them, and"
                " a segment's alone column is the most removing it saves"
            ]
            if (beside := sum(s.share * (1 - s.alone) for s in rows)) >= 0.005
            else []
        ),
        *_unnamed(rows, named),
        *_unowned(rows, known),
        "",
        "by kind of segment (fused: launches left when each light kernel rides with a heavy one; worth: the share of"
        " the step that returns, from the removed launches at the launch cost alone to all the riding kernels take"
        " today):",
        "  kind        share  x/step  kernels -> fused  worth         run by: plugin / provider / framework known to"
        " a plugin op / to a provider op only / other",
    ]
    for label, share, count, kernels, fused, saved, absorbed, split in ledger(rows):
        lines.append(
            f"  {label:10s} {100 * share:5.1f}%  {count:6.1f}  {kernels:7.1f} -> {fused:4.1f}  "
            f"{100 * saved:4.1f}-{100 * absorbed:4.1f}%  " + " / ".join(f"{100 * x:.0f}%" for x in split)
        )
    lines += [
        "",
        " share  alone  x/step  kernels  us each  who runs it; AKLR ops in it | AKLR ops that know its kernels as"
        " baseline",
    ]
    for s in rows[:top]:
        heavy = sorted(zip(s.names, s.us), key=lambda kv: -kv[1])[:5]
        ops = ", ".join(s.ops[:3]) + (", ..." if len(s.ops) > 3 else "")
        known_to = ", ".join(s.known_to[:3]) + (", ..." if len(s.known_to) > 3 else "")
        lines.append(
            f"{100 * s.share:5.1f}%  {100 * s.alone:4.0f}%  {s.per_step:6.1f}  {len(s.names):3d}->{s.launches_fused:<2d}  "
            f"{sum(s.us):7.1f}  "
            f"[{s.label}] {who(s)}; "
            f"{ops or '-'} | {known_to or '-'}"
        )
        lines.append("        " + " + ".join(f"{name or '(unnamed)'} {t:.0f}" for name, t in heavy))
    return "\n".join(lines)


@dataclass(frozen=True)
class Stretch:
    per_step: float  # times a step the kernels run one after another, in this order
    us: tuple[float, ...]  # each kernel's time without the tracer, averaged over the occurrences
    launch: (
        float  # share of the step: the launches removed if the stretch were one launch, at the launch cost
    )
    riding: float  # share of the step: everything but the heaviest kernel
    total: float  # share of the step: the whole stretch
    alone: float = (
        1.0  # share of the stretch's time with no other kernel running: the most removing it can save
    )
    long_light: tuple[int, ...] = ()  # kernels the catalogue calls light that ran past LONG_LIGHT_US a call
    names: tuple[
        str, ...
    ] = ()  # the kernels of the commonest occurrence (what `us` lists), wildcards resolved


_SKIP = 4  # kernels a "..." may stand for
# a light kernel's work is a few us; one past this moves real data (Qwen3.8's _compact_kv, tens of MB in 35 us),
# and riding it into a neighbour does not make that work disappear
LONG_LIGHT_US = 8.0


def _match(names, i: int, patterns: list[str]) -> list[int] | None:
    """The positions of `names` from `i` that `patterns` take: a regular expression takes one kernel, "*" any one
    kernel (an unnamed one, whose family no expression reaches), "..." up to _SKIP kernels of any name (a stretch
    whose order varies between concurrencies); None if they do not."""
    if not patterns:
        return []
    head, rest = patterns[0], patterns[1:]
    if head == "...":
        for skip in range(_SKIP + 1):
            found = _match(names, i + skip, rest)
            if found is not None:
                return list(range(i, i + skip)) + found
        return None
    if i >= len(names) or not (head == "*" or re.search(head, names[i])):
        return None
    found = _match(names, i + 1, rest)
    return None if found is None else [i, *found]


def stretch(survey: chains.Survey, patterns: list[str], kinds: chains.Catalogue = ()) -> Stretch | None:
    """Price a stretch named by its kernels in launch order (each a regular expression on the family name; "*" any
    one kernel, "..." up to four of any name): the candidate a route would replace. Occurrences are found inside
    segments, never across a collective. With the
    catalogue's `kinds`, only the stretch's light kernels ride: a second heavy kernel (another GEMM) does not
    disappear into the first, only its launch does; without them every kernel but the heaviest is taken as riding."""
    over = survey.tracer_us
    # occurrences by the kernels they matched: a "..." takes a varying number, so each sequence is priced on its own
    seqs: dict[tuple[str, ...], dict] = {}
    alone = total_us = 0.0
    for chain in survey.chains:
        i = 0
        while i < len(chain.names):
            at = _match(chain.names, i, patterns)
            if not at:
                i += 1
                continue
            names = tuple(chain.names[j] for j in at)
            seq = seqs.setdefault(names, {"n": 0.0, "sums": [0.0] * len(at), "heavy": [False] * len(at)})
            seq["n"] += chain.per_step
            for k, j in enumerate(at):
                if kinds:
                    seq["heavy"][k] |= (
                        chains.kind(chains.family(names[k]), chain.light[j], kinds) == chains.HEAVY
                    )
                us = max(chain.traced_us[j] - over, 0.0)
                seq["sums"][k] += chain.per_step * us
                total_us += chain.per_step * us
                alone += chain.per_step * (min(chain.alone_us[j], us) if chain.alone_us else us)
            i = at[-1] + 1
    if not seqs:
        return None
    step = survey.step_us
    count = launch = riding = total = 0.0
    for seq in seqs.values():
        us = [v / seq["n"] for v in seq["sums"]]
        top = max(range(len(us)), key=us.__getitem__)
        # a heavy kernel other than the largest keeps its work and gives up its launch only
        others = [survey.launch_us if seq["heavy"][k] else us[k] for k in range(len(us)) if k != top]
        count += seq["n"]
        launch += seq["n"] * (len(us) - 1) * survey.launch_us / step
        riding += seq["n"] * sum(others) / step
        total += seq["n"] * sum(us) / step
    names, main = max(
        seqs.items(), key=lambda kv: kv[1]["n"]
    )  # the commonest sequence, for its kernels' times
    us = tuple(v / main["n"] for v in main["sums"])
    long_light = tuple(k for k in range(len(us)) if kinds and not main["heavy"][k] and us[k] > LONG_LIGHT_US)
    return Stretch(
        per_step=count,
        us=us,
        launch=launch,
        riding=riding,
        total=total,
        alone=alone / total_us if total_us else 1.0,
        long_light=long_light,
        names=names,
    )


def render_stretch(
    patterns: list[str],
    found: Stretch | None,
    survey: chains.Survey,
    floor_us: float | None,
    step_us: float | None = None,
) -> str:
    """`step_us`: the served step (step 1's, without profiler windows) to price against, in place of the trace's."""
    if found is None:
        return "these kernels do not run one after another in this order inside a segment of these steps"
    step = step_us or survey.step_us
    k = survey.step_us / step  # the shares below were taken of the trace's step
    found = Stretch(
        found.per_step,
        found.us,
        found.launch * k,
        found.riding * k,
        found.total * k,
        found.alone,
        found.long_light,
        found.names,
    )
    lines = [
        f"{found.per_step:.1f} times a step, {len(found.names or patterns)} launches, {sum(found.us):.1f} us: "
        f"{100 * found.total:.1f}% of the {step / 1e3:.2f} ms step"
        + (f" (served; the trace's is {survey.step_us / 1e3:.2f} ms)" if step_us else ""),
        "  " + " + ".join(f"{name} {t:.1f}" for name, t in zip(found.names or patterns, found.us)),
        f"as one launch with its heaviest kernel as it is: {100 * found.launch:.1f}% of the step by the launches "
        f"removed, up to {100 * found.riding:.1f}% if the riding kernels' work goes with them",
    ]
    for i in found.long_light:
        lines.append(
            f"(!) {(found.names or patterns)[i]} is light in the catalogue and takes {found.us[i]:.1f} us a "
            "call: it moves data a fused kernel still has to move; price it by its work, not as riding"
        )
    if floor_us is not None:
        gain = found.per_step * (sum(found.us) - floor_us) / step
        lines.append(
            f"as one launch of {floor_us:.1f} us (all its heavy work at that floor): {100 * gain:.1f}% of the step"
        )
    lines.append(
        f"{100 * found.alone:.0f}% of its time runs with no other kernel beside it: removing all of it saves at most "
        f"{100 * found.alone * found.total:.1f}% of the step"
        + (
            " (it runs beside another stream's kernels: price only what is alone)"
            if found.alone < 0.9
            else ""
        )
    )
    return "\n".join(lines)


@dataclass(frozen=True)
class Seam:
    names: tuple[str, ...]  # the kernels before the collective, the collective, the kernels after it
    at: int  # the collective's place in `names`
    per_step: float
    us: tuple[float, ...]  # each one's time without the tracer
    share: float  # of the step


def seams(
    steps, survey: chains.Survey, collective=chains.COLLECTIVE, before: int = 2, after: int = 3
) -> list[Seam]:
    """What sits on both sides of each collective: the last `before` kernels of the segment that ends there, the
    collective, and the first `after` kernels of the next segment. A segment view cuts a step at its collectives
    and so never shows them; a seam is the stretch a kernel that folds the collective would replace (the
    producer's tail publishes, the consumer's head sums). Largest share of the step first."""
    over = survey.tracer_us
    count: dict[tuple, float] = defaultdict(float)
    sums: dict[tuple, list[float]] = {}
    for step in steps:
        kernels = [(chains.family(name), us) for name, us in chains._kernels(step)]
        hits = [i for i, (name, _) in enumerate(kernels) if collective.search(name)]
        for n, i in enumerate(hits):
            lo = max(i - before, hits[n - 1] + 1 if n else 0)
            hi = min(i + 1 + after, hits[n + 1] if n + 1 < len(hits) else len(kernels))
            key = (tuple(name for name, _ in kernels[lo:hi]), i - lo)
            count[key] += 1
            row = sums.setdefault(key, [0.0] * (hi - lo))
            for k, (_, us) in enumerate(kernels[lo:hi]):
                row[k] += max(us - over, 0.0)
    out = []
    for (names, at), c in count.items():
        us = tuple(s / c for s in sums[(names, at)])
        out.append(Seam(names, at, c / len(steps), us, c / len(steps) * sum(us) / survey.step_us))
    return sorted(out, key=lambda s: -s.share)


def render_seams(found: list[Seam], survey: chains.Survey, top: int = 10) -> str:
    total = sum(s.per_step for s in found)
    lines = [
        f"{total:.0f} collectives a step; the kernels around them (| the collective |), by the share of the "
        f"{survey.step_us / 1e3:.2f} ms step they take together, heavy kernels included: not a price (`stretch` "
        "prices a run of them)",
        " share  x/step  us  kernels",
    ]
    for s in found[:top]:
        parts = [f"{name or '(unnamed)'} {us:.1f}" for name, us in zip(s.names, s.us)]
        parts[s.at] = f"| {parts[s.at]} |"
        lines.append(f"{100 * s.share:5.1f}%  {s.per_step:6.1f}  {sum(s.us):5.1f}  " + "  ".join(parts))
    return "\n".join(lines)
