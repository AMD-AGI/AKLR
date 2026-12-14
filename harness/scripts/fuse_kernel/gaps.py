"""Gaps: each kernel of a served step against its floor, and what closing the gap would take.

A step's time is its kernels' time. `gaps` ranks the kernel families of one phase of a step by what they would
return at their floor (`calls x (time - floor)`, as a share of the served step) and says, for each, who runs it
and so who can take it:

  provider    a kernel of an AKLR op behind aiter's plugin interface: a faster kernel for that op at the served
              rows (a schema for KernelForge, e.g. shepherd's candidates)
  plugin      a kernel of an AKLR op of the SGLang or vLLM plugin: a faster kernel inside that op
  coverage    a framework kernel some AKLR op lists as its baseline: the op exists and does not serve here
              (with --opcheck: a committed file opcheck found right and faster at these rows, to be listed)
  no kernel   ... where opcheck found no committed file right and 1.05x faster at these rows: a new kernel
  new op      a framework kernel no AKLR op knows: an op (a contract) comes first
  coverage?   a "new op" kernel launched next to a multi-kernel op's own, as often: that call's other stage, the
              census having run a stand-in scenario whose baseline picked another kernel for it
  glue        torch's generic kernels (a fill, a copy, a cast): the framework's own glue, nobody's op; it goes
              into a neighbour (a fusion) or is fixed where the framework calls it

A kernel family can run at several sites of a step with different shapes (AKLR's `gemm`, hipBLASLt's `Cijk_...`):
`gaps` counts each site apart, a site being the family with the families launched before and after it in its
chain (`prev>family>next`, `|` at a chain's ends). A catalogue `floors` table, `{pattern: floor}`, the first match
winning, gives a site's floor: `before>kernel>after` matches each part on its own (an empty part matches anything),
a pattern without `>` the family alone.

A floor is `max(FIXED_US, bytes / HBM_READ, flops / rate)` per call, from such a `floor`:
`{"mb": weights read per call, "kb_per_row": read per row, "gflop_per_row": ..., "dtype": "bf16|fp8|fp4"}` (and
`"scenario"`, the op's scenario directory at that site, where its family runs at several shapes), or for
experts `{"experts": E, "top_k": k, "mb_per_expert": ...}` (the experts a call reads, at uniform routing: served
routing reads fewer; `"experts_hit"` gives the number read), and `"rows"` where a site's calls see other rows than
the step's (a batch-axis op, a draft model). `"stages": n` adds STAGE_US for each hand-off between dependent stages
inside one launch. `"remote_kb_per_row"` is what a row sends to the other ranks (an all-to-all, a gather inside
the kernel), priced at REMOTE_WRITE where the HBM's rate prices the rest: the payload, the op's floor (an LL
protocol's lines, 8 B of data a 16 B line, send twice it: that build's floor, not the op's). `"fold": true`
adds FOLD_US for a kernel whose workgroups store
partials and fold them across CUs (split-K, a fused front): that wait does not shrink with the bytes. A kernel with
no floor is listed by its time, so its floor can be added. HBM_READ is what a pure-DMA read reaches on MI355X; GEMMs
that stream bf16 weights reach 5.5-6.1 TB/s, within 1.13x of their floor, which DONE covers.

A site whose schema the run served and that the catalogue gives no floor gets the kernel optimization book's
(`--book`: a checkout holding the book's `roofline.py`, `harness/scripts/kernel_book/`; `--tree`: the checkout
the server ran, where the schema files are): the book's floor of the schema's workload nearest the site's rows, for
the ops it models (GEMMs, the MoE, paged logits); none for the others.

Who runs a site comes first from the server log (`AKLR_TRACE=all`): the schema files it served (a `kernel=` line
names a file by its kernel's hash, read from the files under `--tree`, default the current checkout) that launch
the site's family, or, with no census of that build, whose scenario the kernel's raw name keeps
(`gemm_n7168_k1536_tiled_0`); else from the census by family name. A site's gap counts only its time with no
other kernel running (`chains`' alone time): work beside a longer kernel on another stream returns nothing.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from . import chains, segments

# bytes/s, the most a card reads from HBM. Measured on MI355X with a pure-DMA microbenchmark: buffer_load straight
# into LDS, no math, 256 workgroups each streaming its own 2 MB: about 24 GB/s a CU, 6.2 TB/s a card, within 3% over
# the wave and stage counts tried (L2 hits reach 68-71 GB/s a CU). The book's formula rate, 6.59, no kernel was seen
# to read at.
HBM_READ = 6.2e12
RATES = {"bf16": 1749e12, "fp16": 1749e12, "fp8": 3200e12, "fp4": 3200e12}  # FLOP/s, the book's formula rates
# the shortest a kernel takes: an empty kernel's own time on MI355X (1.55-1.62 us, any grid). Not added to a
# stream's time: in served traces a kernel that streams its bytes hides it (Kimi-K3, both frameworks: a 22 MB weight
# read in 3.84 us against 3.36 of bytes, 51 MB in 7.92 against 7.80, 84 MB in 12.0 against 12.7), so a floor of
# a launch plus the bytes plus a tail priced those kernels at twice their time and called slower ones done
FIXED_US = 1.6
DONE = 1.3  # a kernel within this factor of its floor has nothing left to take (ledger.md, Three sources)
# a kernel this much faster than its floor has its floor wrong; within it, the roofs' own spread (the xGMI write
# roof 315-340 GB/s, the tracer's 1 us): Kimi-K3 SGLang 1.0.0's all-reduces at 384 rows run 0.6-6% under theirs
UNDER = 1.1
LAUNCH_BOUND_US = 2.0  # a floor under this is a launch's worth: no faster kernel takes the gap, a fusion does
LIGHT_US = 6.0  # ... when the kernel itself takes no more than this: a slower one needs a faster kernel
SUSPECT = 8.0  # a kernel this many times its catalogue floor: the floor's bytes are likelier wrong (Kimi-K3's
# _m128_expert_shared floored as its shared expert alone, 3.3 us against 52.6, ranked first at 12% of the step)
FOLD_US = 4.5  # store, wait for the tile's other K slices, fold: 4-5 us an item on MI355X, whatever the bytes
STAGE_US = 1.5  # a hand-off between dependent stages inside one launch costs about a launch's floor
# a cross-rank hand-off (flags written to the peers and waited for) on top of the writes: an 8-rank two-stage
# all-reduce's time at 64 rows, measured in a graph replay, is its bytes at REMOTE_WRITE plus 2-3 us
SYNC_US = 2.5
REMOTE_WRITE = 330e9  # B/s a rank writes to its peers over xGMI, 8 MI355X: the same whatever the allocation,
# cache bits, write width or grid (12-08), so a kernel that sends its bytes to the other ranks is bound by it


def _uniform_hit(experts: int, top_k: int, rows: int) -> float:
    return experts * (1 - (1 - top_k / experts) ** rows)


def _hit_at(measured: dict, rows: int, experts: int, top_k: int) -> float:
    """The experts a call at `rows` reads, from `{rows: experts}` measured at other row counts: linear between
    two of them (the count is concave in the rows, so the chord is under it and the floor stays a floor), and
    past the ends the nearest one's share of uniform routing's count (Kimi-K3 vLLM's 40 rows between SGLang's
    measured 8 and 64: the nearest, 280, floored its MoE at 1.8x its time)."""
    points = sorted((int(r), float(n)) for r, n in measured.items())
    for (r0, n0), (r1, n1) in zip(points, points[1:]):
        if r0 <= rows <= r1:
            return n0 + (n1 - n0) * (rows - r0) / (r1 - r0)
    r, n = points[0] if rows < points[0][0] else points[-1]
    return n * _uniform_hit(experts, top_k, rows) / _uniform_hit(experts, top_k, r)


def _hit_past(spec: dict | None, rows: int) -> str:
    """A note for a floor whose experts_hit was not measured at its rows: the chord between two row counts measured
    (a lower bound: the count is concave in the rows), or carried past them."""
    given = (spec or {}).get("experts_hit")
    if not isinstance(given, dict) or _rows_of(spec, rows) is None:
        return ""
    measured = sorted(int(r) for r in given)
    at = _rows_of(spec, rows)
    if at in measured:
        return ""
    if measured[0] < at < measured[-1]:
        below, above = max(r for r in measured if r < at), min(r for r in measured if r > at)
        return (
            f"its experts_hit is interpolated at {at} rows between {below} and {above} measured: a lower bound, "
            "a floor's alone (`fuse_kernel routes` on a capture at these rows measures it)"
        )
    return (
        f"its experts_hit is carried from {measured[0]}-{measured[-1]} rows to {at}: an estimate, "
        "`fuse_kernel hits` on a capture at these rows settles it"
    )


def _rows_of(spec: dict | None, rows: int) -> int | None:
    return int((spec or {}).get("rows", rows)) if spec else None


def floor_us(spec: dict, rows: int) -> float:
    """A kernel call's floor from its catalogue `floor` spec at `rows` rows (or the spec's own `rows`)."""
    rows = int(spec.get("rows", rows))
    mb = float(spec.get("mb", 0.0)) + rows * float(spec.get("kb_per_row", 0.0)) / 1e3
    if "experts" in spec:
        experts, top_k = int(spec["experts"]), int(spec["top_k"])
        hit = _uniform_hit(experts, top_k, rows)  # distinct experts expected at uniform routing
        given = spec.get("experts_hit", hit)  # a number, or {rows: number} measured at several row counts
        hit = float(_hit_at(given, rows, experts, top_k) if isinstance(given, dict) else given)
        mb += hit * float(spec["mb_per_expert"])
    flops = rows * float(spec.get("gflop_per_row", 0.0)) * 1e9
    rate = RATES[spec.get("dtype", "bf16")]
    fold = FOLD_US if spec.get("fold") else 0.0
    stages = STAGE_US * max(int(spec.get("stages", 1)) - 1, 0)
    remote = rows * float(spec.get("remote_kb_per_row", 0.0)) * 1e3 / REMOTE_WRITE
    work = max(mb * 1e6 / HBM_READ, flops / rate, remote) * 1e6
    sync = SYNC_US if remote else 0.0
    return max(FIXED_US, work) + fold + stages + sync


def site(names: tuple[str, ...], i: int) -> str:
    """The `prev>family>next` key of a chain's i-th kernel."""
    before = names[i - 1] if i > 0 else "|"
    after = names[i + 1] if i + 1 < len(names) else "|"
    return f"{before}>{names[i]}>{after}"


def check_floors(floors: dict) -> None:
    """Every `floors` pattern at once: a family pattern or before>kernel>after, each part a regular expression."""
    import re

    bad = []
    for pattern in floors:
        if pattern.startswith("raw:"):
            pattern = pattern[4:]
        parts = pattern.split(">") if ">" in pattern else [pattern]
        if len(parts) not in (1, 3):
            bad.append(
                f"{pattern!r}: neither a family pattern nor before>kernel>after (no `>` inside a part)"
            )
            continue
        for part in parts:
            try:
                re.compile(part)
            except re.error as e:
                bad.append(f"{pattern!r}: {part!r} is not a regular expression ({e})")
    if bad:
        raise ValueError("floors:\n  " + "\n  ".join(bad))


def floor_spec(key: str, floors: dict, raw: str = "") -> dict | None:
    """The first `floors` entry that matches the site: a pattern `before>kernel>after` matches each part on its own
    (an empty part matches anything); a pattern without `>` matches the kernel family alone; `raw:<expression>`
    matches the site's raw kernel name, which keeps what the family drops (a GEMM's shape or tile: one family can
    run four shapes)."""
    import re

    parts = key.split(">")
    for pattern, spec in floors.items():
        if pattern.startswith("raw:"):
            if raw and re.search(pattern[4:], raw):
                return spec
            continue
        wanted = pattern.split(">") if ">" in pattern else ["", pattern, ""]
        if len(wanted) != 3:
            raise ValueError(f"floors: {pattern!r} is neither a family pattern nor before>kernel>after")
        if all(not w or re.search(w, p) for w, p in zip(wanted, parts)):
            return spec
    return None


def unmatched_floors(sites, floors: dict, raws: dict | None = None) -> list[str]:
    """The `floors` patterns no site of the step matches: another row count's kernels, another build's, or keyed by
    other neighbours than these steps launch around the same family; they price nothing here."""
    keys = list(sites)
    raws = raws or {}
    return [p for p in floors if not any(floor_spec(k, {p: floors[p]}, raws.get(k, "")) for k in keys)]


@dataclass(frozen=True)
class Gap:
    site: str  # prev>family>next
    per_step: float  # calls a step
    us: float  # a call's time, the tracer's share removed
    share: float  # of the step: per_step x us
    who: str  # provider, plugin, coverage, no kernel, new op
    ops: tuple[str, ...]  # the AKLR ops that run it, or list it as their baseline
    floor_us: float | None = None
    gap: float | None = None  # of the step: per_step x (us - floor), if a floor is known
    schemas: tuple[str, ...] = ()  # the committed schema files whose kernel launches this family (the census)
    alone: float = 1.0  # share of its time with no other kernel running: the gap counts this part only
    floor_from: str = ""  # catalogue, book
    raw: str = ""  # the site's most frequent raw kernel name
    note: str = ""  # why the role is what it is, where the served log decided it
    # the op's scenario at this site, where its floor names one (a family run at several shapes)
    scenario: str = ""

    @property
    def family(self) -> str:
        return self.site.split(">")[1]

    @property
    def attainment(self) -> float | None:
        return self.floor_us / self.us if self.floor_us and self.us else None

    @property
    def adjusted(self) -> float | None:
        """The gap as SKILL step 6 prices it: nothing within 1.3x of its floor (done), halved within 1.5x (a
        near-floor kernel's traced saving overshoots), whole where it is further (bytes a rewrite no longer reads)."""
        if self.gap is None:
            return None
        if (self.attainment or 0) >= 1 / DONE:
            return 0.0
        return self.gap / 2 if (self.attainment or 0) >= 1 / 1.5 else self.gap


def schema_files(census_lines, framework: str | None = None) -> dict[str, set[str]]:
    """{kernel family: the schema files whose kernel launches it} from census records; `framework`: leave out the
    other framework's plugin files, as `segments.owners`."""
    found: dict[str, set[str]] = defaultdict(set)
    for line in census_lines:
        if line.strip():
            record = json.loads(line)
            parts = record.get("schema", "?").split("/")
            if framework and parts[:2] == ["aklr", "plugins"] and parts[2:3] in (["sglang"], ["vllm"]):
                if parts[2] != framework:
                    continue
            for name, _ in (record.get("kernel") or {}).get("kernels", []):
                found[chains.family(name)].add(record.get("schema", "?"))
    return found


def served_files(log_lines) -> dict[tuple[str, str], str]:
    """{(scenario, kernel hash prefix): contract} of the schema files the run served (`[aklr op] ... result=served
    kernel=<language>:<scenario>:<hash>`)."""
    found = {}
    for line in log_lines:
        if "[aklr op]" not in line or "result=served" not in line:
            continue
        fields = dict(f.split("=", 1) for f in line.split() if "=" in f)
        parts = fields.get("kernel", "-").split(":")
        if len(parts) == 3:
            found[(parts[1], parts[2])] = fields.get("contract", "?").split("@")[0]
    return found


_AXES = ("m", "n_tokens", "n_rows", "batch", "n_requests")
_REQUEST_AXES = ("batch", "n_requests")


def served_requests(log_lines) -> dict[int, float]:
    """{requests a step: share of the logged steps} from SGLang's `Decode batch, #running-req: N` lines (one every
    few dozen steps of the counted run): the rows a level serves, which a profiler window's steps can miss."""
    found: dict[int, int] = defaultdict(int)
    for line in log_lines:
        if "Decode batch" in line and (m := re.search(r"#running-req: (\d+)", line)):
            found[int(m[1])] += 1
    total = sum(found.values())
    return {n: c / total for n, c in sorted(found.items())} if total else {}


# a fallback for want of what the tree holds, not a decision at these rows (no_workload, not_qualified)
_UNMEASURED = ("not_measured", "no_schema", "no_measured")


def never_served(log_lines) -> dict[str, dict[str, int]]:
    """{contract: {reason: calls}} of the ops the log shows falling back and never serving, for want of measured
    values or schemas: the tree does not take them anywhere in this run (vLLM 0.35.0 on PR #574's tree: kda_core,
    kda_pre_fp8, layer_post and latent_up_proj, all not_measured)."""
    served: set[str] = set()
    reasons: dict[str, dict[str, int]] = {}
    for line in log_lines:
        if "[aklr op]" not in line:
            continue
        fields = dict(f.split("=", 1) for f in line.split() if "=" in f)
        contract = fields.get("contract", "?")
        if fields.get("result") == "served":
            served.add(contract)
        elif fields.get("reason") in _UNMEASURED:
            got = reasons.setdefault(contract, {})
            got[fields["reason"]] = got.get(fields["reason"], 0) + 1
    return {c: r for c, r in sorted(reasons.items()) if c not in served}


def _point(line: str) -> tuple[dict[str, str], int, str] | None:
    """A traced point's fields, its rows and the axis they are on (its first row axis: m, n_tokens, n_rows, batch,
    n_requests)."""
    if "[aklr op]" not in line or "point=" not in line:
        return None
    fields = dict(f.split("=", 1) for f in line.split() if "=" in f)
    axes = dict(a.split("=", 1) for a in line.split("point=", 1)[1].split(" ")[0].split(",") if "=" in a)
    axis = next((a for a in _AXES if a in axes), None)
    if axis is None or not axes[axis].isdigit():
        return None
    return fields, int(axes[axis]), axis


def served_points(log_lines) -> list[tuple[str, int, bool, tuple[str, str] | None, str]]:
    """(contract, rows, served, (scenario, hash) of the served kernel or None, the rows' axis) of each point the log
    traces."""
    out = []
    for line in log_lines:
        if not (point := _point(line)):
            continue
        fields, rows, axis = point
        parts = fields.get("kernel", "-").split(":")
        kernel = (parts[1], parts[2]) if len(parts) == 3 else None
        contract = fields.get("contract", "?").split("@")[0]
        out.append((contract, rows, fields.get("result") == "served", kernel, axis))
    return out


def baselines_at(census_lines, framework: str | None = None) -> dict[tuple[str, str, int], set[str]]:
    """{(contract, axis, value): the kernel families its baseline launches there} from census records (a stand-in
    point's too, census --rows past the listed workloads): what the framework runs for the op's call at that point,
    torch's generic kernels left out (segments.owners' rule)."""
    out: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    for line in census_lines:
        if not line.strip():
            continue
        record = json.loads(line)
        parts = Path(record.get("schema", "")).parts
        where = parts[2] if len(parts) > 2 and parts[:2] == ("aklr", "plugins") else "?"
        if framework and where in segments._FRAMEWORKS and where != framework:
            continue
        families = {
            chains.family(name)
            for name, _ in (record.get("baseline") or {}).get("kernels", [])
            if not chains._MOVER.search(chains.family(name))
        }
        for axis, value in (record.get("axes") or {}).items():
            if families and isinstance(value, int):
                out[(record.get("contract", "?").split("@")[0], axis, value)] |= families
    return dict(out)


def fallback_scenarios(log_lines, contracts: set[str], rows: set[int]) -> set[str]:
    """The scenarios of `contracts` the log traces falling back at any of `rows`."""
    out = set()
    for line in log_lines:
        if not (point := _point(line)) or point[0].get("result") == "served" or point[1] not in rows:
            continue
        if point[0].get("contract", "?").split("@")[0] in contracts and point[0].get("scenario"):
            out.add(point[0]["scenario"])
    return out


def opcheck_verdict(records, scenarios: set[str], rows: int, least: float = 1.05) -> tuple[str, str] | None:
    """What `opcheck --json` found at a coverage site: ("list", why) where a committed file is right and `least`
    faster than the baseline on both of opcheck --cold's clocks, ("none", why) where it timed the rows and
    no file is, None where it has no record there. Coverage names an op that does not serve here; whether a listing
    closes it, or no committed kernel can (Kimi-K3's gemm_n7168_k3584 at 128 rows: 1.02x validate, 0.91x replay), only a timing tells."""
    from .opcheck import by_row  # served inputs over the contract's; --set's points are no listing's evidence

    at = by_row([r for r in records if r.get("scenario") in scenarios]).get(rows, [])
    base = [r for r in at if r.get("contender") == "baseline" and r.get("validate_us") and r.get("cold_us")]
    if not base:
        return None
    bv, bc = min(r["validate_us"] for r in base), min(r["cold_us"] for r in base)
    # a file that ran out of memory there was not measured: it settles nothing either way
    files = [
        r
        for r in at
        if r.get("contender") != "baseline" and not str(r.get("right", "")).startswith("UNMEASURED")
    ]
    right = [r for r in files if r.get("right") == "yes" and r.get("validate_us") and r.get("cold_us")]
    if not right and len(files) < len([r for r in at if r.get("contender") != "baseline"]):
        return None
    if not right:
        why = (
            f"opcheck: no committed file is right at {rows} rows ({len(files)} tried)"
            if files
            else f"opcheck: no committed file runs {rows} rows"
        )
        return "none", why
    best = max(right, key=lambda r: min(bv / r["validate_us"], bc / r["cold_us"]))
    v, c = bv / best["validate_us"], bc / best["cold_us"]
    if min(v, c) >= least:
        return (
            "list",
            f"opcheck: {best['contender']} is right at {rows} rows, {v:.2f}x / {c:.2f}x cold: list it",
        )
    return (
        "none",
        f"opcheck: the best committed file at {rows} rows reads {v:.2f}x / {c:.2f}x cold: a new kernel",
    )


def with_unmeasured(found: list[Gap], log_lines) -> list[Gap]:
    """Coverage sites of an op the log declined as not_measured (committed files with no measurement, scenario=-):
    nothing to write or list, CI measures them (Kimi-K3 vLLM's kda_core and latent_up_proj served nothing)."""
    unmeasured = set()
    for line in log_lines:
        if "[aklr op]" in line and "reason=not_measured" in line and " scenario=- " in line:
            fields = dict(f.split("=", 1) for f in line.split() if "=" in f)
            unmeasured.add(fields.get("contract", "?").split("@")[0])
    out = []
    for g in found:
        named = {o.split(":", 1)[-1].split("@")[0] for o in g.ops}
        if g.who.startswith("coverage") and named & unmeasured:
            why = f"{', '.join(sorted(named & unmeasured))}: committed, not measured (CI's bot measures it), serves nothing yet"
            g = replace(g, note="; ".join(n for n in (g.note, why) if n))
        out.append(g)
    return out


def with_opcheck(found: list[Gap], log_lines, records, rows: int, requests: int | None = None) -> list[Gap]:
    """Coverage sites settled by opcheck's records: `coverage` stays where a file can be listed, `no kernel` where
    none can serve these rows (a new kernel, or a configuration row the kernel lacks)."""
    out = []
    timed = {r.get("scenario") for r in records}
    for g in found:
        if g.who == "coverage":
            contracts = {o.split(":", 1)[-1].split("@")[0] for o in g.ops}
            verdict = None
            for r in sorted({rows} | ({requests} if requests else set())):
                fell = fallback_scenarios(log_lines, contracts, {r})
                if g.scenario:  # the floor names the site's shape
                    fell &= {g.scenario}
                elif len(fell) > 1:  # a contract of several shapes (gemm): which one runs here is not known
                    if fell & timed:
                        verdict = verdict or (
                            "",
                            f"opcheck timed {', '.join(sorted(fell & timed))[:80]}, one of the {len(fell)} "
                            f"scenarios falling back at {r} rows: name this site's in its floor to settle it",
                        )
                    continue
                verdict = verdict or opcheck_verdict(records, fell, r)
            if verdict and not verdict[0]:
                g = replace(g, note="; ".join(n for n in (g.note, verdict[1]) if n))
            elif verdict:
                g = replace(
                    g,
                    who="coverage" if verdict[0] == "list" else "no kernel",
                    note="; ".join(n for n in (g.note, verdict[1]) if n),
                )
        out.append(g)
    return out


def rows_check(points, rows: int, requests: int | None = None) -> str | None:
    """A note when no point the log traces has `rows` (or, for an op keyed by them, `requests`) on its row axis: a
    verify's rows are the requests times its tokens only until the server pads them to a graph's size (Kimi-K3.1 at
    48 requests ran 90, 100 and 110 rows), and a site priced at rows serving never ran reads the wrong floor and
    the wrong files. None when the log has the rows, or traces no point."""
    seen: dict[int, int] = {}
    for point in points:
        seen[point[1]] = seen.get(point[1], 0) + 1
    if not seen or rows in seen or (requests is not None and requests in seen):
        return None
    near = sorted(seen, key=lambda r: (abs(r - rows), r))[:4]
    return (
        f"(!) no point the log traces has {rows} rows; the nearest it has: "
        + ", ".join(f"{r} ({seen[r]} lines)" for r in sorted(near))
        + ": a verify's rows are padded to a graph's size; run with --rows of the log's"
    )


def kernel_hash(schema: dict) -> str:
    """The hash a served line names a schema's kernel by (`kernel=<language>:<scenario>:<hash>`): the first 12 hex
    of the sha256 of its entry point and sources, as AKLR's `KernelSpec.content_hash`; not the file's name."""
    kernel = schema.get("kernel") or {}
    parts = {
        "entry_point": kernel.get("entry_point", ""),
        "sources": [[s["path"], s["content"]] for s in kernel.get("sources", [])],
    }
    text = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


_KERNEL_DEF = re.compile(
    r"^\s*@\w+\.kernel\b[^\n]*\n\s*def (\w+)\("  # a FlyDSL kernel
    r"|__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?void\s+(\w+)\s*\(",  # a HIP one
    re.M,
)
_KERNEL_NAME = re.compile(
    r"@\w+\.kernel\(\s*name\s*=\s*f?[\"'](\w+)"
)  # a FlyDSL kernel launched under another name


def served_in_tree(
    served: dict[tuple[str, str], str], tree: Path, defines: dict[str, set[str]] | None = None
) -> dict[str, str]:
    """{schema path under `tree`: contract} of the files the run served: the scenario's files whose kernel hash
    the served line names. `defines`, if given, gets {kernel its sources define: those paths} (a FlyDSL kernel,
    `@flyc.kernel` over its `def`, launches under its function's name)."""
    out = {}
    for scenario in {sc for sc, _ in served}:
        for path in tree.glob(f"aklr/plugins/**/impls/*/{scenario}/*.json"):
            try:
                schema = json.loads(path.read_text())
                found = kernel_hash(schema)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if (scenario, found) in served:
                rel = str(path.relative_to(tree))
                out[rel] = served[(scenario, found)]
                for source in schema["kernel"].get("sources", []) if defines is not None else ():
                    for flydsl, hip in _KERNEL_DEF.findall(source.get("content", "")):
                        defines.setdefault(flydsl or hip, set()).add(rel)
                    for named in _KERNEL_NAME.findall(source.get("content", "")):  # its literal start
                        defines.setdefault(named, set()).add(rel)
    return out


def served_not_in_tree(served: dict[tuple[str, str], str], tree: Path) -> dict[tuple[str, str], str]:
    """The served kernels (`served_files`' entries) no schema file under `tree` holds: `tree` is not the checkout
    the server ran, and their sites read no owner (Kimi-K3 SGLang's W8A16 linears, `k3_w8a16_mid_*`, read as
    nobody's against a tree from before them)."""
    held = set()
    for scenario in {sc for sc, _ in served}:
        for path in tree.glob(f"aklr/plugins/**/impls/*/{scenario}/*.json"):
            try:
                held.add((scenario, kernel_hash(json.loads(path.read_text()))))
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return {key: contract for key, contract in served.items() if key not in held}


def _hash_of(path: str, tree: Path | None, cache: dict) -> str:
    """A schema file's kernel hash under `tree`, read once."""
    if ("hash", path) not in cache:
        try:
            cache[("hash", path)] = kernel_hash(json.loads(((tree or Path.cwd()) / path).read_text()))
        except (OSError, ValueError, KeyError, TypeError):
            cache[("hash", path)] = ""
    return cache[("hash", path)]


def route_code(tree: Path, family: str, cache: dict) -> str | None:
    """The plugin directory under `tree` whose Python names a kernel `family` (a string starting with it:
    f"k31_dcp_combine_m{mmax}..."): a kernel AKLR's route code builds outside any schema, a monokernel's stage."""
    if "texts" not in cache:
        texts: dict[str, list[str]] = defaultdict(list)
        for path in sorted((tree / "aklr/plugins").glob("**/*.py")):
            try:
                texts[str(path.parent.relative_to(tree / "aklr/plugins"))].append(path.read_text())
            except (OSError, UnicodeDecodeError):
                continue
        cache["texts"] = {where: "\n".join(parts) for where, parts in texts.items()}
    named = re.compile(rf"""f?["']{re.escape(family)}(?:_|["'])""")
    found = [where for where, text in cache["texts"].items() if named.search(text)]
    # a monokernel's glue names the framework kernels it replaces too: it owns one only where nothing else does
    return next((w for w in found if "monokernels" not in w), None) or next(iter(found), None)


# the book's roofline in a checkout: under harness/scripts/kernel_book since the book's tools left its pages, under
# the book's analysis/ before
ROOFLINES = (
    "harness/scripts/kernel_book/roofline.py",
    "harness/skills/kernel-optimization-book/analysis/roofline.py",
)


def roofline(checkout: Path) -> Path | None:
    """The book's roofline.py in ``checkout``, else None."""
    return next((checkout / r for r in ROOFLINES if (checkout / r).is_file()), None)


def book_floor(book: Path, tree: Path, schema: str, rows: int, cache: dict) -> float | None:
    """The book's floor (roofline.py) of the schema's workload nearest `rows` on its varying axis, us."""
    if schema not in cache:
        script = roofline(book) or book / ROOFLINES[0]
        try:
            done = subprocess.run(
                [sys.executable, str(script), str(tree / schema), "--json"],
                cwd=book,
                env={**os.environ, "PYTHONPATH": str(book)},
                capture_output=True,
                text=True,
                timeout=300,
            )
            cache[schema] = [json.loads(x) for x in done.stdout.splitlines() if x.startswith("{")]
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
            cache[schema] = []
    rows_ = [r for r in cache[schema] if r.get("floor_us") is not None]
    if not rows_:
        return None
    axis = next((a for a in _AXES if a in rows_[0]["axes"]), None)
    if axis is None:
        return None
    best = min(rows_, key=lambda r: abs(int(r["axes"][axis]) - rows))
    floor = float(best["floor_us"])  # the book's: its read probe's 1.2 us fixed cost and the bytes
    return max(FIXED_US, floor - 1.2)  # as floor_us counts a catalogue floor


_UPSTREAM_WHOLE = re.compile(r"mono|whole_layer|megakernel|persistent_layer", re.I)


def who(owner, serving: set[str] | None) -> tuple[str, tuple[str, ...]]:
    """Who runs a kernel family, from `segments.owners`' entry for it, as `segments.table` reads it."""
    mine = set(owner["op"]) if owner else set()
    if serving is not None:
        mine = {o for o in mine if o[1] in serving}
    elif owner and owner["baseline"]:
        mine = set()  # no log to tell: a name on both sides is taken for the framework's
    if mine:
        plugin = sorted(f"{w}:{c}" for w, c in mine if w in ("sglang", "vllm"))
        return (
            ("plugin", tuple(plugin)) if plugin else ("provider", tuple(sorted(f"{w}:{c}" for w, c in mine)))
        )
    if owner and (owner["baseline"] or owner["op"]):
        return "coverage", tuple(sorted(f"{w}:{c}" for w, c in owner["baseline"] | owner["op"]))
    return "new op", ()


def near_owner(owner, site: str, families_of: dict) -> dict | None:
    """`owner` (a family's `segments.owners` entry) cut to the ops that can run this site: a model's op runs it
    where a kernel beside it is one of its families (their digits aside: hipBLASLt's split-K reduce is PostGSU8 at
    one shape, PostGSU16 at another); aiter's ops, a GEMM for any caller, run any. Kimi-K3 SGLang's Cijk_Alik read
    as kimi_k3_kda_in_proj's at every site, its largest the MLA q_b, v bmm and lm_head GEMMs, none of them beside a
    kernel of the KDA in-proj's baseline. All cut away: the entry whole."""
    if not owner or not families_of:
        return owner
    names = site.split(">")
    # a neighbour of the site's own family tells nothing: a GEMM after a GEMM
    bare = [re.sub(r"\d+", "", n) for n in names[::2] if n != names[1]]

    def runs(op) -> bool:
        return op[0] == "aiter" or any(re.sub(r"\d+", "", f) in bare for f in families_of.get(op, ()))

    cut = {role: {op for op in ops if runs(op)} for role, ops in owner.items()}
    return cut if any(cut.values()) else owner


def gaps(
    survey: chains.Survey,
    known,
    rows: int,
    floors: dict,
    step_us: float | None = None,
    serving: set[str] | None = None,
    files: dict[str, set[str]] | None = None,
    served: dict[tuple[str, str], str] | None = None,
    book: Path | None = None,
    tree: Path | None = None,
    points: list | None = None,
    requests: int | None = None,
    baselines: dict | None = None,
) -> list[Gap]:
    """The step's kernel sites, the largest gap first, then those with no floor by their share. `step_us`: the
    served step (step 1's), in place of the trace's. `floors`: the catalogue's `floors` table. `points`: the log's
    `served_points`: a site's files narrow to those served at `rows`, and an op whose points at `rows` all fell back
    does not run it there (coverage). `baselines` (baselines_at): where the op's baseline at those rows launches a
    kernel the step never does, the step's calls are not the op's (the framework calls past its route; the log's
    fallbacks are of other calls, a capture's sweep of sizes): the site is off the op's path, not its coverage."""
    over, step = survey.tracer_us, step_us or survey.step_us
    families_of: dict = defaultdict(set)  # an op's families, baseline and kernel: where it can run a site
    for family, owner in known.items() if isinstance(known, dict) else ():
        for ops in owner.values():
            for op in ops:
                families_of[op].add(family)
    check_floors(floors)
    cache: dict = {}
    defines: dict[str, set[str]] = {}
    code: dict = {}
    in_tree = served_in_tree(served, tree or Path.cwd(), defines) if served else {}
    calls: dict[str, float] = defaultdict(float)
    time: dict[str, float] = defaultdict(float)
    alone: dict[str, float] = defaultdict(float)
    raw: dict[str, str] = {}
    for chain in survey.chains:
        for i, t in enumerate(chain.traced_us):
            key = site(chain.names, i)
            if chain.raw:
                raw.setdefault(key, chain.raw[i])
            own = max(t - over, 0.0)
            calls[key] += chain.per_step
            time[key] += chain.per_step * own
            alone[key] += chain.per_step * (min(chain.alone_us[i], own) if chain.alone_us else own)
    for (
        cut
    ) in survey.collectives:  # a collective between two chains: its own site, its neighbours the chains' ends
        key = ">".join(cut.names)
        own = max(cut.traced_us[0] - over, 0.0)
        raw.setdefault(key, cut.raw[0])
        calls[key] += cut.per_step
        time[key] += cut.per_step * own
        alone[key] += cut.per_step * min(cut.alone_us[0], own)
    launched = {chains.family(n) for chain in survey.chains for n in chain.names}
    launched |= {chains.family(n) for cut in survey.collectives for n in cut.names}
    out = []
    for key, n in calls.items():
        family = key.split(">")[1]
        us = time[key] / n
        lone = alone[key] / time[key] if time[key] else 1.0
        spec = floor_spec(key, floors, raw.get(key, ""))
        mine = tuple(sorted((files or {}).get(family, ())))
        if spec and spec.get("scenario"):  # the floor names the site's shape: its schemas only
            mine = tuple(p for p in mine if f"/{spec['scenario']}/" in p)
        elif key in raw:  # a raw name that keeps its scenario's shape (AKLR's gemm_n6144_k7168_...) names it
            named = tuple(p for p in mine if raw[key].startswith(p.rsplit("/", 2)[-2] + "_"))
            mine = named or mine
        live = {p: in_tree[p] for p in mine if p in in_tree}
        if not live and key in raw:  # no census of this build: the served files whose scenario the name keeps
            live = {
                p: c
                for p, c in in_tree.items()
                if raw[key] == p.rsplit("/", 2)[-2] or raw[key].startswith(p.rsplit("/", 2)[-2] + "_")
            }
        if (
            not live and not mine
        ):  # nor a census entry: the served files whose sources define a kernel so named
            named = defines.get(family) or {
                p for k, ps in defines.items() if k.startswith(family + "_") for p in ps
            }
            live = {p: in_tree[p] for p in sorted(named)}
        if (
            not live and not mine
        ):  # or whose contract launches its kernel under its own name, or a build of it
            # (kimi_k3_attn_res_all_reduce launches kimi_k3_attn_res_all_reduce_prefix_norm[_fp8], a name the
            # schema's source builds at run time)
            live = {p: c for p, c in in_tree.items() if c == family or family.startswith(c + "_")}
            longest = max(
                (len(c) for c in live.values()), default=0
            )  # kimi_k3_attn_res_all_reduce, not attn_res
            live = {p: c for p, c in live.items() if len(c) == longest}
        note = ""
        # the log's points at the site's rows, or at its requests for an op keyed by them (MLA: batch)
        # a point on a request axis (MLA's batch) is the requests' and one on a row axis the rows': Kimi-K3 vLLM's
        # mla_decode_fwd_cprr, served at batch 1-48, read as fallen back at 80 rows (a graph capture's batch of 80)
        here = [
            pt
            for pt in points or ()
            if (pt[1] == requests if len(pt) > 4 and pt[4] in _REQUEST_AXES else pt[1] == rows)
        ]
        contracts = set(live.values()) or {
            o.split(":", 1)[-1] for o in who(near_owner(known.get(family), key, families_of), serving)[1]
        }
        at_rows = [pt for pt in here if pt[0] in contracts]
        # what the framework runs for the op's call at these rows (census' stand-in points where no workload is
        # listed): a family of it the step never launches says the step's calls are not the op's
        absent = (
            set().union(
                *(
                    (baselines or {}).get((pt[0], pt[4] if len(pt) > 4 else "", pt[1]), set())
                    for pt in at_rows
                )
            )
            - launched
        )
        if at_rows and not any(pt[2] for pt in at_rows) and absent:  # the step's calls are not the op's
            live, mine = {}, ()
            note = (
                f"{', '.join(sorted(contracts))} is off this path at {rows} rows: its baseline there launches "
                f"{', '.join(sorted(absent))}, which the step never does (the framework calls past its route; the "
                "log's fallbacks are other calls')"
            )
        elif at_rows and not any(
            pt[2] for pt in at_rows
        ):  # the op fell back at these rows: the framework runs it
            live, mine, note = {}, (), f"{', '.join(sorted(contracts))} fell back at {rows} rows"
        elif at_rows and live:  # of the files that launch it, those served at these rows
            kernels = {pt[3] for pt in at_rows if pt[2]}
            here_files = {
                p: c
                for p, c in in_tree.items()
                if (p.rsplit("/", 2)[-2], _hash_of(p, tree, cache)) in kernels
            }
            live = {p: c for p, c in live.items() if p in here_files} or here_files or live
        # a generic torch kernel an op launches too (a FillFunctor of its zeros) is the op's only next to the op's
        # own kernels: Kimi-K3 vLLM's eager FillFunctor, 2.9 a step where attn_res runs 78, read as attn_res's
        own_near = any(p in live for n in key.split(">")[::2] for p in (files or {}).get(n, ()))
        mover_elsewhere = bool(live) and bool(chains._MOVER.search(family)) and not own_near
        if " is off this path at " in note:
            role, ops = "off path", tuple(sorted(contracts))
        elif note:
            role, ops = "coverage", tuple(sorted(contracts))
        elif mover_elsewhere:
            role, ops, mine = "glue", (), ()
            note = (
                f"a generic torch kernel: {', '.join(sorted(set(live.values())))} launches one too, but not between "
                "the kernels around this site"
            )
        elif live:  # the run served these files, and they launch this family: their ops run it
            plugin = any(not p.startswith("aklr/plugins/aiter/") for p in live)
            role, ops, mine = (
                ("plugin" if plugin else "provider"),
                tuple(sorted(set(live.values()))),
                tuple(sorted(live)),
            )
        elif chains._MOVER.search(family):  # a name every op and the framework share: nobody's
            role, ops, mine = "glue", (), ()
        else:
            role, ops = who(near_owner(known.get(family), key, families_of), serving)
            mine = mine if role in ("provider", "plugin") else ()
            if role == "new op" and served and (where := route_code(tree or Path.cwd(), family, code)):
                # route code's own kernel: no schema, no census; a monokernel's only if the run served it
                role, ops = ("plugin?" if "monokernels" in where else "plugin"), (where,)
            if role == "new op" and _UPSTREAM_WHOLE.search(family):
                # a framework's own whole-layer kernel (vLLM's dsv41_mono), named by no AKLR code: coverage.md's
                # class, not a fusion to write
                role, ops = "framework whole-layer", ()
        waited = survey.waits.get(tuple(key.split(">")))
        if waited:
            note = "; ".join(
                t
                for t in (
                    note,
                    f"waits for the other ranks at each call ({waited:.0f} us traced): priced at {us:.1f} (3x its "
                    f"family's fastest calls), the rest a wait a faster kernel does not take",
                )
                if t
            )
        floor, source = (floor_us(spec, rows), "catalogue") if spec else (None, "")
        gemm = bool(live) and all(
            c.startswith(("gemm", "bmm")) for c in live.values()
        )  # the book's floors hold for GEMMs
        if floor is None and book and tree and gemm and len({p.rsplit("/", 1)[0] for p in mine}) == 1:
            got = [
                book_floor(book, tree, p, int(spec.get("rows", rows)) if spec else rows, cache) for p in mine
            ]
            got = [f for f in got if f is not None]
            if got:
                floor, source = min(got), "book"
        gap = n * max(us - floor, 0.0) * lone / step if floor is not None else None
        out.append(
            Gap(
                key,
                n,
                us,
                n * us / step,
                role,
                ops,
                floor,
                gap,
                mine,
                lone,
                source,
                raw.get(key, ""),
                "; ".join(
                    t
                    for t in (
                        note,
                        (
                            f"runs at {us:.1f} us, under its floor of {floor:.1f}: "
                            + (
                                "its experts_hit is too high (a capture of the first layers only?), or "
                                if spec and "experts" in spec
                                else ""
                            )
                            + "its bytes are counted too high (a tensor counted twice, a share the kernel reads from "
                            "cache, a dtype wider than it is)"
                            if floor and us * UNDER < floor
                            else _hit_past(spec, rows)
                        ),
                    )
                    if t
                ),
                (spec or {}).get("scenario", ""),
            )
        )
    out = _same_call_stages(out, known)
    # a floor written with a row count's neighbors misses the same family where another count launches others
    # around it (Kimi-K3: 18 floors of one concurrency matched nothing at the next): name them at the floorless site
    hinted = []
    idle = set(unmatched_floors({g.site for g in out}, floors, {g.site: g.raw for g in out}))
    for g in out:
        hint = widen_hint(g, floors, idle, rows) if g.floor_us is None else ""
        hinted.append(replace(g, note="; ".join(n for n in (g.note, hint) if n)) if hint else g)
    out = hinted
    out.sort(key=lambda g: (g.gap is None, -(g.gap if g.gap is not None else g.share)))
    return out


_GEMM = re.compile(r"gemm|Cijk_|matmul|bmm", re.I)
STRANDED = "it matches no site in these steps"  # a widen hint's mark on a floor left behind by its neighbours


def widen_hint(g: Gap, floors: dict, idle: set | None = None, rows: int | None = None) -> str:
    """For a floorless site, the floors its family has under other neighbours, the likeliest to widen here. A raw
    name that keeps a floor's scenario (AKLR's gemm_n6144_k7168_hgemm_0) is at that floor's shape: it comes first,
    named as the one (Kimi-K3 SGLang's gemm has floors under four neighbourhoods, at three shapes)."""
    import re

    near = [
        pattern
        for pattern in floors
        if len(pattern.split(">")) == 3
        and not pattern.startswith("raw:")
        and pattern.split(">")[1]
        and re.search(pattern.split(">")[1], g.family)
    ]
    # a floor at this very position for another family, and idle in these steps (`idle`: it matched no site): the
    # same op, its kernel changed with the rows (Kimi-K3 SGLang's KDA in-proj is hgemm_bf16 to 256 rows and
    # hipBLASLt's Cijk at 384, where the hint pointed at two Cijk floors of other shapes). Matched by the kernel
    # before (at 384 rows the in-proj splits K, its next kernel the split's reduce), one whose next matches first;
    # a floor that prices another site here is that site's: by the kernel before alone, 6 of 7 hints were wrong
    before, _, after = g.site.split(">")
    here = [
        pattern
        for pattern in floors
        if before != "|"  # a step's or stream's edge names no kernel: 3 hints from it were wrong
        and len(pattern.split(">")) == 3
        and not pattern.startswith("raw:")
        and pattern not in near
        and (idle is None or pattern in idle)
        and pattern.split(">")[0]
        and re.search(pattern.split(">")[0], before)
        # a GEMM for a GEMM: the backends swap a GEMM's kernel with the rows (hgemm, hipBLASLt, Triton); on Kimi-K3
        # vLLM's steps the SGLang floors idle there sent 12 glue kernels after a GEMM to a GEMM's floor
        and _GEMM.search(g.family)
        and _GEMM.search(pattern.split(">")[1])
    ]
    here.sort(key=lambda p: not re.search(p.split(">")[2], after))
    if here:
        scenario = floors[here[0]].get("scenario")
        return (
            f"no floor here for {g.family}, one at this position for another family: {here[0]}"
            + (f" (scenario {scenario})" if scenario else "")
            + f"; the same op whose kernel changed with the rows? add {g.family} to its middle if the shape is the same"
        )
    if not near:
        return ""
    same = [p for p in near if floors[p].get("scenario") and floors[p]["scenario"] in g.raw]
    # then the ones no site here matches: a neighbour these steps no longer launch (Kimi-K3 SGLang 1.0.0's g_proj
    # and o_proj, keyed around mla_output_gate, after AKLR's DCP combine took its place)
    stranded = [p for p in near if p not in same and idle is not None and p in idle]
    near = same + stranded + [p for p in near if p not in same and p not in stranded]
    # at `rows`, a floor over the site's own time is another shape's (Kimi-K3 SGLang 1.0.0's g_proj, 8.0 us,
    # was offered the KDA in-projection's 88 MB, 13.4 us, before its own 22 MB): last, so the right one leads
    if (
        rows is not None and g.us
    ):  # behind the ones at the raw name's own shape, which lead whatever their floor
        near = same + sorted(near[len(same) :], key=lambda p: floor_us(floors[p], rows) > g.us * UNDER)
    shown = [
        p
        + (f" (scenario {floors[p]['scenario']})" if floors[p].get("scenario") else "")
        + (f" ({STRANDED})" if p in stranded else "")
        for p in near
    ]
    if same:
        return (
            f"no floor here, one for {g.family} at this shape under other neighbours: {shown[0]}, its scenario in "
            f"the raw name; widen its neighbours or key it raw:^{floors[near[0]]['scenario']}"
        )
    return (
        f"no floor here, one for {g.family} under other neighbours: {', '.join(shown[:2])}; widen its neighbours if "
        "the shape is the same" + (f" (here {g.raw[:60]})" if g.raw and g.raw != g.family else "")
    )


def _same_call_stages(found: list[Gap], known) -> list[Gap]:
    """A "new op" kernel launched right next to an op's own kernel, as often, where that op's baseline launches
    several kernels: the census ran a stand-in scenario (no file of the served one), whose baseline picked another
    kernel for that stage (DeepSeek-V4.1's fused_moe: moe1 coverage, its gemm2_a4w4 "new op"). Marked coverage?,
    the op named: one call, not a fusion to write."""
    stages: dict[str, int] = defaultdict(int)  # contract -> families its baseline launches
    for owner in (known or {}).values():
        for _, contract in (owner or {}).get("baseline", ()):
            stages[contract] += 1
    by_family = {g.family: g for g in found if g.who in ("coverage", "provider", "plugin")}
    out = []
    for g in found:
        if g.who == "new op":
            before, _, after = g.site.split(">")
            for near in (before, after):
                other = by_family.get(near)
                multi = [o for o in (other.ops if other else ()) if stages.get(o.split(":", 1)[-1], 0) >= 2]
                if other and multi and abs(other.per_step - g.per_step) <= 0.05 * max(g.per_step, 1e-9):
                    g = replace(
                        g,
                        who="coverage?",
                        ops=tuple(multi),
                        note=f"launched next to {near} ({', '.join(multi)}), as often: likely the same call's other "
                        "stage, which the census's stand-in scenario ran with another kernel; check the op's served "
                        "point",
                    )
                    break
        out.append(g)
    return out


def by_family(found: list[Gap]) -> list[dict]:
    """The sites summed by kernel family: the framework's eager kernels between graph launches cut one kernel into many
    sites, each too small to rank."""
    out: dict[str, dict] = {}
    for g in found:
        f = out.setdefault(
            g.family,
            {
                "family": g.family,
                "calls": 0.0,
                "share": 0.0,
                "gap": 0.0,
                "floored": 0.0,
                "who": set(),
                "ops": set(),
            },
        )
        f["calls"] += g.per_step
        f["share"] += g.share
        f["gap"] += g.gap or 0.0
        f["floored"] += g.share if g.gap is not None else 0.0
        f["who"].add(g.who)
        f["ops"].update(g.ops)
    return sorted(out.values(), key=lambda f: -(f["gap"] or f["share"] / 100))


def raw_names(steps, limit: int = 20) -> dict[str, str]:
    """{kernel family: one raw kernel name it stands for} from the first steps: what a floor's pattern is written on."""
    found: dict[str, str] = {}
    for step in steps[:limit]:
        for name, _ in chains._kernels(step):
            found.setdefault(chains.family(name), name)
    return found


def render(
    found: list[Gap], step_us: float, rows: int, top: int = 25, raw: dict[str, str] | None = None
) -> str:
    def owner_of(g: Gap) -> str:
        return f"{g.who}: {', '.join(g.ops)}" if g.ops else g.who

    # the owner column as wide as the longest owner shown (capped), so an op name is not cut short
    width = min(56, max([32] + [len(owner_of(g)) for g in found[:top]]))
    lines = [
        f"kernel sites against their floors at {rows} rows, as shares of the {step_us / 1e3:.2f} ms step "
        f"(a floor is the catalogue's, or the book's where marked b; within {DONE}x of it there is nothing to take):",
        f"   gap    adj   share  alone  x/step  us/call  floor  attained  {'who: ops':{width}s} site (before > kernel > after)",
    ]
    for g in found[:top]:
        floor = (
            f"{g.floor_us:5.1f}{'b' if g.floor_from == 'book' else ' '}"
            if g.floor_us is not None
            else "     -"
        )
        att = f"{100 * g.attainment:7.0f}%" if g.attainment else "       -"
        gap = f"{100 * g.gap:5.2f}% {100 * g.adjusted:5.2f}%" if g.gap is not None else "     -       -"
        done = " (done)" if g.attainment and g.attainment >= 1 / DONE else ""
        if not done and g.floor_us is not None and g.floor_us < LAUNCH_BOUND_US and g.us <= LIGHT_US:
            done = " (launch-bound: a fusion takes it)"
        elif not done and g.floor_us is not None and g.floor_us < LAUNCH_BOUND_US:
            # a launch's floor under a kernel that takes much longer: its bytes do not bound it (Kimi-K3's KDA verify
            # is a serial recurrence over a state under 1 MB, 7 us a call at 3.3x the native path), so its gap is
            # an upper bound that ranks it too high
            done = " (!) its floor is a launch's: bytes do not bound it (a recurrence, a wait); opcheck prices it"
        if g.alone < 0.5:
            done += " (mostly beside another stream: off the critical path)"
        if g.attainment and g.attainment < 1 / SUSPECT and g.floor_from != "book":
            done += f" (!) {1 / g.attainment:.0f}x its floor: check the floor's bytes before its gap"
        owner = owner_of(g)
        lines.append(
            f"{gap} {100 * g.share:6.2f}% {100 * g.alone:5.0f}% {g.per_step:6.1f} {g.us:8.1f} {floor} {att}  "
            f"{owner[:width]:{width}s} {g.site}{done}"
        )
        name = g.raw or (raw or {}).get(g.family, "")
        if raw is not None and name and name != g.family:
            lines.append(f"{'':>40}  {g.family} here is {name[:160]}")
        if g.note:
            lines.append(f"{'':>40}  ({g.note})")
    # a floorless site's time on the step's path: its share with no other kernel running (as a gap counts it);
    # Kimi-K3 vLLM's routing triton kernel, 8.9% of c16's step, runs wholly beside the routed experts' GEMM
    # and a family's floorless sites summed, as the table across the concurrencies counts them: Kimi-K3 SGLang's
    # elementwise copies were 2.4% of the step at four sites of 0.4-0.8%, none of them listed here
    family_off = defaultdict(float)
    for g in found:
        if g.floor_us is None:
            family_off[g.family] += g.share * g.alone
    unfloored = [
        g
        for g in found
        if g.floor_us is None
        and (
            g.share * g.alone >= 0.01
            or (g.share * g.alone >= 0.002 and (family_off[g.family] >= 0.01 or STRANDED in g.note))
        )
    ]
    if unfloored:
        lines.append(
            f"{len(unfloored)} sites with no floor in the catalogue, 1% of the step or more with no other kernel "
            "running, or 0.2% of a family whose floorless sites make 1% or that has a floor no site here matches "
            "(add one to its `floors` table, or widen that one; with no gap they sort below the table's rows):"
        )
        for g in sorted(unfloored, key=lambda g: -g.share * g.alone):
            owner = owner_of(g)
            name = g.raw or (raw or {}).get(g.family, "")
            lines.append(
                f"  {100 * g.share * g.alone:6.2f}% {g.per_step:6.1f}/step {g.us:8.1f} us  {owner[:width]:{width}s} {g.site}"
                + (f"\n{'':>10}{g.family} here is {name[:160]}" if name and name != g.family else "")
                # its family's floor under other neighbours, the likeliest floor to widen here
                + (f"\n{'':>10}({g.note})" if g.note else "")
            )
    beside = [g for g in found if g.floor_us is None and g.share >= 0.01 and g.share * g.alone < 0.01]
    if beside:
        lines.append(
            f"{len(beside)} floorless sites of 1% or more run beside another stream's kernel (off the step's path, "
            "no floor needed: what they cost shows in that kernel's time): "
            + "; ".join(f"{g.site} {100 * g.share:.2f}%, {100 * g.alone:.0f}% alone" for g in beside)
        )
    return "\n".join(lines)


def shepherd(found: list[Gap], rows: int, least: float) -> str:
    """The provider op sites with `least` of the step or more to take, as shepherd's manual strategy: the schema
    files whose kernels run them (KernelForge campaigns on a faster kernel for those rows)."""
    picked = [
        g
        for g in found
        if g.who == "provider"
        and g.gap is not None
        and g.gap >= least
        and g.schemas
        and (g.attainment or 0) < 1 / DONE  # within 1.3x of its floor there is nothing to take
    ]
    vague = [g for g in picked if len({p.rsplit("/", 1)[0] for p in g.schemas}) > 1]  # scenario dirs
    picked = [g for g in picked if g not in vague]
    lines = [
        f"# from fuse_kernel gaps: provider op sites with {100 * least:.1f}% of the step or more to take at {rows} rows",
        "- type: manual",
        "  schemas:",
    ]
    seen = set()
    for g in picked:
        for path in g.schemas:
            if path not in seen:
                seen.add(path)
                lines.append(
                    f"    - {path}  # {g.family}: {100 * g.gap:.2f}% of the step, {100 * (g.attainment or 0):.0f}% of its floor"
                )
    if not seen:
        lines.append("    []  # none")
    for g in found:  # a provider op that does not serve here: a workload, or a new schema for KernelForge
        if (
            g.who in ("coverage", "no kernel")
            and g.gap is not None
            and g.gap >= least
            and any(o.startswith("aiter:") for o in g.ops)
        ):
            lines.append(
                f"# {g.who} at {rows} rows: {g.site}: {100 * g.gap:.2f}% of the step; {', '.join(g.ops)} serve no file "
                + (
                    "here, and no committed kernel is right and faster: give KernelForge a schema with these rows"
                    if g.who == "no kernel"
                    else "here: list a committed kernel there if `opcheck --also all` finds one right and faster "
                    "(gaps --opcheck reads its --json), else give KernelForge a schema with these rows"
                )
            )
    for g in vague:
        lines.append(
            f"# {g.site}: {100 * g.gap:.2f}% of the step, but its family runs in {len(g.schemas)} schemas of "
            "several shapes: name its shape (`scenario`) in its floor to list it"
        )
    return "\n".join(lines)


# what a `gaps --also-json` line is, for readers outside this package (references/GAPS_FORMAT.md): a reader takes
# the versions it knows and skips the others; a field renamed or a meaning changed takes the next one
FORMAT = "aklr-gaps/1"


def as_json(g: Gap) -> dict:
    """A site as `gaps --json` prints it (and `--also-json` writes it): its fields and the ones derived."""
    return {
        "format": FORMAT,
        **asdict(g),
        "family": g.family,
        "attainment": g.attainment,
        "adjusted": g.adjusted,
    }


def _row_key(g: dict) -> tuple[str, str]:
    """A row of `across`: a site whose floor names its scenario is one row whatever its family and owner, else its
    family under one owner."""
    owner = f"{g['who']}: {', '.join(g['ops'])}" if g.get("ops") else g["who"]
    return ("[" + g["scenario"] + "]", "") if g.get("scenario") else (g["family"], owner)


def _row_means(per_concurrency: dict[int, list[dict]], concs: list[int]) -> dict[tuple, float]:
    """Each row's mean over `concs` as `across` ranks it: the adjusted gap of floored sites not done, the share with
    no other kernel running of the floorless."""
    total: dict[tuple, float] = {}
    for found in per_concurrency.values():
        for g in found:
            if g.get("adjusted") is not None:
                if (g.get("attainment") or 0) >= 1 / DONE:
                    continue
                value = g["adjusted"]
            elif g.get("share"):
                value = g["share"] * g.get("alone", 1.0)
            else:
                continue
            total[_row_key(g)] = total.get(_row_key(g), 0.0) + value
    return {key: value / len(concs) for key, value in total.items()}


def across(
    per_concurrency: dict[int, list[dict]], top: int = 15, others: list[dict[int, list[dict]]] | None = None
) -> str:
    """One table of every concurrency's gaps (`gaps --also-json` objects by concurrency): a kernel family under one
    owner, its sites in a step summed, ranked by its mean adjusted gap over the concurrencies (one the family does
    not show at counts 0). What to take first, where the daily score is the concurrencies' together; the sites with
    no floor follow by their share with no other kernel running, their gap unknown. `others` are other captures of
    the same concurrencies (another node, another day): each row then carries its range over the captures, and a
    row whose range reaches a neighbour's is marked: their order is not settled by these traces."""
    concs = sorted(per_concurrency)
    floored: dict[tuple, dict[int, float]] = {}
    floorless: dict[tuple, dict[int, float]] = {}
    names: dict[tuple, tuple[dict, dict]] = {}  # a row's families and owners, in the order seen
    by_op: dict[tuple, dict[int, float]] = {}
    launch_floor: dict[
        tuple, float
    ] = {}  # a row's gap from sites whose floor is a launch's under a slow kernel
    interpolated: dict[
        tuple, float
    ] = {}  # a row's gap from floors whose experts_hit is a chord between measured rows
    estimated: dict[tuple, float] = {}  # a row's gap from floors whose experts_hit is carried past its rows
    op_rows: dict[str, set] = {}  # an op's rows in the family table
    fell: dict[tuple, dict[int, float]] = {}  # the framework's kernels where an op fell back, by the ops
    for c, found in per_concurrency.items():
        for g in found:
            if " fell back at " in g.get("note", ""):
                ops = g["note"].split(" fell back at ")[0].split("; ")[-1]
                fell.setdefault(("fell", ops), {}).setdefault(c, 0.0)
                fell[("fell", ops)][c] += g.get("share", 0.0) * g.get("alone", 1.0)
            owner = f"{g['who']}: {', '.join(g['ops'])}" if g.get("ops") else g["who"]
            # a site whose floor names its scenario (a shape) is one row across the concurrencies, whatever the family
            # and owner a level gives it: one GEMM is hgemm_bf16 under one owner at c16 and gemm under another at c8
            key = _row_key(g)
            named = names.setdefault(key, ({}, {}))
            named[0][g["family"]] = None
            named[1][owner] = None
            if g.get("adjusted") is not None:
                if (g.get("attainment") or 0) >= 1 / DONE:  # within DONE of its floor: nothing to take (done)
                    continue
                floored.setdefault(key, {}).setdefault(c, 0.0)
                floored[key][c] += g["adjusted"]
                if "experts_hit is carried" in (
                    g.get("note") or ""
                ):  # an estimated floor: the gap is one too
                    estimated[key] = estimated.get(key, 0.0) + g["adjusted"]
                if "experts_hit is interpolated" in (
                    g.get("note") or ""
                ):  # a lower bound's floor: an upper gap
                    interpolated[key] = interpolated.get(key, 0.0) + g["adjusted"]
                if g.get("floor_us") and g["floor_us"] < LAUNCH_BOUND_US and (g.get("us") or 0) > LIGHT_US:
                    launch_floor[key] = (
                        launch_floor.get(key, 0.0) + g["adjusted"]
                    )  # all but a launch: no bound
                if (
                    g.get("ops") and g["adjusted"] > 0
                ):  # an op's families summed: one op runs a kernel built per row count
                    by_op.setdefault(("op", owner), {}).setdefault(c, 0.0)
                    by_op[("op", owner)][c] += g["adjusted"]
                    op_rows.setdefault(owner, set()).add(key)
            elif g.get("share"):  # its time with no other kernel running, as a gap counts it
                floorless.setdefault(key, {}).setdefault(c, 0.0)
                floorless[key][c] += g["share"] * g.get("alone", 1.0)
    head = f"{'mean':>7s}" + "".join(f"{'c' + str(c):>7s}" for c in concs)
    # the captures' means of each row: the range a row's rank rests on
    captures = [per_concurrency, *(others or [])]
    ranges: dict[tuple, tuple[float, float]] = {}
    if len(captures) > 1:
        means = [_row_means({c: o.get(c, []) for c in concs}, concs) for o in captures]
        for key in set().union(*means):
            values = [m.get(key, 0.0) for m in means]
            ranges[key] = (min(values), max(values))
        head += f"{'range':>16s}"

    # one fallback is several kernels under overlapping ops (fused_moe's gemm2 alone, its gemm1 with the latent
    # MoE): rows sharing an op are one
    groups: list[tuple[set, dict]] = []
    for (_, ops), by in fell.items():
        opset, merged = set(ops.split(", ")), dict(by)
        for group in [gr for gr in groups if gr[0] & opset]:
            groups.remove(group)
            opset |= group[0]
            for c, v in group[1].items():
                merged[c] = merged.get(c, 0.0) + v
        groups.append((opset, merged))
    fell = {("fell", ", ".join(sorted(n))): by for n, by in groups if max(by.values()) >= 0.01}

    def shown(key) -> tuple[str, str]:
        if key[0] == "op":
            return key[1], f"{len(op_rows[key[1]])} rows of the table"
        if key[0] == "fell":
            return f"fell back: {key[1]}", "the framework's kernels in their place"
        if not key[0].startswith("["):  # a family under one owner
            return key[1], key[0]
        families, owners = (list(n) for n in names[key])
        return " | ".join(owners), "/".join(families) + " " + key[0]

    # the owner column as wide as the longest owner (capped), so an op name is not cut short
    width = min(
        72, max([len("who: ops")] + [len(shown(k)[0]) for t in (floored, floorless, fell) for k in t])
    )
    head += f"  {'who: ops':{width}s} family"

    def unsettled(ranked: list, i: int) -> bool:
        """A row whose range over the captures reaches its neighbour's in the ranking."""
        if not ranges or ranked[i][0] not in ranges:
            return False
        lo, hi = ranges[ranked[i][0]]
        near = [ranked[j][0] for j in (i - 1, i + 1) if 0 <= j < len(ranked) and ranked[j][0] in ranges]
        return any(lo <= ranges[k][1] and ranges[k][0] <= hi for k in near)

    def lines(table):
        ranked = sorted(table.items(), key=lambda kv: -sum(kv[1].values()) / len(concs))
        for i, (key, by) in enumerate(ranked[:top]):
            owner, family = shown(key)
            cells = "".join(f"{100 * by[c]:6.2f}%" if c in by else f"{'-':>7s}" for c in concs)
            if ranges:
                lo, hi = ranges.get(key, (0.0, 0.0))
                cells += f"  {100 * lo:5.2f}-{100 * hi:5.2f}%"
            upper = (
                launch_floor.get(key, 0.0) > sum(by.values()) / 2
            )  # most of its gap: an upper bound ranks it
            mark = " (!) a launch's floor: an upper bound" if upper else ""
            if estimated.get(key, 0.0) > sum(by.values()) / 2:
                mark += " (~) experts_hit carried past its measured rows: an estimate"
            if interpolated.get(key, 0.0) > sum(by.values()) / 2:
                mark += " (~) experts_hit interpolated between measured rows: a lower bound's floor"
            if unsettled(ranked, i):
                mark += " (?) rank not settled: its range over the captures reaches a neighbour's"
            yield f"{100 * sum(by.values()) / len(concs):6.2f}%{cells}  {owner[:width]:{width}s} {family}{mark}"

    out = [
        f"gaps across the {len(concs)} concurrencies (adjusted, % of each served step; a family's sites under one "
        "owner summed, a floor's scenario [in brackets] one row whatever family and owner a level gives it, its "
        f"sites within {DONE}x of their floor left out as done; by the mean; a level's own table below sorts by the "
        "whole gap):",
        head,
        *lines(floored),
    ]
    # an op whose gap the family table splits over several rows (Kimi-K3's latent MoE front is a kernel per row
    # count: _m16_front_postprocess, _m64_front_fused, _m128_shared_split_front) ranks by the rows summed
    split = {
        k: v for k, v in by_op.items() if len(op_rows[k[1]]) > 1 and sum(v.values()) / len(concs) >= 0.001
    }
    if split:
        out += [
            "the ops whose gap the table above splits over several rows (0.1% of the step or more), their rows summed:",
            head,
        ]
        out += list(lines(split))
    if fell:
        # Kimi-K3 SGLang's latent MoE lists no kernel at 384 rows: c48 ran aiter's fused_moe in its place, 32% of
        # the step with no floor, a "-" in the rows above
        out += [
            "ops that fell back at a level (no listed kernel at its rows), the framework's kernels in their place by "
            "their share of the step with no other kernel running: price those rows first (opcheck --rows, "
            "--past-range; coverage.md)",
            head,
        ]
        out += list(lines(fell))
    if floorless:
        out += [
            "sites with no floor, by their share of the step with no other kernel running (their gap unknown: a "
            "floor in the catalogue):",
            head,
        ]
        out += list(lines(floorless))
    return "\n".join(out)
