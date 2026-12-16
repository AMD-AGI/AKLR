"""fuse_kernel triage --survey S [--census C] [--trace T] [--hits H] [--server-log L] --out D: an op's kernel sites
(no stages to read: a single op, no timeline), each told floor, structure, tune or not on path.

S is `survey.sh` output (its directory, or its summary.md): each concurrency's sites from `c<N>/gaps.jsonl`
(aklr-gaps/1, GAPS_FORMAT.md), the rows a call from `c<N>/price.json` or the summary's headings (`--rows c8=64`
otherwise), `floors.json` beside them (price's expert floors; `--floors` adds a catalogue's). A site's numbers:

- us a call, calls a step, its share of the step and the share of its time with no other kernel running (gaps');
- its floor: gaps' own where it has one, else the first `floors` entry that matches it at the level's rows (gaps'
  floor_spec and floor_us), else its price line's floor spread over the line's kernels by time (price.json: a part
  of a line, attention's draft, priced alone), at least a launch's floor (gaps.FIXED_US);
- the bytes a call reads at the ceiling in that floor's time, and the share of the ceiling it reads them at;
- the rows of its own calls: `--rows FAMILY:c<N>=R`, else a trace that recorded its calls' shapes, else its
  floor's own `rows` (a draft's), else the level's rows a call (the verify's: a draft model's kernel runs its own
  rows, not these); the table and the evidence say which;
- the kernels a call of its op launches (--census: the op's own kernel where the site is it, the baseline the op
  lists where the site is that, at the census workload nearest the site's rows; none where the census could not
  measure the op at exactly those rows);
- its workgroups, where a trace gives them (--trace [c<N>=]PATH, a level's or every level's: rocprofv3's
  kernel_trace.csv, or a trace whose kernel events carry a grid), or by hand: `--workgroups FAMILY=N` for every
  level, `FAMILY=c1:8,c2:16,...` a level each.

Its kind, in this order:

- not on path: the site's op (gaps' `ops`, the op its share is counted to) was never reached at the level's rows:
  --hits (a MoE op's recorded routing, `fuse_kernel hits`: {experts: {rows: distinct}}) has no call at those rows,
  or --server-log (AKLR_TRACE=all) has the op's lines at other rows and none at these. The share tables then count
  the framework's own path to the op ("fell back"), which forge on the op cannot move: connect the route first;
- floor: within --done-x of its floor;
- structure: reading under --structure-bw of the ceiling on fewer than --wg-share of the CUs (or, with no grid to
  read, --far-x times its floor or more: no tile setting closes that), or its op launching more than
  --max-launches kernels a call;
- tune: the rest.

An op's own launches (--launches: a forge analysis's kernel_trace_summary.json, each launch's median us, grid,
registers and LDS a case; --call-us: the call's us a case, a forge's context.json or by hand): a case of two launches
or more is an item of its boundary, the call's time less its launches' (launch gaps, the earlier launch's tail, the
later one's ramp), at the case's rows (case r<rows>), priced folded: its net is the boundary less what a boundary
inside one launch costs (--fold-boundary-us) and the residency the fold takes (--residency-x x each launch's us x the
share of its waves a SIMD lost, the folded kernel's registers --fold-vgpr's or the largest launch's and
--fold-vgpr-extra; each launch's from its record, the code object's, or --launch-regs). structure ("boundary") where
the boundary is more than --launch-us, a later launch reads weights of its own (its floor's experts or fixed MB, or
--prefetchable names it: those loads can go before a wait for the earlier launch, the real bytes a fold moves) and the
net is past the noise (--net-noise-pct of the call); "unpriced" where a launch's registers are not known (never a
yes); floor otherwise, the verdict saying the two costs taken off and how much. Its us: the net x --calls-per-step
(1: a call's).

A site's us is its room a step: calls x (us - floor) x the share alone (calls x us x alone with no floor). The table
is printed by it; triage.json (fuse-kernel-triage/1, "mode": "op") holds every site over --min-share of the step,
the criteria with the value used and where each default came from, and the conclusion: a `route first:` line for
each op not on the path, then `skeleton: yes|no — <the largest structure item>`, yes when its room is at least
--skeleton-share of the step.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from . import chains, gaps

OP_CRITERIA = [
    (
        "done_x",
        gaps.DONE,
        "x its floor",
        "gaps' DONE: a kernel within 1.3x of its floor has nothing left to take (GEMMs streaming their weights "
        "read 5.5-6.1 TB/s, within 1.13x of theirs); a MoE's two stages at 384 rows ran at 1.18x and 1.23x of "
        "their experts' bytes",
    ),
    (
        "structure_bw",
        0.10,
        "share of the ceiling",
        "far under the ceiling: a draft model's attention at one request read about 5 MB a call in 176 us, 0.4% "
        "of the ceiling, 10% of the step; a kernel its tiles bind reads 40% and more",
    ),
    (
        "wg_share",
        0.25,
        "share of the CUs",
        "workgroups under a quarter of the CUs leave three quarters of the card idle whatever the tiles: no "
        "parameter of the kernel adds workgroups its grid does not have",
    ),
    ("cus", 256, "CUs", "MI355X's compute units (a torch trace's deviceProperties numSms says the same)"),
    (
        "far_x",
        20.0,
        "x its floor",
        "with no grid to read, a kernel this far over its floor: forge rounds moved kernels 1.03-1.07x against "
        "floors 5x away, none closes 20x by tuning; its grid or a serial chain in it is the structure",
    ),
    (
        "shared_x",
        2.0,
        "x the distinct pages",
        "a kernel reading each row's pages apart reads a request's shared ones over and over: MiniMax-M3.1's sparse "
        "decode read 128 top-k blocks a request for 23-30 distinct (4.2-5.6x), dequantizing each NVFP4 page a row; "
        "no parameter of the kernel shares them across its workgroups. Only where the call is busy (at "
        "structure_bw of the ceiling, or a grid of a workgroup a CU): at one request, 0.5% of the ceiling, its "
        "skeleton reading each page once for two rows ran 18.5 us against the start's 9.7",
    ),
    (
        "min_share",
        0.005,
        "share of the step",
        "the sites triaged: gaps lists a floorless site from 1% of the step, half that keeps the light kernels a "
        "fusion would take",
    ),
    (
        "launch_us",
        gaps.FIXED_US,
        "us",
        "method.md, What one launch costs: one more short kernel in a CUDA-graph replay, back to back, 1.54-1.61 us; "
        "a boundary inside one launch costs 1.3-1.9 us (What a stage boundary costs), so the time between an op's "
        "launches returns something folded only past a launch's",
    ),
    (
        "fold_boundary_us",
        1.9,
        "us",
        "method.md, What a stage boundary costs: a boundary between two stages of one launch costs 1.3-1.9 us "
        "(publish and acknowledge, a store's first sight by another workgroup, a tag-checked load); the upper end, "
        "taken off a boundary a fold would remove",
    ),
    (
        "fold_vgpr_extra",
        54,
        "VGPRs",
        "what a fold adds to its largest launch's registers, where --fold-vgpr gives none: MiniMax-M3.1's MoE in one "
        "launch held 174 VGPRs (its down stage's first weights issued before its wait, the polls) against its two "
        "launches' 120 (116 + 4 AGPRs); 131 without the early weights, 240 with a takeover past the wait's bound",
    ),
    (
        "residency_x",
        0.19,
        "x a launch's us a share of its waves lost",
        "MiniMax-M3.1's MoE in one launch at 64 rows without its acquire fence: 61.35 against the two launches' "
        "57.07 us (replay), where the boundary removed was 2.95 us and a boundary inside the launch costs 1.9: 5.3 us "
        "lost to 56.0 us of launches whose waves a SIMD went from 4 to 2, 5.3 / (56.0 x 0.5); everything else the "
        "fold added (written-through stores, polls) counted in it",
    ),
    (
        "net_noise_pct",
        1.5,
        "% of the call",
        "two builds of one code object read up to 1.6% apart at 24-128 rows of MiniMax-M3.1's MoE (opcheck, "
        "Williams' order; 4-6% at 136-192 rows): a fold's net return under that is not one",
    ),
    ("lds_kb", 160, "KB a CU", "gfx950's LDS a compute unit (MI355X; 64 on gfx942)"),
    (
        "wg_waves",
        4,
        "waves a workgroup",
        "where a launch record gives no block size: AKLR's FlyDSL GEMMs run workgroups of 256 threads",
    ),
]
OP_SHARED = ("ceiling_tbs", "max_launches", "skeleton_share")  # the layer mode's, used here too
ROWS_HEADING = re.compile(
    r"^## (\d+) requests \(rows a call: (\d+);.*?served step ([0-9.]+) ms", re.MULTILINE
)
ROW_AXES = ("n_tokens", "m", "n_rows", "batch", "n_requests")

ADVICE = {
    "not on path": "connect the op's route point at these rows first (the framework's path skips it); do not forge it",
    "floor": "at its floor: nothing to take here",
    "grid": "more workgroups: split the work the grid leaves on a few CUs (over keys, heads or K), a hand-written "
    "skeleton, then forge",
    "far": "far from any roof with no grid read: read its grid (--trace); too few workgroups or a serial chain is the "
    "structure, a hand-written skeleton, then forge",
    "launches": "fold the op's launches into one: a hand-written skeleton, then FORGE_MAX_LAUNCHES holds the loop to "
    "it",
    "tune": "tune: the kernel's own parameters (tiles, waves, the depth of its prefetch)",
    "shared": "read each page once for the rows that share it (a request's verify rows): a workgroup a request's "
    "page, its rows scored against it together; first `replay --same-rows INDEX:L` on its captured calls (a "
    "request's rows on one row's pages: no faster, the re-reads cost nothing and this is not its structure), then a "
    "hand-written skeleton, then forge",
    "no floor": "tune, or give it a floor first (the catalogue's floors): its room is unknown",
    "boundary": "fold the stage boundary: one launch whose later stage issues its weight loads before it waits for "
    "the earlier stage's per-block flags; a hand-written skeleton, then forge (method.md: A chain of GEMMs that pays)",
    "boundary short": "the time between the op's launches is no more than a launch's: folded, a boundary inside one "
    "launch costs about as much (method.md, What a stage boundary costs); nothing to take",
    "boundary unpriced": "the fold's cost to the launches' residency is not known (a launch's registers missing): "
    "give them (--launch-regs) before a skeleton; not a structure item until priced",
    "boundary net": "folded, the boundary does not pay: what a boundary inside one launch costs and the waves the "
    "fold's registers take from its launches leave no more than the noise (the evidence's net); do not fold "
    "(method.md, What a stage boundary costs: MiniMax-M3.1's MoE in one launch, 1.34-1.64x its two launches)",
    "boundary blind": "nothing the later launch reads is known to be its own weights, loadable before a wait for the "
    "earlier one: a fold that cannot load ahead of its wait ties at best (method.md, What a stage boundary costs); "
    "give the later launch's floor (--floors) or name it (--prefetchable) where its bytes are its weights",
}


@dataclass
class Level:
    concurrency: int
    rows: int | None = None
    step_us: float | None = None
    sites: list = field(default_factory=list)
    price: dict | None = None


# ---------------------------------------------------------------- inputs


def load_survey(given: str | Path, rows: dict[int, int] | None = None) -> tuple[dict[int, Level], dict]:
    """{concurrency: Level} and the floors beside them (floors.json)."""
    path = Path(given)
    root = path.parent if path.is_file() else path
    if not root.is_dir():
        raise ValueError(f"{given}: no survey directory")
    levels: dict[int, Level] = {}
    for d in sorted(root.glob("c[0-9]*")):
        f = d / "gaps.jsonl"
        if not (d.name[1:].isdigit() and f.is_file()):
            continue
        sites = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        sites = [s for s in sites if str(s.get("format", "aklr-gaps/1")).startswith("aklr-gaps/")]
        level = Level(int(d.name[1:]), sites=sites)
        if (d / "price.json").is_file():
            level.price = json.loads((d / "price.json").read_text())
            level.rows = level.price.get("rows")
            level.step_us = 1e3 * level.price["step_ms"] if level.price.get("step_ms") else None
        levels[level.concurrency] = level
    if not levels:
        raise ValueError(f"{given}: no c<N>/gaps.jsonl under it (survey.sh's output)")
    summary = root / "summary.md"
    if summary.is_file():
        for c, r, step in ROWS_HEADING.findall(summary.read_text()):
            if int(c) in levels:
                levels[int(c)].rows = levels[int(c)].rows or int(r)
                levels[int(c)].step_us = levels[int(c)].step_us or 1e3 * float(step)
    for c, r in (rows or {}).items():
        if c in levels:
            levels[c].rows = r
    for level in levels.values():
        if level.step_us is None:  # a site's share is calls x us over the step
            shares = [s["per_step"] * s["us"] / s["share"] for s in level.sites if s.get("share")]
            level.step_us = statistics.median(shares) if shares else None
    floors = {}
    if (root / "floors.json").is_file():
        floors = json.loads((root / "floors.json").read_text()).get("floors", {})
    return levels, floors


def load_census(given: str | Path) -> list[dict]:
    """The census's records, a workload each: those it measured (kernel, baseline) and those it could not (an
    `error`, a stand-in whose inputs could not be drawn: no launch count there)."""
    lines = Path(given).read_text().splitlines()
    return [
        r
        for r in (json.loads(x) for x in lines if x.strip())
        if "schema" in r and ("kernel" in r or "baseline" in r or "error" in r)
    ]


def _row_of(axes: dict) -> int | None:
    return next((int(axes[a]) for a in ROW_AXES if a in axes and str(axes[a]).lstrip("-").isdigit()), None)


def census_launches(
    records: list[dict], family: str, ops: list[str], rows: int | None
) -> tuple[int | None, str] | None:
    """(the kernels a call launches, which: the op's kernel or its baseline) of the census workload nearest `rows`
    whose kernel or baseline launches `family`, the site's own op first. Where the site's op has a workload at
    exactly `rows` that the census could not measure (a stand-in whose inputs it could not draw), no other row's
    count stands in for it: (None, why)."""
    failed = [
        r
        for r in records
        if r.get("error")
        and rows is not None
        and _row_of(r.get("axes") or {}) == rows
        and any(str(r.get("contract", "")).startswith(o + "@") for o in ops)
    ]
    found = []
    for r in records:
        for side in ("kernel", "baseline"):
            part = r.get(side) or {}
            if part.get("launches") and any(chains.family(n) == family for n, _ in part.get("kernels", [])):
                mine = any(str(r.get("contract", "")).startswith(o + "@") for o in ops)
                row = _row_of(r.get("axes") or {})
                gap = abs(row - rows) if row is not None and rows is not None else 0
                found.append((not mine, gap, int(part["launches"]), side, r))
    exact = [f for f in found if not f[0] and f[1] == 0]
    if failed and not exact:
        r = failed[0]
        why = " ".join(str(r["error"]).split())[:160]
        return (
            None,
            f"{r.get('contract', '?')} at {rows} rows not measured by the census ({why}): no exact baseline",
        )
    if not found:
        return None
    _, _, n, side, r = min(found, key=lambda f: f[:2])
    label = f"{r.get('contract', '?')} {'kernel' if side == 'kernel' else 'baseline'} at {_row_of(r.get('axes') or {})} rows"
    return n, label


def load_trace(given: str | Path) -> tuple[dict[str, int], dict[str, int], int | None]:
    """({family: median workgroups a launch}, {family: median rows a call}, the CUs) from a trace: rocprofv3's
    kernel_trace.csv (Grid_Size over Workgroup_Size, each axis), or a trace JSON whose kernel events carry a grid
    (args grid, in workgroups) or name the op that launched them (args External id) where that op's input shapes
    were recorded (a torch profile with record_shapes: the first input's first dimension, its rows); the CUs from
    a JSON trace's device properties."""
    path = Path(given)
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    seen: dict[str, list[int]] = {}
    shaped: dict[str, list[int]] = {}
    cus = None
    for f in files:
        if f.suffix == ".csv":
            with f.open() as handle:
                for r in csv.DictReader(handle):
                    n = _workgroups_csv(r)
                    if n and r.get("Kernel_Name"):
                        seen.setdefault(chains.family(re.sub(r"\(.*", "", r["Kernel_Name"])), []).append(n)
        elif f.name.endswith((".json", ".json.gz")):
            opener = gzip.open if f.name.endswith(".gz") else open
            with opener(f, "rt") as handle:
                doc = json.load(handle)
            events = doc.get("traceEvents", []) if isinstance(doc, dict) else doc
            props = doc.get("deviceProperties") if isinstance(doc, dict) else None
            if props and props[0].get("numSms"):
                cus = int(props[0]["numSms"])
            dims = {}
            for e in events:
                args = e.get("args") or {}
                if (
                    e.get("cat") == "cpu_op"
                    and args.get("External id") is not None
                    and args.get("Input Dims")
                ):
                    first = next((d for d in args["Input Dims"] if isinstance(d, list) and d), None)
                    if first and isinstance(first[0], int):
                        dims[args["External id"]] = first[0]
            for e in events:
                if e.get("cat") != "kernel":
                    continue
                args = e.get("args") or {}
                family = chains.family(re.sub(r"\(.*", "", e["name"]))
                grid = args.get("grid")
                if isinstance(grid, list) and grid:
                    n = 1
                    for g in grid:
                        n *= max(int(g), 1)
                    seen.setdefault(family, []).append(n)
                if args.get("External id") in dims:
                    shaped.setdefault(family, []).append(dims[args["External id"]])
    median = {k: int(statistics.median(v)) for k, v in seen.items()}
    return median, {k: int(statistics.median(v)) for k, v in shaped.items()}, cus


def load_traces(given: list[str]) -> tuple[dict, dict, int | None]:
    """--trace [c<N>=]PATH, repeated: {(level or None, family): workgroups}, {(level or None, family): rows a call},
    the CUs. A trace with no level stands for every level."""
    grids, rows, cus = {}, {}, None
    for g in given:
        m = re.fullmatch(r"c(\d+)=(.+)", g)
        level, path = (int(m[1]), m[2]) if m else (None, g)
        if not Path(path).exists():
            raise ValueError(f"--trace {g}: no such file or directory")
        found, shaped, n = load_trace(path)
        grids.update({(level, k): v for k, v in found.items()})
        rows.update({(level, k): v for k, v in shaped.items()})
        cus = cus or n
    return grids, rows, cus


def _at(table: dict, level: int, family: str):
    """A (level, family) entry, else the family's for every level."""
    return table.get((level, family), table.get((None, family)))


def _workgroups_csv(r: dict) -> int | None:
    n = 1
    for axis in "XYZ":
        grid, wg = r.get(f"Grid_Size_{axis}"), r.get(f"Workgroup_Size_{axis}")
        if grid in (None, "") and axis == "X":
            grid, wg = r.get("Grid_Size"), r.get("Workgroup_Size")
        if grid in (None, ""):
            continue
        try:
            n *= max(-(-int(grid) // max(int(wg or 1), 1)), 1)
        except ValueError:
            return None
    return n


def load_hits(given: str | Path) -> set[int]:
    """The rows a MoE's routing was recorded at: `fuse_kernel hits`' text, or its {experts: {rows: distinct}} JSON."""
    from . import price

    found = price.hits_of(
        Path(given).read_text(), None
    )  # every scenario's rows, whatever expert count its name has
    return {int(r) for by_rows in found.values() for r in by_rows}


def load_server_log(given: str | Path) -> dict[str, set[int]]:
    """{op: the rows any of its lines names, served or not} from a server log's [aklr op] lines (served.parse)."""
    from . import served

    _, ops, _ = served.parse(Path(given).read_text(errors="replace").splitlines())
    out: dict[str, set[int]] = {}
    for op in ops:
        name = op.contract.split("@")[0]
        rows = out.setdefault(name, set())
        for values in op.points.values():
            rows |= set(values)
    return out


# ---------------------------------------------------------------- one site


def _price_line(price: dict | None, family: str) -> dict | None:
    """The price line (a part before its parent) whose families hold this one."""
    if not price:
        return None
    lines = [line for line in price.get("lines", []) if family in (line.get("families") or {})]
    return min(
        lines, key=lambda line: (not line.get("parent"), len(line.get("families") or {})), default=None
    )


def _spec_mb(spec: dict, rows: int) -> float:
    rows = int(spec.get("rows", rows))
    mb = float(spec.get("mb", 0.0)) + rows * float(spec.get("kb_per_row", 0.0)) / 1e3
    if "experts" in spec:
        experts, top_k = int(spec["experts"]), int(spec["top_k"])
        hit = spec.get("experts_hit", gaps._uniform_hit(experts, top_k, rows))
        hit = gaps._hit_at(hit, rows, experts, top_k) if isinstance(hit, dict) else float(hit)
        mb += hit * float(spec["mb_per_expert"])
    return mb


def floor_of(site: dict, level: Level, floors: dict, ceiling: float, rows: int | None = None) -> dict:
    """{floor_us, from, mb, ceiling_share}: the site's floor, the bytes a call reads, at what share of the ceiling."""
    us = site["us"]
    if site.get("floor_us"):
        f = float(site["floor_us"])
        return {
            "floor_us": f,
            "from": site.get("floor_from") or "gaps",
            "mb": f * ceiling,
            "ceiling_share": f / us,
        }
    rows = rows if rows is not None else level.rows
    spec = gaps.floor_spec(site["site"], floors, site.get("raw", "")) if floors else None
    if spec is not None and rows:
        f = gaps.floor_us(spec, rows)
        mb = _spec_mb(spec, rows)
        return {"floor_us": f, "from": "floors", "mb": mb, "ceiling_share": mb / ceiling / us}
    line = _price_line(level.price, site["family"])
    if line and line.get("kernel_us") and line.get("floor_us") is not None:
        part = us * line["floor_us"] / line["kernel_us"]  # the line's floor over its kernels by time
        mb = (line.get("gb") or 0.0) * 1e3 * us / line["kernel_us"]
        where = f"price line {line['name']}"
        return {
            "floor_us": max(gaps.FIXED_US, part),
            "from": where,
            "mb": mb,
            "ceiling_share": (mb / ceiling / us) if mb else None,
        }
    return {"floor_us": None, "from": "", "mb": None, "ceiling_share": None}


def off_path(
    site: dict, rows: int | None, hit_rows: set[int] | None, hits_op: str, logged: dict
) -> tuple[list[str], list[str]]:
    """(why the site's op is off the decode path at `rows`, why it is on it). Off: the recorded routing (--hits,
    for the ops --hits-op names) has no call at these rows; the server's log names the op at other rows and
    never these; gaps calls the site `off path` (its census baseline launches kernels the step never runs). On:
    the routing recorded calls at these rows, which overrides gaps' guess (a census stand-in's baseline is not
    serving's), not the log's silence (the log names an op at every call key, the graphs' captures included)."""
    off, on = [], []
    if rows is None or str(site.get("who", "")).endswith("?"):  # gaps' guess of the op: not the op's site
        return off, on
    routed = [op for op in site.get("ops") or [] if hit_rows is not None and re.search(hits_op, op)]
    for op in routed:
        if rows in hit_rows:
            on.append(f"{op}'s routing recorded calls at {rows} rows (hits)")
        else:
            off.append(
                f"{op}'s routing recorded no call at {rows} rows (hits: {_spans(hit_rows)} rows): the decode "
                "path at this level skips its route point"
            )
    for op in site.get("ops") or []:
        if op in logged and rows not in logged[op]:
            off.append(f"the server's log has {op} at {_spans(logged[op])} rows and nowhere at {rows}")
    if site.get("who") == "off path" and not on:
        off.append(f"gaps calls it off path: {site.get('note') or 'its op is not on this path'}")
    return off, on


def _spans(values) -> str:
    from . import served

    return served.spans(sorted(values))


def site_rows(site: dict, level: Level, floors: dict, given: dict, traced: dict) -> tuple[int | None, str]:
    """The rows of the site's own calls, and where they came from: --rows FAMILY:c<N>=R, else a trace that recorded
    the calls' shapes, else the site's floor's own `rows` (the catalogue's, a draft's), else the level's rows a
    call (the verify's: requests x its tokens)."""
    fam, c = site["family"], level.concurrency
    for (lv, pattern), r in given.items():
        if lv == c and re.fullmatch(pattern, fam):
            return r, f"--rows {pattern}:c{c}"
    r = _at(traced, c, fam)
    if r is not None:
        return r, "the trace's calls"
    spec = gaps.floor_spec(site["site"], floors, site.get("raw", "")) if floors else None
    if spec is not None and spec.get("rows"):
        return int(spec["rows"]), "its floor's rows"
    return level.rows, "the level's rows a call"


def site_item(
    site,
    level,
    floors,
    crit,
    census,
    grids,
    hit_rows,
    hits_op,
    logged,
    index,
    given=None,
    traced=None,
    shared=None,
) -> dict:
    us, per_step, alone = float(site["us"]), float(site["per_step"]), float(site.get("alone", 1.0))
    fam = site["family"]
    rows, rows_from = site_rows(site, level, floors, given or {}, traced or {})
    fl = floor_of(site, level, floors, crit.ceiling_tbs, rows)  # TB/s is MB a us
    floor = fl["floor_us"]
    x_floor = us / floor if floor else None
    room = per_step * (us - (floor or 0.0)) * alone
    launches = census_launches(census, fam, site.get("ops") or [], rows) if census else None
    wg = _at(grids, level.concurrency, fam)
    who = site.get("who", "")
    ops = site.get("ops") or []
    item = {
        "id": f"c{level.concurrency}/{triage_slug(fam)}" + (f"-{index}" if index > 1 else ""),
        "case": f"c{level.concurrency}",
        "launch": "-",
        "stage": fam,
        "site": site["site"],
        "rows": rows,
        "rows_from": rows_from,
        "us": max(room, 0.0),
        "kind": "tune",
        "reasons": [],
        "evidence": [],
        "advice": "",
        "row": {
            "us_call": us,
            "per_step": per_step,
            "share": site.get("share"),
            "alone": alone,
            "floor_us": floor,
            "floor_from": fl["from"],
            "x_floor": x_floor,
            "mb": fl["mb"],
            "ceiling_share": fl["ceiling_share"],
            "launches": launches[0] if launches and launches[0] else None,
            "workgroups": wg,
            "who": who,
            "ops": ops,
        },
        "forge_rounds": [],
    }
    ev = item["evidence"]
    ev.append(
        f"{us:.1f} us a call, {per_step:g} a step, {100 * (site.get('share') or 0):.1f}% of the step "
        f"({100 * alone:.0f}% alone)" + (f"; {who}: {', '.join(ops)}" if ops else f"; {who}" if who else "")
    )
    if rows is not None:
        level_rows = "" if rows == level.rows or level.rows is None else f"; the level's are {level.rows}"
        ev.append(f"{rows} rows a call ({rows_from}{level_rows})")
    if floor:
        cs = fl["ceiling_share"]
        ev.append(
            f"floor {floor:.1f} us ({fl['from']}), {x_floor:.1f}x it"
            + (
                f"; {fl['mb']:.1f} MB a call at {100 * cs:.1f}% of the ceiling"
                if fl["mb"] and cs is not None
                else ""
            )
        )
    if launches and launches[0]:
        ev.append(f"{launches[0]} launch{'es' if launches[0] > 1 else ''} a call ({launches[1]}, census)")
    elif launches:
        ev.append(f"launches unknown: {launches[1]}")
    if wg is not None:
        ev.append(f"{wg} workgroups a launch on {crit.cus} CUs")
    if site.get("note"):
        ev.append(f"gaps: {site['note']}")
    reasons = []
    away, near = off_path(site, rows, hit_rows, hits_op, logged)
    if near and site.get("who") == "off path":
        ev.append(
            "on the path after all: " + "; ".join(near) + " (gaps' off path is its census stand-in's guess)"
        )
    if away:
        item.update(kind="not on path", us=per_step * us * alone, advice=ADVICE["not on path"])
        reasons.append(("not on path", per_step * us * alone, "; ".join(away)))
    elif floor and x_floor <= crit.done_x:
        item.update(kind="floor", advice=ADVICE["floor"])
    else:
        cs = fl["ceiling_share"]
        slow = cs is not None and cs < crit.structure_bw
        if slow and wg is not None and wg < crit.wg_share * crit.cus:
            reasons.append(
                (
                    "grid",
                    room,
                    f"{wg} workgroups on {crit.cus} CUs at {100 * cs:.1f}% of the ceiling: the grid binds",
                )
            )
        elif slow and wg is None and x_floor is not None and x_floor >= crit.far_x:
            reasons.append(
                (
                    "far",
                    room,
                    f"{x_floor:.0f}x its floor at {100 * cs:.1f}% of the ceiling, its grid not read: its time is "
                    "not its bytes'",
                )
            )
        if launches and launches[0] and launches[0] > crit.max_launches:
            reasons.append(
                ("launches", room, f"its op launches {launches[0]} kernels a call, over {crit.max_launches}")
            )
        over = shared_at(shared or {}, fam, rows)
        if over is not None:
            ev.append(f"its calls read {over:.1f}x the distinct pages at {rows} rows (hits --shared)")
            busy = not slow or (wg is not None and wg >= crit.cus)
            if over >= crit.shared_x and not busy:
                ev.append(
                    f"not its structure here: at {100 * cs:.1f}% of the ceiling on "
                    + (f"{wg} workgroups" if wg is not None else "a grid not read")
                    + ", the call waits on its slowest workgroup, and reading each page once lengthens every "
                    "workgroup's path"
                )
            elif over >= crit.shared_x:
                reasons.insert(
                    0,
                    (
                        "shared",
                        room,
                        f"its rows read the same pages {over:.1f}x over: a request's rows share them",
                    ),
                )
        if reasons:
            item.update(kind="structure", advice=ADVICE[reasons[0][0]])
        else:
            item["advice"] = ADVICE["tune" if floor else "no floor"]
    item["reasons"] = [{"reason": r, "us": u, "evidence": t} for r, u, t in reasons]
    ev.extend(t for _, _, t in reasons)
    return item


def triage_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def classify(
    levels,
    floors,
    crit,
    census=(),
    grids=None,
    hit_rows=None,
    hits_op="moe",
    logged=None,
    given=None,
    traced=None,
    shared=None,
) -> list[dict]:
    items = []
    for c in sorted(levels):
        level = levels[c]
        seen: dict[str, int] = {}
        for site in sorted(level.sites, key=lambda s: -(s.get("share") or 0)):
            if (site.get("share") or 0) < crit.min_share or not (site.get("us") or 0) > 0:
                continue
            seen[site["family"]] = seen.get(site["family"], 0) + 1
            items.append(
                site_item(
                    site,
                    level,
                    floors,
                    crit,
                    list(census),
                    grids or {},
                    hit_rows,
                    hits_op,
                    logged or {},
                    seen[site["family"]],
                    given or {},
                    traced or {},
                    shared=shared,
                )
            )
    items.sort(key=lambda i: -i["us"])
    return items


def census_items(records: list[dict], crit) -> list[dict]:
    """With a census alone (no survey: no serving times): each op workload whose served side, its kernel where it
    has one, else its baseline, launches over --max-launches, by that side's traced us a call."""
    items = []
    for r in records:
        side = "kernel" if r.get("kernel") else "baseline"
        part = r.get(side) or {}
        n = int(part.get("launches") or 0)
        if n <= crit.max_launches:
            continue
        row = _row_of(r.get("axes") or {})
        names = ", ".join(chains.family(k) for k, _ in part.get("kernels", []))
        why = f"{r.get('contract', '?')} launches {n} kernels a call at {row} rows ({side}: {names}), over {crit.max_launches}"
        items.append(
            {
                "id": f"{triage_slug(r.get('scenario') or r.get('contract', '?'))}/r{row}",
                "case": f"r{row}",
                "launch": "-",
                "stage": r.get("contract", "?"),
                "site": names,
                "rows": row,
                "us": float(part.get("us") or 0.0),
                "kind": "structure",
                "reasons": [{"reason": "launches", "us": float(part.get("us") or 0.0), "evidence": why}],
                "evidence": [why],
                "advice": ADVICE["launches"],
                "row": {
                    "us_call": float(part.get("us") or 0.0),
                    "per_step": 1.0,
                    "share": None,
                    "alone": 1.0,
                    "floor_us": None,
                    "floor_from": "",
                    "x_floor": None,
                    "mb": None,
                    "ceiling_share": None,
                    "launches": n,
                    "workgroups": None,
                    "who": side,
                    "ops": [str(r.get("contract", "?")).split("@")[0]],
                },
                "forge_rounds": [],
            }
        )
    items.sort(key=lambda i: -i["us"])
    return items


# ---------------------------------------------------------------- the boundary between an op's own launches


def case_key(case_id: str) -> str:
    """One name for a workload however a record writes it: `n_tokens=64,sorted_rows=2304` (opcheck, a forge's
    cases) and `n_tokens_64_sorted_rows_2304-<hash>` (a forge analysis's directories) are the same case; `r64` is
    a case given by its rows alone."""
    text = re.sub(r"-[0-9a-f]{6,}$", "", str(case_id).strip())
    return re.sub(r"[=,\s]+", "_", text).strip("_")


def case_rows(case_id: str) -> int | None:
    """The workload's rows: its row axis (ROW_AXES, the first it has), or r<rows>."""
    key = case_key(case_id)
    m = re.fullmatch(r"r(\d+)", key)
    if m:
        return int(m[1])
    for axis in ROW_AXES:
        m = re.search(rf"(?:^|_){axis}_(\d+)(?:_|$)", key)
        if m:
            return int(m[1])
    return None


def load_launches(given: list[str]) -> dict[str, list[tuple[str, dict]]]:
    """{case key: [(kernel, its stats)] in launch order}: a forge analysis's kernel_trace_summary.json
    ({case: {kernel: {median_us, grid_wg, vgpr, agpr, lds, ...}}}, the kernels in the order the call launches them),
    one file or several."""
    out: dict[str, list[tuple[str, dict]]] = {}
    for path in given:
        doc = json.loads(Path(path).read_text())
        if not isinstance(doc, dict):
            raise ValueError(f"--launches {path}: not a {{case: {{kernel: stats}}}} record")
        for case, kernels in doc.items():
            if not isinstance(kernels, dict) or not all(
                isinstance(s, dict) and "median_us" in s for s in kernels.values()
            ):
                raise ValueError(f"--launches {path}: case {case} has no median_us a kernel")
            out[case_key(case)] = list(kernels.items())
    return out


def load_call_us(given: list[str]) -> dict[str, float]:
    """{case key: the call's us}: a forge's orchestration context.json (its cases' latency_ms), a JSON mapping a case
    to its us, or CASE=US by hand (r64=58.9: the case of 64 rows)."""
    out: dict[str, float] = {}
    for g in given:
        path = Path(g)
        if not path.is_file() and "=" in g:
            case, _, us = g.rpartition("=")
            out[case_key(case)] = float(us)
            continue
        doc = json.loads(path.read_text())
        if isinstance(doc, dict) and isinstance(doc.get("cases"), list):
            for c in doc["cases"]:
                if c.get("case_id") and c.get("latency_ms") is not None:
                    out[case_key(c["case_id"])] = 1e3 * float(c["latency_ms"])
        elif isinstance(doc, dict):
            out.update({case_key(k): float(v) for k, v in doc.items() if isinstance(v, (int, float))})
        else:
            raise ValueError(f"--call-us {g}: neither a forge context (cases[].latency_ms) nor {{case: us}}")
    return out


def _call_of(calls: dict[str, float], key: str, rows: int | None) -> float | None:
    if key in calls:
        return calls[key]
    return calls.get(f"r{rows}") if rows is not None else None


def _launch_text(name: str, s: dict) -> str:
    parts = [f"{float(s['median_us']):.2f} us"]
    if s.get("grid_wg") is not None:
        parts.append(f"{s['grid_wg']} workgroups")
    if s.get("vgpr") is not None:
        parts.append(f"{s['vgpr']} VGPRs + {s.get('agpr', 0)} AGPRs")
    if s.get("lds") is not None:
        parts.append(f"{s['lds']} B LDS")
    return f"{name}: " + ", ".join(parts)


def _weights_mb(spec: dict, rows: int) -> float:
    """The bytes of a floor that are the kernel's own weights (its experts at the routing, its fixed MB), not its
    rows' activations (kb_per_row)."""
    mb = float(spec.get("mb", 0.0))
    if "experts" in spec:
        experts, top_k = int(spec["experts"]), int(spec["top_k"])
        hit = spec.get("experts_hit", gaps._uniform_hit(experts, top_k, rows))
        hit = gaps._hit_at(hit, rows, experts, top_k) if isinstance(hit, dict) else float(hit)
        mb += hit * float(spec["mb_per_expert"])
    return mb


def _align(n: int, to: int) -> int:
    return -(-int(n) // to) * to


def waves_a_simd(vgpr: int, agpr: int, lds: int, crit) -> int:
    """A launch's resident waves a SIMD on CDNA3/4: the unified register file holds 512 a lane, a wave taking its
    VGPRs (to 4) then its AGPRs, in granules of 8; at most 8 waves; and as many workgroups a CU as its LDS lets
    (crit.lds_kb), crit.wg_waves waves each over the CU's 4 SIMDs."""
    regs = _align(_align(int(vgpr), 4) + int(agpr or 0), 8)
    waves = min(8, 512 // regs) if regs else 8
    if lds:
        waves = min(waves, (int(crit.lds_kb) * 1024 // int(lds)) * int(crit.wg_waves) // 4)
    return max(waves, 0)


ISA_FIELDS = {
    "vgpr": re.compile(r"^\s*\.vgpr_count:\s*(\d+)", re.MULTILINE),
    "agpr": re.compile(r"^\s*\.agpr_count:\s*(\d+)", re.MULTILINE),
    "lds": re.compile(r"^\s*\.group_segment_fixed_size:\s*(\d+)", re.MULTILINE),
}


def fold_regs(given: str) -> dict | None:
    """--fold-vgpr: the folded kernel's registers, a number of VGPRs, or a compiled kernel's assembly (FlyDSL's
    21_final_isa.s, llvm-objdump's notes): its .vgpr_count, .agpr_count and .group_segment_fixed_size. None for
    none given."""
    if not given:
        return None
    if given.strip().isdigit():
        return {"vgpr": int(given), "agpr": 0, "lds": None, "from": "--fold-vgpr"}
    text = Path(given).read_text(errors="replace")
    found = {k: (int(m[1]) if (m := rx.search(text)) else None) for k, rx in ISA_FIELDS.items()}
    if found["vgpr"] is None:
        raise ValueError(f"--fold-vgpr {given}: neither a number nor an assembly with a .vgpr_count")
    return {**found, "agpr": found["agpr"] or 0, "from": f"{Path(given).name}'s metadata"}


def launch_regs_given(pairs: list[str]) -> dict[str, dict]:
    """--launch-regs FAMILY=VGPRS[+AGPRS][:LDS], repeatable: a launch's registers where its record has none."""
    out = {}
    for pair in pairs:
        family, _, value = pair.partition("=")
        m = re.fullmatch(r"(\d+)(?:\+(\d+))?(?::(\d+))?", value.strip())
        if not family.strip() or not m:
            raise ValueError(f"--launch-regs {pair}: FAMILY=VGPRS[+AGPRS][:LDS]")
        out[family.strip()] = {"vgpr": int(m[1]), "agpr": int(m[2] or 0), "lds": int(m[3]) if m[3] else None}
    return out


def _regs_of(name: str, family: str, stats: dict, given: dict[str, dict]) -> dict | None:
    """A launch's registers: --launch-regs's where a pattern matches its family, else its record's (a forge
    analysis reads them from the code object); None where neither has them."""
    for pattern, regs in given.items():
        if re.search(pattern, family) or re.search(pattern, name):
            return {**regs, "from": "--launch-regs"}
    if stats.get("vgpr") is None:
        return None
    return {
        "vgpr": int(stats["vgpr"]),
        "agpr": int(stats.get("agpr") or 0),
        "lds": int(stats["lds"]) if stats.get("lds") is not None else None,
        "from": "the launch record",
    }


def residency(kernels, names, crit, given_regs=None, folded=None) -> dict:
    """What folding the launches costs their residency: each launch's waves a SIMD, the folded kernel's (its
    registers --fold-vgpr's, else the largest launch's and crit.fold_vgpr_extra; its LDS the largest launch's), and
    the time that loss is priced at: crit.residency_x x each launch's us x the share of its waves the fold takes
    away. {"us": None, "missing": [...]} where a launch's registers are not known: not priced."""
    regs = [_regs_of(n, f, s, given_regs or {}) for (n, s), f in zip(kernels, names)]
    missing = [f for r, f in zip(regs, names) if r is None]
    if missing:
        return {"us": None, "missing": missing}
    waves = [waves_a_simd(r["vgpr"], r["agpr"], r["lds"] or 0, crit) for r in regs]
    largest = max(_align(_align(r["vgpr"], 4) + r["agpr"], 8) for r in regs)
    lds = max((r["lds"] or 0) for r in regs)
    if folded:
        fold = {
            "vgpr": folded["vgpr"],
            "agpr": folded["agpr"],
            "lds": folded["lds"] or lds,
            "from": folded["from"],
        }
    else:
        fold = {
            "vgpr": largest + int(crit.fold_vgpr_extra),
            "agpr": 0,
            "lds": lds,
            "from": f"the largest launch's {largest} and {crit.fold_vgpr_extra} a fold adds (--fold-vgpr-extra)",
        }
    fold_waves = waves_a_simd(fold["vgpr"], fold["agpr"], fold["lds"], crit)
    lost = [max(0.0, 1 - fold_waves / w) if w else 0.0 for w in waves]
    us = crit.residency_x * sum(float(s["median_us"]) * x for (_, s), x in zip(kernels, lost))
    return {
        "us": us,
        "missing": [],
        "waves": waves,
        "regs": [_align(_align(r["vgpr"], 4) + r["agpr"], 8) for r in regs],
        "lds": [r["lds"] for r in regs],
        "fold": fold,
        "fold_waves": fold_waves,
        "lost": lost,
    }


def boundary_items(
    launches: dict[str, list[tuple[str, dict]]],
    calls: dict[str, float],
    floors: dict,
    crit,
    per_step: float = 1.0,
    prefetchable: str = "",
    warn=None,
    given_regs: dict | None = None,
    folded: dict | None = None,
) -> list[dict]:
    """An item a case of an op in two launches or more: the time its call takes past its launches' own (the
    boundary: the launch gaps, the earlier launch's tail and the later one's ramp, none of it a kernel's), a
    structure item ("boundary") where that is more than a launch costs (--launch-us) and a later launch reads
    weights it can load before waiting for the earlier one (its floor's expert or fixed bytes, or --prefetchable
    names it): those bytes are what the fold moves (SKILL.md: a merge of stages pays only where the fold moves real
    bytes). Its us: the boundary x --calls-per-step (1: a call's)."""
    items = []
    for key, kernels in launches.items():
        rows = case_rows(key)
        if len(kernels) < 2:
            continue
        call = _call_of(calls, key, rows)
        if call is None:
            if warn:
                warn(f"--launches {key}: no call time (--call-us), its boundary not read")
            continue
        names = tuple(chains.family(n) for n, _ in kernels)
        total = sum(float(s["median_us"]) for _, s in kernels)
        boundary = call - total
        floors_us, mbs, moved, blind = [], [], [], []
        for i, (name, s) in enumerate(kernels):
            spec = gaps.floor_spec(gaps.site(names, i), floors, name) if floors and rows else None
            floors_us.append(gaps.floor_us(spec, rows) if spec else None)
            mbs.append(_spec_mb(spec, rows) if spec else None)
            if i == 0:
                continue
            weights = _weights_mb(spec, rows) if spec else 0.0
            if weights > 0:
                moved.append((names[i], weights))
            elif prefetchable and re.search(prefetchable, names[i]):
                blind.append(names[i])
        floor = sum(floors_us) if all(f is not None for f in floors_us) else None
        mb = sum(mbs) if all(m is not None for m in mbs) else None
        stage = ">".join(names)
        item = {
            "id": f"r{rows}/{triage_slug(stage)}",
            "case": f"r{rows}",
            "launch": "-",
            "stage": stage,
            "site": stage,
            "rows": rows,
            "rows_from": "the case's row axis",
            "us": max(boundary, 0.0) * per_step,
            "kind": "floor",
            "reasons": [],
            "evidence": [],
            "advice": "",
            "boundary": {
                "call_us": call,
                "launches_us": [float(s["median_us"]) for _, s in kernels],
                "boundary_us": boundary,
                "prefetchable_mb": sum(m for _, m in moved) if moved else None,
                "prefetchable": [n for n, _ in moved] + blind,
            },
            "row": {
                "us_call": call,
                "per_step": per_step,
                "share": None,
                "alone": 1.0,
                "floor_us": floor,
                "floor_from": "floors, a launch each" if floor else "",
                "x_floor": call / floor if floor else None,
                "mb": mb,
                "ceiling_share": (mb / crit.ceiling_tbs / call) if mb else None,
                "launches": len(kernels),
                "workgroups": kernels[0][1].get("grid_wg"),
                "who": "launches",
                "ops": [],
            },
            "forge_rounds": [],
        }
        ev = item["evidence"]
        ev.append(
            f"{call:.2f} us a call, its {len(kernels)} launches "
            + " + ".join(f"{float(s['median_us']):.2f}" for _, s in kernels)
            + f" us: {boundary:.2f} us is no kernel's (launch gaps, the earlier launch's tail, the later one's ramp)"
        )
        ev += [_launch_text(n, s) for n, s in kernels]
        for i, (f, m) in enumerate(zip(floors_us, mbs)):
            if f:
                ev.append(
                    f"{names[i]}: floor {f:.1f} us, {float(kernels[i][1]['median_us']) / f:.2f}x it ({m:.0f} MB)"
                )
        ev.append(
            f"a launch costs {crit.launch_us:g} us in a graph replay (method.md, What one launch costs): the boundary "
            f"is {boundary / crit.launch_us:.1f} of them"
        )
        for n, m in moved:
            ev.append(
                f"{n} reads {m:.0f} MB of its own weights, nothing of the earlier launch's output: those loads can "
                "be issued before a wait for it, the bytes a fold moves"
            )
        for n in blind:
            ev.append(f"{n} named prefetchable (--prefetchable): its weights' bytes not known (no floor)")
        res = residency(kernels, names, crit, given_regs, folded)
        noise = crit.net_noise_pct / 100 * call
        net = None if res["us"] is None else boundary - crit.fold_boundary_us - res["us"]
        item["boundary"].update(
            in_launch_us=crit.fold_boundary_us,
            residency_us=res["us"],
            net_us=net,
            noise_us=noise,
            waves=res.get("waves"),
            fold=res.get("fold"),
            fold_waves=res.get("fold_waves"),
            unpriced=res["missing"] or None,
        )
        item["us"] = max(net or 0.0, 0.0) * per_step
        if net is None:
            ev.append(
                "residency loss not counted: no registers for "
                + ", ".join(res["missing"])
                + " (its launch record has none: --launch-regs FAMILY=VGPRS[+AGPRS][:LDS])"
            )
        else:
            each = ", ".join(
                f"{n} {w} (VGPRs {r}" + (f", LDS {lds} B" if lds else "") + ")"
                for n, w, r, lds in zip(names, res["waves"], res["regs"], res["lds"])
            )
            fold = res["fold"]
            ev.append(
                f"waves a SIMD: {each}; folded {res['fold_waves']} ({fold['vgpr']} VGPRs: {fold['from']})"
            )
            ev.append(
                f"folded: a boundary inside one launch {crit.fold_boundary_us:g} us (method.md, What a stage boundary "
                f"costs) and residency {res['us']:.2f} us ({crit.residency_x:g} x ("
                + " + ".join(
                    f"{float(s['median_us']):.2f} x {x:.2f}" for (_, s), x in zip(kernels, res["lost"])
                )
                + f"), a launch's us x the share of its waves lost): net {boundary:.2f} - {crit.fold_boundary_us:g} - {res['us']:.2f} = {net:+.2f} us a call, "
                f"against a noise of {noise:.2f} us ({crit.net_noise_pct:g}% of the call)"
            )
        if boundary < crit.launch_us:
            item["advice"] = ADVICE["boundary short"]
        elif not (moved or blind):
            item["advice"] = ADVICE["boundary blind"]
        elif net is None:
            item.update(kind="unpriced", advice=ADVICE["boundary unpriced"])
        elif net <= noise:
            item["advice"] = ADVICE["boundary net"]
        else:
            why = (
                f"{boundary:.2f} us between the launches, {net:.2f} us of it left once folded (less "
                f"{crit.fold_boundary_us:g} for a boundary inside one launch and {res['us']:.2f} of residency); "
                + (
                    f"{sum(m for _, m in moved):.0f} MB of the later launch's weights loadable before its wait"
                    if moved
                    else f"{', '.join(blind)} loadable before its wait (bytes not known)"
                )
            )
            item.update(kind="structure", advice=ADVICE["boundary"])
            item["reasons"] = [{"reason": "boundary", "us": item["us"], "evidence": why}]
            ev.append(why)
        items.append(item)
    items.sort(key=lambda i: -i["us"])
    return items


def _unfolded(items: list[dict]) -> str:
    """Why no boundary item is a structure one: the best boundary's net, the two costs taken off it and how much
    each; the boundaries whose residency could not be priced."""
    text = ""
    priced = [i for i in items if (i.get("boundary") or {}).get("net_us") is not None]
    if priced:
        best = max(priced, key=lambda i: i["boundary"]["net_us"])
        b = best["boundary"]
        waves = "/".join(str(w) for w in b["waves"])
        text += (
            f"; the best boundary, {best['id']}: {b['boundary_us']:.2f} us less {b['in_launch_us']:g} (a boundary "
            f"inside one launch) and {b['residency_us']:.2f} (residency: {waves} waves a SIMD, folded "
            f"{b['fold_waves']}) = {b['net_us']:+.2f} us a call, against a noise of {b['noise_us']:.2f}"
        )
    unpriced = [i for i in items if (i.get("boundary") or {}).get("unpriced")]
    if unpriced:
        text += (
            f"; residency not counted at {', '.join(i['id'] for i in unpriced[:4])} (no registers for "
            f"{', '.join(sorted({f for i in unpriced for f in i['boundary']['unpriced']}))}): no yes until priced"
        )
    return text


def conclude(items: list[dict], levels: dict[int, Level], crit) -> dict:
    away: dict[str, list[dict]] = {}
    for i in items:
        if i["kind"] == "not on path":
            for op in i["row"]["ops"] or ["?"]:
                away.setdefault(op, []).append(i)
    route = []
    for op, its in away.items():
        cases = sorted({(int(i["case"][1:]), i["rows"]) for i in its})
        where = ", ".join(f"c{c} ({r} rows)" for c, r in cases)
        by_case: dict[str, float] = {}
        for i in its:
            alone = (i["row"]["share"] or 0.0) * (i["row"]["alone"] or 0.0)
            by_case[i["case"]] = by_case.get(i["case"], 0.0) + alone
        shares = ", ".join(
            f"{100 * s:.0f}% of {c}'s step" for c, s in sorted(by_case.items(), key=lambda kv: int(kv[0][1:]))
        )
        shares += " with no other kernel running"
        families = ", ".join(sorted({i["stage"] for i in its}))
        route.append(
            f"route first: {op} is not on the decode path at {where}: its sites there ({families}; {shares}) run "
            "the framework's own path, which the op's share counts as fallen back; connect its route point at those "
            "rows first, do not forge it"
        )
    structure = [i for i in items if i["kind"] == "structure"]
    if not structure:
        top = next((i for i in items if i["kind"] in ("tune", "structure")), None)
        rest = f"; the largest room is {top['id']} ({top['kind']}, {top['us']:.0f} us a step)" if top else ""
        verdict = {
            "yes": False,
            "item": None,
            "line": "skeleton: no — no structure item" + rest + _unfolded(items),
        }
    else:
        top = structure[0]
        level = levels.get(int(top["case"][1:])) if top["case"][:1] == "c" else None
        step = level.step_us if level else None
        share = top["us"] / step if step else None
        why = top["reasons"][0]["evidence"]
        pct = f" ({100 * share:.1f}% of the step)" if share is not None else ""
        yes = share is None or share >= crit.skeleton_share
        verdict = {
            "yes": yes,
            "item": top["id"],
            "line": f"skeleton: {'yes' if yes else 'no'} — {top['id']}, {top['us']:.0f} us a step{pct}: {why}"
            + ("" if yes else f"; under {100 * crit.skeleton_share:g}% of the step"),
        }
    verdict["route"] = route
    return verdict


def render(source: str, items: list[dict], verdict: dict, crit, top: int) -> str:
    lines = [
        f"== triage of {source} (ceiling {crit.ceiling_tbs:g} TB/s; a site's us its room a step: calls x (us - floor) "
        "x alone)"
    ]
    lines.append(
        f"   {'#':>3} {'us/step':>8}  {'kind':<11} {'case':<5} {'site family':<34}{'rows':>5}{'us/call':>8}"
        f"{'x/step':>7}{'x floor':>8}{'ceil':>7}{'launch':>7}{'wg':>6}  why"
    )
    for n, i in enumerate(items[:top], 1):
        r = i["row"]
        xf = f"{r['x_floor']:.1f}" if r["x_floor"] else "-"
        cs = f"{100 * r['ceiling_share']:.1f}%" if r["ceiling_share"] is not None else "-"
        why = "; ".join(x["reason"] for x in i["reasons"]) or (
            r["floor_from"] if i["kind"] == "floor" else ("no floor" if not r["floor_us"] else "")
        )
        if i.get("rows_from") and i["rows_from"] != "the level's rows a call":
            why = (why + "; " if why else "") + f"{i['rows']} rows: {i['rows_from']}"
        lines.append(
            f"   {n:>3} {i['us']:8.0f}  {i['kind']:<11} {i['case']:<5} {i['stage'][:33]:<34}"
            f"{str(i.get('rows') or '-'):>5}{r['us_call']:8.1f}{r['per_step']:7.1f}{xf:>8}{cs:>7}"
            f"{str(r['launches'] or '-'):>7}{str(r['workgroups'] or '-'):>6}  {why}"
        )
    if len(items) > top:
        lines.append(f"   ... {len(items) - top} more in triage.json")
    lines.append("")
    lines += verdict["route"]
    lines.append(verdict["line"])
    return "\n".join(lines)


def load_shared_reads(pairs: list[str]) -> dict[str, dict[int, float]]:
    """--shared-reads FAMILY=FILE: {family pattern: {rows: all over distinct pages}}, from hits --shared's JSON line
    (`"shared_reads": {...}`) or a file holding that object."""
    out = {}
    for pair in pairs:
        family, _, path = pair.partition("=")
        if not path:
            raise ValueError(f"--shared-reads {pair}: FAMILY=FILE")
        text = Path(path).read_text()
        found = re.search(r'"shared_reads":\s*(\{[^}]*\})', text)
        doc = json.loads(found.group(1) if found else text)
        out[family.strip()] = {int(r): float(x) for r, x in doc.items()}
    return out


def shared_at(shared: dict, family: str, rows: int | None) -> float | None:
    """The all-over-distinct pages of the family's calls at the rows nearest `rows` (a pattern on the family)."""
    for pattern, by_rows in shared.items():
        if by_rows and re.search(pattern, family):
            if rows is None:
                return None
            return by_rows[min(by_rows, key=lambda r: abs(r - rows))]
    return None


def workgroups_given(pairs: list[str]) -> dict:
    """--workgroups FAMILY=N (every level) or FAMILY=c1:8,c2:16,... (a level each): {(level or None, family): N}."""
    out = {}
    for pair in pairs:
        name, _, value = pair.partition("=")
        name = name.strip()
        if value.strip().isdigit():
            out[(None, name)] = int(value)
            continue
        for part in filter(None, (v.strip() for v in value.split(","))):
            c, _, n = part.partition(":")
            if not (c.lstrip("c").isdigit() and n.isdigit()):
                raise ValueError(f"--workgroups {pair}: FAMILY=N, or FAMILY=c<N>:<workgroups>,...")
            out[(int(c.lstrip("c")), name)] = int(n)
    return out


def rows_given(given) -> tuple[dict[int, int], dict]:
    """--rows, comma-separated and repeated: c<N>=R (a level's rows a call, where the survey names none) and
    FAMILY:c<N>=R (a site's own: a draft model's kernel runs at its own rows, not the verify's). -> ({level: rows},
    {(level, family pattern): rows})."""
    levels, families = {}, {}
    for text in [given] if isinstance(given, str) else given:
        for part in filter(None, (p.strip() for p in text.split(","))):
            key, _, r = part.rpartition("=")
            family, _, c = key.rpartition(":")
            if not (c.lstrip("c").isdigit() and r.isdigit()):
                raise ValueError(f"--rows {part}: c<N>=<rows>, or <family>:c<N>=<rows>")
            if family:
                families[(int(c.lstrip("c")), family)] = int(r)
            else:
                levels[int(c.lstrip("c"))] = int(r)
    return levels, families
