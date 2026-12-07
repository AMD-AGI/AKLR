"""Gaps: each kernel of a served step against its floor, and what closing the gap would take.

A step's time is its kernels' time. `gaps` ranks the kernel families of one phase of a step by what they would
return at their floor (`calls x (time - floor)`, as a share of the served step) and says, for each, who runs it
and so who can take it:

  provider    a kernel of an AKLR op behind aiter's plugin interface: a faster kernel for that op at the served
              rows (a schema for KernelForge, e.g. shepherd's candidates)
  plugin      a kernel of an AKLR op of the SGLang or vLLM plugin: a faster kernel inside that op
  coverage    a framework kernel some AKLR op lists as its baseline: the op exists and does not serve here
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

A floor is `FIXED_US + max(bytes / HBM_READ, flops / rate)` per call, from such a `floor`:
`{"mb": weights read per call, "kb_per_row": read per row, "gflop_per_row": ..., "dtype": "bf16|fp8|fp4"}` (and
`"scenario"`, the op's scenario directory at that site, where its family runs at several shapes), or for
experts `{"experts": E, "top_k": k, "mb_per_expert": ...}` (the experts a call reads, at uniform routing: served
routing reads fewer; `"experts_hit"` gives the number read), and `"rows"` where a site's calls see other rows than
the step's (a batch-axis op, a draft model). `"stages": n` adds STAGE_US for each hand-off between dependent stages
inside one launch; a kernel that streams 2 us or more gets SPREAD_US, its slowest workgroup's tail. `"fold": true`
adds FOLD_US for a kernel whose workgroups store
partials and fold them across CUs (split-K, a fused front): that wait does not shrink with the bytes. A kernel with
no floor is listed by its time, so its floor can be added. Measured on MI355X, bf16 weight streams top out near
6 TB/s, about 1.1x of HBM_READ: a kernel at 1.1x of its floor is at the roof, which DONE covers.

A site whose schema the run served and that the catalogue gives no floor gets the kernel optimization book's
(`--book`: a checkout holding `harness/skills/kernel-optimization-book/analysis/roofline.py`; `--tree`: the checkout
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
from dataclasses import dataclass, replace
from pathlib import Path

from . import chains

HBM_READ = 6.59e12  # bytes/s, read-only streams on MI355X (the book's analysis/roofline.py)
RATES = {"bf16": 1749e12, "fp16": 1749e12, "fp8": 3200e12, "fp4": 3200e12}  # FLOP/s, the book's formula rates
FIXED_US = (
    1.6  # an empty kernel's own time on MI355X (1.55-1.62 us, any grid); the book's read probe says 1.2
)
DONE = 1.3  # a kernel within this factor of its floor has nothing left to take (ledger.md, Three sources)
LAUNCH_BOUND_US = 2.0  # a floor under this is a launch's worth: no faster kernel takes the gap, a fusion does
LIGHT_US = 6.0  # ... when the kernel itself takes no more than this: a slower one needs a faster kernel
FOLD_US = 4.5  # store, wait for the tile's other K slices, fold: 4-5 us an item on MI355X, whatever the bytes
SPREAD_US = (
    2.5  # the slowest workgroup's tail behind the average, 2-3 us, in a kernel that streams 2 us or more
)
STAGE_US = 1.5  # a hand-off between dependent stages inside one launch costs about a launch's floor


def floor_us(spec: dict, rows: int) -> float:
    """A kernel call's floor from its catalogue `floor` spec at `rows` rows (or the spec's own `rows`)."""
    rows = int(spec.get("rows", rows))
    mb = float(spec.get("mb", 0.0)) + rows * float(spec.get("kb_per_row", 0.0)) / 1e3
    if "experts" in spec:
        experts, top_k = int(spec["experts"]), int(spec["top_k"])
        hit = experts * (1 - (1 - top_k / experts) ** rows)  # distinct experts expected at uniform routing
        given = spec.get("experts_hit", hit)  # a number, or {rows: number} measured at several row counts
        if isinstance(given, dict):
            given = given[min(given, key=lambda r: abs(int(r) - rows))]
        hit = float(given)
        mb += hit * float(spec["mb_per_expert"])
    flops = rows * float(spec.get("gflop_per_row", 0.0)) * 1e9
    rate = RATES[spec.get("dtype", "bf16")]
    fold = FOLD_US if spec.get("fold") else 0.0
    stages = STAGE_US * max(int(spec.get("stages", 1)) - 1, 0)
    work = max(mb * 1e6 / HBM_READ, flops / rate) * 1e6
    spread = SPREAD_US if work >= 2.0 else 0.0
    return FIXED_US + fold + stages + spread + work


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
    """The `floors` patterns no site of the step matches: written for another build's neighbours, they price nothing."""
    keys = list(sites)
    raws = raws or {}
    return [p for p in floors if not any(floor_spec(k, {p: floors[p]}, raws.get(k, "")) for k in keys)]


@dataclass(frozen=True)
class Gap:
    site: str  # prev>family>next
    per_step: float  # calls a step
    us: float  # a call's time, the tracer's share removed
    share: float  # of the step: per_step x us
    who: str  # provider, plugin, coverage, new op
    ops: tuple[str, ...]  # the AKLR ops that run it, or list it as their baseline
    floor_us: float | None = None
    gap: float | None = None  # of the step: per_step x (us - floor), if a floor is known
    schemas: tuple[str, ...] = ()  # the committed schema files whose kernel launches this family (the census)
    alone: float = 1.0  # share of its time with no other kernel running: the gap counts this part only
    floor_from: str = ""  # catalogue, book
    raw: str = ""  # the site's most frequent raw kernel name
    note: str = ""  # why the role is what it is, where the served log decided it

    @property
    def family(self) -> str:
        return self.site.split(">")[1]

    @property
    def attainment(self) -> float | None:
        return self.floor_us / self.us if self.floor_us and self.us else None

    @property
    def adjusted(self) -> float | None:
        """The gap as SKILL step 6 prices it: halved where the kernel runs within 1.5x of its floor (a near-floor
        kernel's traced saving overshoots), whole where it is further (bytes a rewrite no longer reads)."""
        if self.gap is None:
            return None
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


def served_requests(log_lines) -> dict[int, float]:
    """{requests a step: share of the logged steps} from SGLang's `Decode batch, #running-req: N` lines (one every
    few dozen steps of the counted run): the rows a level serves, which a profiler window's steps can miss."""
    found: dict[int, int] = defaultdict(int)
    for line in log_lines:
        if "Decode batch" in line and (m := re.search(r"#running-req: (\d+)", line)):
            found[int(m[1])] += 1
    total = sum(found.values())
    return {n: c / total for n, c in sorted(found.items())} if total else {}


def served_points(log_lines) -> list[tuple[str, int, bool, tuple[str, str] | None]]:
    """(contract, rows, served, (scenario, hash) of the served kernel or None) of each point the log traces: rows is
    the point's first row axis (m, n_tokens, n_rows, batch, n_requests)."""
    out = []
    for line in log_lines:
        if "[aklr op]" not in line or "point=" not in line:
            continue
        fields = dict(f.split("=", 1) for f in line.split() if "=" in f)
        axes = dict(a.split("=", 1) for a in line.split("point=", 1)[1].split(" ")[0].split(",") if "=" in a)
        axis = next((a for a in _AXES if a in axes), None)
        if axis is None or not axes[axis].isdigit():
            continue
        parts = fields.get("kernel", "-").split(":")
        kernel = (parts[1], parts[2]) if len(parts) == 3 else None
        contract = fields.get("contract", "?").split("@")[0]
        out.append((contract, int(axes[axis]), fields.get("result") == "served", kernel))
    return out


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


def book_floor(book: Path, tree: Path, schema: str, rows: int, cache: dict) -> float | None:
    """The book's floor (roofline.py) of the schema's workload nearest `rows` on its varying axis, us."""
    if schema not in cache:
        script = book / "harness/skills/kernel-optimization-book/analysis/roofline.py"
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
    floor = float(best["floor_us"])  # the book's: its read probe's 1.2 us fixed cost, no tail
    work = floor - 1.2
    return FIXED_US + (SPREAD_US if work >= 2.0 else 0.0) + work  # as floor_us counts a catalogue floor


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
) -> list[Gap]:
    """The step's kernel sites, the largest gap first, then those with no floor by their share. `step_us`: the
    served step (step 1's), in place of the trace's. `floors`: the catalogue's `floors` table. `points`: the log's
    `served_points`: a site's files narrow to those served at `rows`, and an op whose points at `rows` all fell back
    does not run it there (coverage)."""
    over, step = survey.tracer_us, step_us or survey.step_us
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
        if not live and not mine:  # or whose contract launches its kernel under its own name
            live = {p: c for p, c in in_tree.items() if c == family}
        note = ""
        # the log's points at the site's rows, or at its requests for an op keyed by them (MLA: batch)
        here = [pt for pt in points or () if pt[1] == rows or (requests and pt[1] == requests)]
        contracts = set(live.values()) or {o.split(":", 1)[-1] for o in who(known.get(family), serving)[1]}
        at_rows = [pt for pt in here if pt[0] in contracts]
        if at_rows and not any(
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
        if note:
            role, ops = "coverage", tuple(sorted(contracts))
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
            role, ops = who(known.get(family), serving)
            mine = mine if role in ("provider", "plugin") else ()
            if role == "new op" and served and (where := route_code(tree or Path.cwd(), family, code)):
                # route code's own kernel: no schema, no census; a monokernel's only if the run served it
                role, ops = ("plugin?" if "monokernels" in where else "plugin"), (where,)
            if role == "new op" and _UPSTREAM_WHOLE.search(family):
                # a framework's own whole-layer kernel (vLLM's dsv41_mono), named by no AKLR code: coverage.md's
                # class, not a fusion to write
                role, ops = "framework whole-layer", ()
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
                note
                or (
                    f"runs at {us:.1f} us, under its floor of {floor:.1f}: "
                    + (
                        "its experts_hit is too high (a capture of the first layers only?), or "
                        if spec and "experts" in spec
                        else ""
                    )
                    + f"the floor's fixed parts ({FIXED_US} us a "
                    f"launch, {SPREAD_US} us of spread) overstate this kernel; its bytes alone take "
                    f"{floor - FIXED_US - (SPREAD_US if floor - FIXED_US > SPREAD_US + 2 else 0):.1f} us"
                    if floor and us < floor
                    else ""
                ),
            )
        )
    out = _same_call_stages(out, known)
    out.sort(key=lambda g: (g.gap is None, -(g.gap if g.gap is not None else g.share)))
    return out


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
    lines = [
        f"kernel sites against their floors at {rows} rows, as shares of the {step_us / 1e3:.2f} ms step "
        f"(a floor is the catalogue's, or the book's where marked b; within {DONE}x of it there is nothing to take):",
        "   gap    adj   share  alone  x/step  us/call  floor  attained  who: ops                        site (before > kernel > after)",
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
        if g.alone < 0.5:
            done += " (mostly beside another stream: off the critical path)"
        owner = f"{g.who}: {', '.join(g.ops)}" if g.ops else g.who
        lines.append(
            f"{gap} {100 * g.share:6.2f}% {100 * g.alone:5.0f}% {g.per_step:6.1f} {g.us:8.1f} {floor} {att}  "
            f"{owner[:32]:32s} {g.site}{done}"
        )
        name = g.raw or (raw or {}).get(g.family, "")
        if raw is not None and name and name != g.family:
            lines.append(f"{'':>40}  {g.family} here is {name[:160]}")
        if g.note:
            lines.append(f"{'':>40}  ({g.note})")
    unfloored = [g for g in found if g.floor_us is None and g.share >= 0.01]
    if unfloored:
        lines.append(
            f"{len(unfloored)} sites of 1% of the step or more have no floor in the catalogue "
            "(add one to its `floors` table)"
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
            g.who == "coverage"
            and g.gap is not None
            and g.gap >= least
            and any(o.startswith("aiter:") for o in g.ops)
        ):
            lines.append(
                f"# coverage at {rows} rows: {g.site}: {100 * g.gap:.2f}% of the step; {', '.join(g.ops)} serve no file "
                "here: list a committed kernel there (coverage), or give KernelForge a schema with these rows"
            )
    for g in vague:
        lines.append(
            f"# {g.site}: {100 * g.gap:.2f}% of the step, but its family runs in {len(g.schemas)} schemas of "
            "several shapes: name its shape (`scenario`) in its floor to list it"
        )
    return "\n".join(lines)
