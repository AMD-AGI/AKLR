"""python3 -m fuse_kernel skeleton new | check | handoff: a hand-written start for a forge loop, for a structure item
`fuse_kernel triage` found (a loop tunes what its start does; it does not restructure it).

    skeleton new --start KDIR|SCHEMA.json --item ID --triage triage.json --out SK
        SK: a copy of the starting kernel's directory (or a committed schema's kernel.sources), SKELETON.md (the
        structure item and its evidence, the invariants, the hand-offs, the acceptance, an empty table of what is left
        to forge) and skeleton.json (the item, the criteria, the launch target). The skeleton is the smallest correct
        kernel with the structure changed: right within the contract's bounds, at most its launches, a timeline stamp at
        every stage boundary, the structure changed; it may be slower than the start.

    skeleton check SK --against START_STAGES [--report SK_STAGES] [--acc VALIDATE_OUT] [--launches N|FILE]
                      [--max-launches M] [--item-stage NAME]
    skeleton check SK --acc VALIDATE_OUT --launches N|FILE --max-launches M --timing START_OUT --timing SK_OUT
        Reads, measures nothing: the item before (the start's stages) and after (the skeleton's, `stages --kernel
        SK`), the other stages' dur90 against the start's (stages' --against), every stage's stamp (stages' points),
        validate's verdict (its --out directory's report.json, or a forge driver's output: its allclose line), the
        launches a call (a number, or a forge driver's output: its `launches:` lines, one call captured in a graph
        and its kernel nodes counted, as FORGE_MAX_LAUNCHES counts them). -> ready or not ready, and what is missing;
        SK/check.json. --item-stage names the item's stage where the skeleton's adapter calls it otherwise.
        Without --against (a single op: no timeline, no stages) the checks are the accuracy, the launches and the
        timing: validate bench's times of the start and the skeleton (two --out directories, or one run of both
        files) or opcheck --json records (the incumbent and --kernel's candidate), the skeleton's time over the
        start's at each workload. Slower than the start is allowed and said; with a triage item (skeleton.json)
        whose structure is not a launch count, the item's workloads must be faster: where the op's row axis counts
        requests (batch, n_requests), those at the item's level's requests (c8: batch 8); where it counts rows, those
        at the item's rows a call (triage --rows FAMILY:cN=R gives a site's own: a draft's 7 a request). None timed
        there is said, never the nearest. skeleton.json is not needed there: --max-launches gives the target.
        opcheck's records of several candidates: the skeleton the one named c:<its directory> (or --candidate), the
        rest copies of the start's sources (or --start-copy's): a workload counts it faster only than the start and
        every copy, by more than the copies' readings differ from the start's (the noise); no copy, the noise unknown.
        --stress (opcheck --stress's --json records or printed output), in either form: where SKELETON.md's
        Hand-offs lists a workgroup waiting for another's work, needed: the largest rows (--stress-rows, else the
        largest --timing row) stressed with at least 200 eager calls a row in one process, every row PASS and none
        wrong, the run ended STRESS_OK (a hang or a timeout leaves no end). Every opcheck record read (--acc,
        --launches, --timing, --stress) must come from this harness's opcheck (the digest each run writes first):
        records of another opcheck judged by other rules are not ready.

    skeleton handoff SK --triage triage.json --report SK_STAGES --out before_loop.sh [--max-launches N]
        A forge tag's before_loop.sh (forge/container.sh runs it once, before the first loop): a direction appended
        to the brief, program.md, in three parts: what the start already holds (SKELETON.md's changes, the forge
        rounds kept), what was measured and ruled out (triage's side branches, the forge directions reverted under
        the noise), and what is left by measured us (the skeleton's own stages triaged again: tune items and the
        structure items not done, SKELETON.md's table). Then the forge settings and the launcher's command line,
        printed, not run.

    skeleton handoff SK --triage triage.json --out before_loop.sh [--timing ... --acc ... --launches ...]
        A single op's skeleton (no --report: no stages), from its triage (an op's, or one written by hand),
        SKELETON.md and skeleton.json, and skeleton check's single-op result (SK/check.json, or --timing, --acc and
        --launches read again). What is ruled out: the forge directions reverted under the noise, the op's sites at
        their floor or off the path (--sites: a pattern on the triage's families that are the op's, by default the
        item's family). What is left: each timed workload, the farthest from its floor first (triage's x floor at
        the workload's own served level, matched as check matches it, times the skeleton's time over the start's),
        with its time against the start's and the baseline's; a workload no level matches is said; then
        SKELETON.md's table. FORGE_MAX_LAUNCHES is the skeleton's own count; a maker of
        serving's inputs is hinted where --served-maker, the triage's hits, --hits or --routes give one.
"""

from __future__ import annotations

import datetime
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

from . import forge_log, triage

FORMAT = "fuse-kernel-skeleton/1"
DRIVER = Path(__file__).resolve().parents[1] / "forge_task" / "assets" / "aklr_forge_driver.py"
LAUNCH_LINE = re.compile(r"^launches: (\S+) (\d+) \(at most \d+\)", re.MULTILINE)
# opcheck --stress's printed verdict a row and contender, and its last line
STRESS_LINE = re.compile(r"^(\w+)=(-?\d+) stress (\S+): (.+?) \((\d+) eager, .*?; (\d+) wrong;", re.MULTILINE)
STRESS_END = re.compile(r"^(STRESS_OK|STRESS_(?:FAILED|UNSURE)\b.*)$", re.MULTILINE)
# techniques.md, Stress: 200 calls alternating two inputs in one process
MIN_STRESS_CALLS = 200
LAUNCH_OVER = re.compile(r"(\S+) launches (\d+) kernels a call")
ALLCLOSE = re.compile(r"^allclose: (True|False)$", re.MULTILINE)
CHANGED = "What the skeleton changed"
INVARIANTS = "Invariants"
HANDOFFS = "Hand-offs"
LEFT = "Left to forge"


# ---------------------------------------------------------------- shared


def find_item(doc: dict, wanted: str) -> dict:
    """A triage item by its id, its rank in the table (1 the largest), or a part of its id only it has."""
    items = doc["items"]
    if wanted.isdigit() and 1 <= int(wanted) <= len(items):
        return items[int(wanted) - 1]
    exact = [i for i in items if i["id"] == wanted]
    if exact:
        return exact[0]
    part = [i for i in items if wanted.lower() in i["id"].lower()]
    if len(part) == 1:
        return part[0]
    if not part:
        raise SystemExit(
            f"--item {wanted}: no triage item has it (ids: {', '.join(i['id'] for i in items[:8])}, ...)"
        )
    raise SystemExit(f"--item {wanted}: {len(part)} items have it: {', '.join(i['id'] for i in part[:8])}")


def load_skeleton(directory: Path) -> dict:
    path = Path(directory) / "skeleton.json"
    if not path.is_file():
        raise SystemExit(f"{directory}: no skeleton.json (fuse_kernel skeleton new writes it)")
    return json.loads(path.read_text())


def section(markdown: str, title: str) -> list[str]:
    """The lines under a '## title' heading, to the next heading; HTML comments left out."""
    text = re.sub(r"<!--.*?-->", "", markdown, flags=re.DOTALL)
    out, inside = [], False
    for line in text.splitlines():
        if line.startswith("## "):
            inside = line[3:].strip().lower() == title.lower()
            continue
        if inside:
            out.append(line)
    return out


def bullets(lines: list[str]) -> list[str]:
    """The list items of a section, each with the lines it wraps onto (a line that starts no item and is not blank
    continues the one before it): a SKELETON.md line wrapped at 120 columns is one item, not its first line."""
    items: list[str] = []
    for line in lines:
        text = line.strip()
        if text.startswith(("- ", "* ")):
            items.append(text[2:].strip())
        elif text and items and not text.startswith(("#", "|")):
            items[-1] = f"{items[-1]} {text}".strip()
    return [item for item in items if item]


def table_rows(lines: list[str]) -> list[list[str]]:
    rows = [
        [c.strip() for c in line.strip().strip("|").split("|")]
        for line in lines
        if line.strip().startswith("|")
    ]
    return [r for r in rows[2:] if any(r)]  # past the header and its rule


def _match(items: list[dict], item: dict) -> dict | None:
    return next((i for i in items if (i["case"], i["stage"]) == (item["case"], item["stage"])), None)


# ---------------------------------------------------------------- new


SKELETON_MD = """# Skeleton: {stage} ({case}, {launch})

A hand-written start for forge: the smallest correct kernel with one structural change, not a fast one. Copied
from `{start}`; the item from `{triage}`.

## The structural change

- item: `{id}`, {us:.1f} us, {kind}
- what to change: {advice}
- evidence:
{evidence}

## What the skeleton changed

<!-- One line a change, as the loop should read it ("the push without the tag word: one drain and a flag pair a
task"). `fuse_kernel skeleton handoff` copies these lines into the brief as what the start already holds. -->

## Invariants

- The op's contract: its inputs, outputs and accuracy bounds (within the bounds, not bit-identical).
- The timeline build writes a stamp at every stage boundary the adapter reads, the new ones too.
- At most {launches} launch{es} a call.
<!-- Add the kernel's own: a buffer another launch reads, a flag protocol, the served build's options. -->

## Hand-offs

<!-- Empty when no workgroup waits for another's work. Otherwise a line each (techniques.md, Rules; skeleton check
then wants --stress):
- deadlock: the form that keeps every wait finite and why it holds here: persistent (a grid no larger than the
  workgroups resident at once: a workgroup's VGPRs and LDS, the workgroups a CU holds from them, times the CUs;
  a CU-limited stream or another stream's kernel breaks it), ordered (the producers' workgroup ids first, or tasks
  taken from an atomic counter in producer-first order), or a bounded wait with a take-over (the waiter does or
  claims the work it waited for);
- each sync point: the data's stores and their cache bits (sc0 sc1), the acknowledgement before the announcement
  (s_waitcnt vmcnt(0), then a barrier for the workgroup's other waves), the flag's store and the launch tag that
  validates it (no zeroing launch), the reader's loads and their bits (sc1), and why that is enough across
  gfx950's per-XCD L2s. -->

## Acceptance: the skeleton's minimum (`fuse_kernel skeleton check`)

- [ ] accuracy: validate's audit and bench pass every workload, within the contract's bounds
- [ ] launches: at most {launches} a call (counted as FORGE_MAX_LAUNCHES counts them: one call captured in a graph)
- [ ] stamps: every stage of the adapter is stamped in the skeleton's stages run, new boundaries included
- [ ] the item moved: the skeleton's stages against the start's (`stages --report <its run> --against <the start's>`)
- [ ] stress: where Hand-offs lists any, at the largest rows, full concurrency, many calls in one process
  (`opcheck --stress 200`: graph replays, CU-limited streams, two streams, scratch prefilled; ends STRESS_OK): no
  hang, no timeout, nothing wrong (techniques.md, Stress)
- slower than the start is allowed: the loop tunes it

## Left to forge

<!-- What the skeleton leaves slow on purpose, a row each; handoff puts them first in what is left. -->

| item | us | what |
|---|---|---|
"""


# A single op's (a triage of its sites, "mode": "op"): no timeline, judged by its time against the start's
SKELETON_OP_MD = """# Skeleton: {stage} ({case}, {rows} rows)

A hand-written start for forge: the smallest correct kernel with one structural change, not a fast one. Copied
from `{start}`; the item from `{triage}`.

## The structural change

- item: `{id}`, {us:.0f} us a step, {kind}
- what to change: {advice}
- evidence:
{evidence}

## What the skeleton changed

<!-- One line a change, as the loop should read it ("each request's keys split over 16 workgroups a head").
`fuse_kernel skeleton handoff` copies these lines into the brief as what the start already holds. -->

## Invariants

- The op's contract: its inputs, outputs and accuracy bounds (within the bounds, not bit-identical).
- {launch_line}
<!-- Add the kernel's own: a buffer another launch reads, a flag protocol, the served build's options. -->

## Hand-offs

<!-- Empty when no workgroup waits for another's work. Otherwise a line each (techniques.md, Rules; skeleton check
then wants --stress):
- deadlock: the form that keeps every wait finite and why it holds here: persistent (a grid no larger than the
  workgroups resident at once: a workgroup's VGPRs and LDS, the workgroups a CU holds from them, times the CUs;
  a CU-limited stream or another stream's kernel breaks it), ordered (the producers' workgroup ids first, or tasks
  taken from an atomic counter in producer-first order), or a bounded wait with a take-over (the waiter does or
  claims the work it waited for);
- each sync point: the data's stores and their cache bits (sc0 sc1), the acknowledgement before the announcement
  (s_waitcnt vmcnt(0), then a barrier for the workgroup's other waves), the flag's store and the launch tag that
  validates it (no zeroing launch), the reader's loads and their bits (sc1), and why that is enough across
  gfx950's per-XCD L2s. -->

## Acceptance: the skeleton's minimum (`fuse_kernel skeleton check`, no --against)

- [ ] accuracy: validate's audit and bench pass every workload, within the contract's bounds
- [ ] launches: {launch_check} (counted as FORGE_MAX_LAUNCHES counts them: one call captured in a graph)
- [ ] timing: the item's workloads ({case}: {rows} rows a call; an op timed by requests, the level's requests)
  faster than the start (`--timing`: validate's bench of both, or opcheck --json with the start the incumbent and
  the skeleton --kernel)
- [ ] stress: where Hand-offs lists any, at the largest rows, full concurrency, many calls in one process
  (`opcheck --stress 200`: graph replays, CU-limited streams, two streams, scratch prefilled; ends STRESS_OK): no
  hang, no timeout, nothing wrong (techniques.md, Stress)
- slower than the start elsewhere is allowed: the loop tunes it

## Left to forge

<!-- What the skeleton leaves slow on purpose, a row each; handoff puts them after the workloads. -->

| item | us | what |
|---|---|---|
"""


def _start_sources(start: Path) -> dict[str, str] | None:
    """None for a kernel's directory (kernel.py and its siblings, copied as they are); a committed schema file's
    kernel sources {path: text} (sweep.sources_of's reading); ValueError for anything else."""
    if start.is_dir():
        if not (start / "kernel.py").is_file():
            raise ValueError(
                f"--start {start}: no kernel.py (a kernel's directory: kernel.py and its siblings)"
            )
        return None
    if start.is_file() and start.suffix == ".json":
        from .sweep import sources_of

        try:
            files = sources_of(start, None)
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"--start {start}: not a schema with kernel.sources ({error})") from error
        if "kernel.py" not in files:
            raise ValueError(
                f"--start {start}: its kernel.sources hold no kernel.py ({', '.join(files) or 'none'})"
            )
        return files
    raise ValueError(
        f"--start {start}: neither a kernel's directory (kernel.py and its siblings) nor a schema's .json file"
    )


def new(args) -> int:
    tri_path = Path(args.triage)
    doc = json.loads(tri_path.read_text())
    item = find_item(doc, args.item)
    if item["kind"] == "side":
        print(f"{item['id']} is a side branch: {item['advice']}", file=sys.stderr)
        return 1
    start, out = Path(args.start), Path(args.out)
    try:
        files = _start_sources(start)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    if out.exists() and any(out.iterdir()):
        print(f"--out {out}: not empty", file=sys.stderr)
        return 1
    if args.max_launches:
        launches = args.max_launches
    elif (
        item["stage"] == "launches"
        or item.get("boundary")
        or any(r["reason"] in ("launches", "boundary") for r in item.get("reasons", []))
    ):  # the launches folded (a boundary item, priced or not: the op's launches into one), the triage's target
        launches = doc["criteria"]["max_launches"]["value"]
    elif doc.get("mode") == "op":  # an op's site: the start's own count, its op's (census), no launch added
        launches = (item.get("row") or {}).get("launches")
    else:  # the structure is elsewhere: no launch added
        launches = len((doc.get("cases") or {}).get(item["case"], {}).get("launches") or []) or None
    meta = {
        "format": FORMAT,
        "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "start": str(start),
        "start_kind": "directory" if files is None else "schema",
        "triage": str(tri_path),
        "item": item,
        "max_launches": launches,
        "start_round": args.start_round,
        "criteria": doc["criteria"],
    }
    evidence = "\n".join(f"  - {e}" for e in item["evidence"])
    if doc.get("mode") == "op":
        text = SKELETON_OP_MD.format(
            id=item["id"],
            stage=item["stage"],
            case=item["case"],
            rows=item.get("rows"),
            us=item["us"],
            kind=item["kind"],
            advice=item["advice"],
            start=start,
            triage=tri_path,
            evidence=evidence,
            launch_line=f"At most {launches} launch{'' if launches == 1 else 'es'} a call."
            if launches
            else "No more launches a call than the start's.",
            launch_check=f"at most {launches} a call" if launches else "no more a call than the start's",
        )
    else:
        text = SKELETON_MD.format(
            id=item["id"],
            stage=item["stage"],
            case=item["case"],
            launch=item["launch"],
            us=item["us"],
            kind=item["kind"],
            advice=item["advice"],
            start=start,
            triage=tri_path,
            evidence=evidence,
            launches=launches if launches is not None else "the start's",
            es="" if launches == 1 else "es",
        )
    if files is None:
        shutil.copytree(start, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    else:  # a committed schema: its kernel's sources, as sweep reads them
        for name, source in files.items():
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            (out / name).write_text(source)
    (out / "skeleton.json").write_text(json.dumps(meta, indent=1) + "\n")
    (out / "SKELETON.md").write_text(text)
    print(
        f"skeleton for {item['id']} ({item['kind']}, {item['us']:.1f} us) in {out}: SKELETON.md, skeleton.json"
    )
    print("next:")
    print(f"  write the change in {out} (the smallest correct one); its changes into SKELETON.md")
    if doc.get("mode") == "op":
        print(
            "  validate: python -m aklr validate --validators audit,bench --out <dir> <its schema files> (and the "
            "start's), or opcheck --schema <the start's file> --kernel " + str(out) + " --json <file>"
        )
        print(
            f"  python3 -m fuse_kernel skeleton check {out} --acc <dir> --launches <N, a driver's output or opcheck's> "
            "--max-launches <N> --timing <the start's run> --timing <its run>"
        )
        print(f"  python3 -m fuse_kernel skeleton handoff {out} --triage {tri_path} --out <before_loop.sh>")
        return 0
    print(
        f"  stages on the GPUs: torchrun ... -m fuse_kernel stages --model KEY --kernel {out} --out <its run>"
    )
    print("  validate: python -m aklr validate --validators audit,bench --out <dir> <its schema files>")
    print(
        f"  python3 -m fuse_kernel skeleton check {out} --against <the start's stages> --report <its run> "
        "--acc <dir> --launches <N or a driver's output>"
    )
    return 0


# ---------------------------------------------------------------- check


def _driver():
    spec = importlib.util.spec_from_file_location("fuse_kernel_skeleton_driver", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _opcheck_records(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        if not line.lstrip().startswith("{"):
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict):
            out.append(r)
    return out


def _skeletons(records: list[dict], kernel_dir: Path | None, candidate: str = "", copies=()) -> str | None:
    """The skeleton's contender among opcheck records' candidates (_pick); None where there is none."""
    from . import opcheck

    names = {str(r["contender"]) for r in records if opcheck._candidate(str(r.get("contender", "")))}
    if not names:
        return None
    return _pick(names, kernel_dir or Path(""), candidate, copies)[0]


def _who(name: str) -> str:
    return "the candidate" if name == "candidate" else name


def _opcheck_rights(text: str, kernel_dir: Path | None = None, candidate: str = "", copies=()) -> tuple:
    """opcheck --json's records of the skeleton's candidate (_pick: the only candidate, or the one named after the
    skeleton's directory, not a copy of the start): (its name, [(the workload, its `right`)], the last record of each
    workload). ValueError where several candidates do not tell which is the skeleton."""
    records = _opcheck_records(text)
    mine = _skeletons(records, kernel_dir, candidate, copies)
    found: dict[str, str] = {}
    for r in records:
        if mine is not None and r.get("contender") == mine and "right" in r:
            found[f"{r.get('axis', 'row')}={r.get('row')}"] = str(r["right"])
    return mine, list(found.items())


def accuracy(
    given: str, kernel_dir: Path | None = None, candidate: str = "", copies=()
) -> tuple[bool | None, str]:
    """(passed, why) of validate's --out directory (its report.json, read as the forge driver reads it: the audit,
    then the findings that mean an output cannot be trusted, then a workload validate checked nothing on), of
    opcheck --json's records (the skeleton's candidate's `right` at each workload, of several the one _pick tells)
    or of a forge driver's output (its allclose line)."""
    path = Path(given)
    if path.is_dir():
        path = path / "report.json"
    if not path.is_file():
        return None, f"{given}: no report.json there"
    text = path.read_text(errors="replace")
    try:
        report = json.loads(text)
    except json.JSONDecodeError:
        try:
            name, verdicts = _opcheck_rights(text, kernel_dir, candidate, copies)
        except ValueError as error:
            return None, f"{given}: {error}"
        if verdicts:  # opcheck --json's records: the skeleton's candidate right at every workload it ran
            wrong = [w for w, right in verdicts if right != "yes"]
            if wrong:
                return False, f"opcheck: {_who(name)} is not right at {', '.join(wrong[:4])}"
            return True, f"opcheck: {_who(name)} right at {len(verdicts)} workloads, by the contract's check"
        m = ALLCLOSE.search(text)
        if m is None:
            return (
                None,
                f"{given}: neither validate's report.json nor a driver's output with an allclose line",
            )
        bad = [line for line in text.splitlines() if line.startswith("aklr_findings:")]
        return m[1] == "True", "the driver's allclose: " + m[1] + (f" ({'; '.join(bad[:3])})" if bad else "")
    driver = _driver()
    if (why := driver._unaudited(report)) is not None:
        return False, why
    wrong, unchecked = [], 0
    for v in report.get("validators", []):
        for f in (*v.get("findings", []), *v.get("demotions", [])):
            if f.get("code") in driver.INCORRECT_CODES:
                wrong.append(f"{f['code']}" + (f" at {f['workload']}" if f.get("workload") else ""))
        for record in v.get("records", []) if v.get("name") == "bench" else []:
            unchecked += record.get("verdict") in driver.UNCHECKED_CODES
    if wrong:
        return False, "validate: " + ", ".join(sorted(set(wrong))[:6])
    if unchecked:
        return False, f"validate checked nothing on {unchecked} workload(s) (platform fault or no baseline)"
    return True, "validate: audit passed, no wrong output on any workload"


def launches(
    given: str, kernel_dir: Path | None = None, candidate: str = "", copies=()
) -> tuple[int | None, str]:
    """The launches a call: a number, the most a forge driver's output counted over its workloads, or the most
    opcheck --json records counted for the skeleton's candidate (of several, the one _pick tells, not a copy of the
    start)."""
    if given.isdigit():
        return int(given), "given"
    path = Path(given)
    if not path.is_file():
        return None, f"{given}: neither a number nor a file"
    text = path.read_text(errors="replace")
    if text.lstrip().startswith("{"):
        from . import opcheck

        records = [r for r in _opcheck_records(text) if not opcheck.unmeasured(r)]
        try:
            mine = _skeletons(records, kernel_dir, candidate, copies)
        except ValueError as error:
            return None, f"{given}: {error}"
        counted = [
            int(r["launches"])
            for r in records
            if mine is not None and r.get("contender") == mine and isinstance(r.get("launches"), int)
        ]
        if counted:
            return max(counted), f"opcheck's count of {_who(mine)}, the most over {len(counted)} row(s)"
    counts = [int(n) for _, n in LAUNCH_LINE.findall(text)] + [int(n) for _, n in LAUNCH_OVER.findall(text)]
    if not counts:
        return None, f"{given}: no `launches:` line (the driver counts them under --max-launches)"
    return max(counts), f"the driver's count, the most over {len(counts)} line(s)"


def _rows(table: dict) -> list:
    from . import stages

    rows = []
    for r in table["rows"]:
        row = stages.Row(r["stage"], r.get("end_point", ""), int(r.get("bytes", 0)), False)
        row.start, row.end, row.first, row.median = (
            r.get("start_us"),
            r.get("end_us"),
            r.get("first_us"),
            r.get("median_us"),
        )
        row.p90, row.start90 = r.get("p90_us"), r.get("start90_us")
        rows.append(row)
    return rows


def against(after: dict, before: dict) -> dict:
    """stages' --against of two reports: each stage's dur and dur90 on both sides, matched by name."""
    from . import stages

    def entries(docs):
        out = []
        for name, doc in docs.items():
            tables = {launch: (_rows(table), []) for launch, table in doc["tables"].items()}
            out.append((name, doc.get("model"), doc.get("case"), {}, tables))
        return out

    return stages.against(entries(after), entries(before))


def unstamped(docs: dict, given: str) -> list[str]:
    """The stages the run has no stamp for (none of its CTAs wrote the stage's point), and, for a run's directory,
    the points past the record its kernel writes (stages' points_fit)."""
    missing = [
        f"{case} {launch} {r['stage']}"
        for case, d in docs.items()
        for launch, t in d["tables"].items()
        for r in t["rows"]
        if r.get("end_us") is None
    ]
    path = Path(given)
    if path.is_dir() and any(path.glob("*.npz")):
        import numpy as np

        from . import stages

        for case_json in sorted(path.glob("*.json")):
            doc = json.loads(case_json.read_text())
            npz = case_json.with_suffix(".npz")
            if "case" not in doc or not npz.is_file():
                continue
            try:
                adapter = stages.load_adapter(doc.get("model") or "")
            except stages.NoAdapter as error:
                missing.append(f"{case_json.stem}: its points not checked ({error})")
                continue
            data = np.load(npz)
            stamps = {k[len("stamps_") :]: data[k] for k in data.files if k.startswith("stamps_")}
            if why := stages.points_fit(adapter.points(doc["case"]), stamps):
                missing.append(f"{case_json.stem}: {why}")
    return missing


def hand_offs(sk_dir: Path) -> list[str]:
    """SKELETON.md's Hand-offs, a line each: what one workgroup waits for of another's (empty: none)."""
    md = Path(sk_dir) / "SKELETON.md"
    return bullets(section(md.read_text(), HANDOFFS)) if md.is_file() else []


def read_stress(given: list[str]) -> dict:
    """opcheck --stress's verdicts: its --json records (a record a row and contender, then the run's end) or its
    printed output (a line a row and contender, then STRESS_OK or STRESS_FAILED), one file or several. -> {"rows":
    {row: [{"contender", "verdict", "wrong", "eager"}]}, "end": the end line or None}; the candidates' rows (--kernel's
    directories) where there are any, else every contender's."""
    from . import opcheck

    found, end = [], None
    for g in given:
        text = Path(g).read_text(errors="replace")
        for line in text.splitlines():
            if not line.lstrip().startswith("{"):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(r, dict) or "stress" not in r:
                continue
            if r.get("summary"):
                end = r["stress"]
            elif r.get("row") is not None:
                eager = (r.get("calls") or {}).get("eager")
                found.append((r["row"], str(r.get("contender", "")), r["stress"], r.get("wrong", 0), eager))
        for _, row, name, verdict, eager, wrong in STRESS_LINE.findall(text):
            found.append((int(row), name, verdict, int(wrong), int(eager)))
        ends = STRESS_END.findall(text)
        end = ends[-1].strip() if ends else end
    mine = [f for f in found if opcheck._candidate(f[1])] or found
    rows: dict[int, list[dict]] = {}
    for row, name, verdict, wrong, eager in mine:
        rows.setdefault(int(row), []).append(
            {"contender": name, "verdict": verdict, "wrong": wrong, "eager": eager}
        )
    return {"rows": rows, "end": end}


STRESS_BANNER = re.compile(r"^stress: opcheck ([0-9a-f]{12})$", re.MULTILINE)
OPCHECK_KEYS = ("opcheck_begun", "contender", "stress")


def opcheck_digests(given: str) -> set[str | None] | None:
    """The digests of the opchecks that wrote a file (opcheck.source_digest: each run's first record, a stress run's
    end and its printed banner), None in the set for a run that wrote none (an opcheck older than the digest); None
    for a file that is not opcheck's (validate's directory, a forge driver's output, a number)."""
    path = Path(given)
    if not path.is_file():
        return None
    text = path.read_text(errors="replace")
    records = []
    for line in text.splitlines():
        if line.lstrip().startswith("{"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict) and any(k in r for k in OPCHECK_KEYS):
                records.append(r)
    printed = STRESS_LINE.search(text) or STRESS_END.search(text)
    if not records and not printed:
        return None
    found: set[str | None] = set()
    marked = [r for r in records if "opcheck_begun" in r or r.get("summary")]
    found |= {r.get("opcheck") for r in marked}
    if records and not marked:  # records with no first record: an opcheck that wrote none
        found.add(None)
    if printed:
        banners = STRESS_BANNER.findall(text)
        found |= set(banners) if banners else {None}
    return found


def _check_opcheck(args, mark, result) -> None:
    """The opcheck that wrote each opcheck input (--acc, --launches, --timing, --stress) is this harness's: an older
    one judged by other rules (MiniMax-M3.1's MoE fold: a control build that waits for nothing passed an opcheck
    without the worst-slice gate at 64 rows on its whole output's 1.8 dB margin; this harness's read its worst slice
    at 4.93 dB against a 10 dB bound). No item where no input is opcheck's."""
    from . import opcheck

    mine = opcheck.source_digest()
    given = [args.acc, args.launches, *(args.timing or []), *(getattr(args, "stress", None) or [])]
    read = {g: opcheck_digests(g) for g in given if g}
    read = {g: d for g, d in read.items() if d is not None}
    if not read:
        return
    result["opcheck"] = {"this": mine, "inputs": {g: sorted(d, key=str) for g, d in read.items()}}
    other = {g: d for g, d in read.items() if d != {mine}}
    if not other:
        mark("opcheck", True, f"every opcheck record given was written by this harness's opcheck ({mine})")
        return
    each = "; ".join(
        f"{g}: " + ", ".join("no digest" if x is None else f"digest {x}" for x in sorted(d, key=str))
        for g, d in other.items()
    )
    mark(
        "opcheck",
        False,
        f"these records come from another opcheck ({each}); this skill's is {mine}: rerun them with this tree's "
        "opcheck (harness/scripts/fuse_kernel/opcheck.py)",
    )


def _check_stress(args, sk_dir: Path, mark, result, say) -> None:
    """The synchronization's stress (techniques.md, Stress): where SKELETON.md lists a hand-off, a stress at the
    largest rows, many calls in one process, that ended STRESS_OK with every row passing and none wrong."""
    listed = hand_offs(sk_dir)
    given = getattr(args, "stress", None) or []
    if not given:
        if listed:
            mark(
                "stress",
                None,
                f"none given, and SKELETON.md's Hand-offs lists {len(listed)}: opcheck --stress {MIN_STRESS_CALLS} "
                "--schema <the start's file> --kernel <the skeleton> --rows <the largest> --json <file> (keep its "
                "printed output too), then --stress <file>",
            )
        else:
            say.append("   info    stress: none given (SKELETON.md lists no hand-off)")
        return
    try:
        run = read_stress(given)
    except OSError as error:
        mark("stress", None, f"--stress: {error}")
        return
    by_hand = [int(r) for r in str(getattr(args, "stress_rows", "") or "").split(",") if r.strip()]
    timed = [r["row"] for r in (result.get("timing") or {}).get("rows") or [] if r.get("row") is not None]
    largest = max(by_hand or timed or [None], key=lambda r: -1 if r is None else r)
    result["stress"] = {
        "files": given,
        "rows": sorted(run["rows"]),
        "largest_row": largest,
        "end": run["end"],
    }
    if largest is None:
        mark(
            "stress",
            None,
            "the largest rows are not known: --stress-rows R (or --timing, whose workloads it reads), not guessed",
        )
        return
    problems = []
    if largest not in run["rows"]:
        stressed = ", ".join(map(str, sorted(run["rows"]))) or "none"
        problems.append(f"{largest} rows, the largest, not stressed (stressed: {stressed})")
    for row, verdicts in sorted(run["rows"].items()):
        for v in verdicts:
            if not str(v["verdict"]).startswith("PASS"):
                problems.append(f"{row} rows {v['contender']}: {v['verdict']}")
            if v["wrong"]:
                problems.append(f"{row} rows {v['contender']}: {v['wrong']} wrong")
            if v["eager"] is None:
                problems.append(
                    f"{row} rows: the calls made not recorded (opcheck's records or printed output)"
                )
            elif v["eager"] < MIN_STRESS_CALLS:
                problems.append(
                    f"{row} rows: {v['eager']} eager calls, under {MIN_STRESS_CALLS} in one process"
                )
    if run["end"] is None:
        why = (
            "no STRESS_OK: the run did not end (a hang or a timeout leaves its rows and no end), or its end was not "
            "given"
        )
        mark("stress", None if not problems else False, "; ".join([why] + problems))
        return
    if not run["end"].startswith("STRESS_OK"):
        problems.insert(0, f"the run ended {run['end']}")
    if problems:
        mark("stress", False, "; ".join(problems[:6]))
        return
    calls = min(v["eager"] for vs in run["rows"].values() for v in vs)
    mark(
        "stress",
        True,
        f"{len(run['rows'])} rows stressed, the largest {largest}, at least {calls} eager calls each in one process "
        f"(graph replays, CU-limited streams, two streams), every row PASS, 0 wrong; STRESS_OK",
    )


def check(args) -> int:
    sk_dir = Path(args.skeleton)
    sk = load_skeleton(sk_dir) if args.against or (sk_dir / "skeleton.json").is_file() else None
    if sk is None and not sk_dir.is_dir():
        print(f"{sk_dir}: no such directory", file=sys.stderr)
        return 1
    item = sk["item"] if sk else None
    crit = triage.Criteria.from_json(sk["criteria"]) if sk else triage.Criteria()
    target = args.max_launches or (sk or {}).get("max_launches")
    mode = "stages" if args.against else "op"
    result: dict = {
        "skeleton": str(sk_dir),
        "item": item["id"] if item else None,
        "mode": mode,
        "checks": {},
        "missing": [],
        "warnings": [],
    }
    say = []

    def mark(name, ok, text):
        result["checks"][name] = {"ok": ok, "detail": text}
        say.append(f"   {'ok     ' if ok else ('MISSING' if ok is None else 'FAIL   ')} {name}: {text}")
        if not ok:
            result["missing"].append(f"{name}: {text}")

    if args.against:
        if _check_stages(args, item, crit, mark, result, say):
            return 1
    accuracy_launches(args, target, mark, result, sk_dir)
    if not args.against:
        _check_timing(args, sk_dir, item, mark, result, say)
    _check_stress(args, sk_dir, mark, result, say)
    _check_opcheck(args, mark, result)
    ready = not result["missing"]
    result["ready"] = ready
    label = item["id"] if item else "no triage item: skeleton.json absent"
    how = "against the start's stages" if args.against else "one op: accuracy, launches, timing"
    print(f"== skeleton check {sk_dir} ({label}; {how})")
    print("\n".join(say))
    print("ready" if ready else "not ready: " + "; ".join(result["missing"]))
    (sk_dir / "check.json").write_text(json.dumps(result, indent=1) + "\n")
    return 0 if ready else 1


def _check_stages(args, item, crit, mark, result, say) -> int | None:
    """The item before and after, the stages against the start's, the stamps; 1 where a report cannot be read."""
    # the item moved, the other stages, the stamps
    try:
        before_docs = triage.load_report(args.against)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    if not args.report:
        mark("item moved", None, "no stages run of the skeleton (--report)")
        mark("stamps", None, "no stages run of the skeleton (--report)")
    else:
        try:
            after_docs = triage.load_report(args.report)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
        before = _match(triage.classify(before_docs, crit), item) or item
        now = item | {"stage": args.item_stage} if args.item_stage else item
        after = _match(triage.classify(after_docs, crit), now)
        named = {
            r["stage"] for t in after_docs.get(item["case"], {}).get("tables", {}).values() for r in t["rows"]
        }
        if item["stage"] == "launches":
            n_after = len([k for k in after_docs.get(item["case"], {}).get("tables", {})])
            moved = n_after <= crit.max_launches
            mark(
                "item moved",
                moved,
                f"{item['case']}: {before['row'].get('launches')} launches, now {n_after}",
            )
        elif item["case"] not in after_docs:
            mark("item moved", False, f"the skeleton's run has no case {item['case']}")
        elif now["stage"] not in named:
            mark(
                "item moved",
                None,
                f"the skeleton's run has no stage {now['stage']!r} at {item['case']}: its adapter names the stages "
                "otherwise (--item-stage NAME: the item's stage there)",
            )
        else:
            now_us = after["us"] if after is not None else 0.0
            now_kind = after["kind"] if after is not None else "gone"
            moved = after is None or now_kind != "structure" or now_us <= before["us"] - crit.min_us
            mark(
                "item moved",
                moved,
                f"{item['id']}: {before['us']:.1f} us {before['kind']} at the start, now {now_us:.1f} us {now_kind}"
                + ("" if after is None else f" ({_reasons(after)})"),
            )
        diff = against(after_docs, before_docs)
        worse = []
        for case, launches_ in diff.items():
            for launch, d in launches_.items():
                if d.get("d_end_us") is not None:
                    result.setdefault("ends", {})[f"{case} {launch}"] = {
                        "us": d["end_us"],
                        "start_us": d["against_end_us"],
                        "d_us": d["d_end_us"],
                    }
                for s in d["stages"]:
                    dd = s.get("d_dur90_us") if s.get("d_dur90_us") is not None else s.get("d_dur_us")
                    if dd is not None and dd >= crit.min_us and s["stage"] != item["stage"]:
                        worse.append(f"{case} {launch} {s['stage']} +{dd:.1f} us")
        result["worse"] = worse
        for key, e in (result.get("ends") or {}).items():
            say.append(
                f"   info    {key}: ends {e['us']:.1f} us, the start {e['start_us']:.1f} ({e['d_us']:+.1f})"
            )
        if worse:
            result["warnings"].append(
                "stages worse than the start's (dur90, allowed; left to forge): " + "; ".join(worse)
            )
            say.append("   note    worse than the start (allowed, left to forge): " + "; ".join(worse[:6]))
        gaps = unstamped(after_docs, args.report)
        mark("stamps", not gaps, "every stage stamped" if not gaps else "no stamp: " + "; ".join(gaps[:6]))
    return None


def accuracy_launches(args, target, mark, result, sk_dir: Path | None = None) -> None:
    named = (sk_dir, getattr(args, "candidate", ""), getattr(args, "start_copy", None) or ())
    if args.acc:
        ok, why = accuracy(args.acc, *named)
        mark("accuracy", ok, why)
    else:
        mark("accuracy", None, "no validate result (--acc: validate's --out directory, or a driver's output)")
    # launches
    if args.launches:
        n, how = launches(args.launches, *named)
        result["launches"] = n
        if n is None:
            mark("launches", None, how)
        elif target is None:
            mark("launches", None, f"{n} a call ({how}); no target (--max-launches)")
        else:
            mark("launches", n <= target, f"{n} a call ({how}), at most {target}")
    else:
        mark("launches", None, "no count (--launches N, or a forge driver's output with its launches: lines)")


# ---------------------------------------------------------------- an op's timing (no stages)


def _validate_report(path: Path) -> tuple[dict, Path] | None:
    """A validate --out directory's report.json (or the file), and the directory; None for anything else."""
    path = path / "report.json" if path.is_dir() else path
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return (doc, path.parent) if isinstance(doc, dict) and "validators" in doc else None


REQUEST_AXES = ("batch", "n_requests")  # a row axis that counts a call's requests, not its rows


def _row_axis(axes) -> str | None:
    """The workload's row axis: of triage's row axes the first it has."""
    from .triage_op import ROW_AXES

    axes = dict(axes)
    return next((a for a in ROW_AXES if a in axes and str(axes[a]).lstrip("-").isdigit()), None)


def _row(axes) -> int | None:
    axis = _row_axis(axes)
    return int(dict(axes)[axis]) if axis else None


def _label(r: dict) -> str:
    """A timed workload by its row axis: "56 rows", or "batch 8" where the axis counts requests."""
    axis = _row_axis(r["axes"])
    return f"{axis} {r['row']}" if axis in REQUEST_AXES else f"{r['row']} rows"


def _level(item: dict) -> int | None:
    """The requests of the served level a triage item is at (its case c<N>); None for another case (a census
    workload r<R>, one written by hand)."""
    m = re.fullmatch(r"c(\d+)", str(item.get("case", "")))
    return int(m[1]) if m else None


def _at_item(r: dict, item: dict) -> bool:
    """Whether the timed workload r is where the triage item is. A level's item (case c<N>, its rows a call: the
    level's, or the site's own by triage --rows FAMILY:cN=R, a trace or its floor): an op whose row axis counts
    requests (batch, n_requests) at N, one whose axis counts rows at the item's rows. Another item (a census
    workload, one written by hand) holds rows of the op's own axis: at those. Exact, never the nearest: a draft's
    rows are 7 a request, so batch 8 is c8's 56 rows, not the level whose rows are nearest 8."""
    axis = _row_axis(r["axes"])
    if axis is None or r["row"] is None:
        return False
    level = _level(item)
    if level is not None and axis in REQUEST_AXES:
        return r["row"] == level
    return _rows_of_item(item) == r["row"]


def _unmatched(r: dict | None, items: list[dict], rows: list[dict]) -> str:
    """Why a workload (or, r None, the one item in `items`) has no counterpart: what each side holds, unguessed."""
    levels = ", ".join(
        f"{i['case']} ({_rows_of_item(i)} rows a call)" if _rows_of_item(i) is not None else i["case"]
        for i in sorted(items, key=lambda i: (_level(i) or 0, _rows_of_item(i) or 0))
    )
    timed = ", ".join(_label(x) for x in rows if x["row"] is not None) or "no workload with a row axis"
    hint = (
        "an op whose row axis counts requests (batch, n_requests) is matched to the level of as many requests, "
        "one whose axis counts rows to the item's rows a call (triage --rows FAMILY:cN=R gives a site's own)"
    )
    if r is None:
        return f"no workload timed at {levels}: timed {timed}; {hint}"
    return f"{_label(r)}: no item of the triage there ({levels or 'none measured'}); {hint}"


def _by_schema(report: dict) -> dict[str, dict]:
    """{schema_path: {(its point, axes): (its kernel's us, the baseline's us or None)}} of a validate run's bench
    records: the median of each side's timed trials. The point is the directory the schema file sits in, the same
    for the start's file and the skeleton's."""
    import statistics

    bench = next((v for v in report.get("validators", []) if v.get("name") == "bench"), {})
    out: dict[str, dict] = {}
    for r in bench.get("records", []):
        comparison = r.get("comparison") or {}
        if not comparison.get("candidate_ms"):
            continue
        us = 1e3 * statistics.median(comparison["candidate_ms"])
        base = (
            1e3 * statistics.median(comparison["opponent_ms"])
            if r.get("versus") == "baseline" and comparison.get("opponent_ms")
            else None
        )
        axes = tuple(sorted(((r.get("workload") or {}).get("axes") or {}).items()))
        out.setdefault(r.get("schema_path", ""), {})[(Path(r.get("schema_path", "")).parent.name, axes)] = (
            us,
            base,
        )
    return out


def _sources_match(schema_file: Path, kernel_dir: Path) -> bool:
    try:
        sources = json.loads(schema_file.read_text()).get("kernel", {}).get("sources") or []
    except (OSError, json.JSONDecodeError):
        return False
    return bool(sources) and all(
        (kernel_dir / s["path"]).is_file() and (kernel_dir / s["path"]).read_text() == s["content"]
        for s in sources
    )


def _pick(names, kernel_dir: Path, candidate: str = "", copies=()) -> tuple[str, list[str]]:
    """(the skeleton's contender, the start's copies) among opcheck's candidates (--kernel's directories): the one
    --candidate names, else the only one, else the one named after the skeleton's directory (c:<its name>); the
    rest, or the ones --start-copy names, copies of the start's sources timed beside it for the noise between two
    readings of one code. ValueError where that does not tell them."""
    from . import opcheck

    cands = sorted(n for n in names if opcheck._candidate(n))
    if not cands:
        raise ValueError("no candidate among the records (opcheck --kernel <the skeleton>)")
    if candidate:
        if candidate not in cands:
            raise ValueError(
                f"--candidate {candidate}: not among the records' candidates ({', '.join(cands)})"
            )
        mine = candidate
    elif len(cands) == 1:
        mine = cands[0]
    else:
        wanted = f"c:{kernel_dir.name}"
        named = [c for c in cands if c == wanted] or [c for c in cands if c.lower() == wanted.lower()]
        if len(named) != 1:
            raise ValueError(
                f"{len(cands)} candidates ({', '.join(cands)}), none named after the skeleton's directory ({wanted}): "
                "name the skeleton's (--candidate NAME) and the start's copies (--start-copy NAME)"
            )
        mine = named[0]
    rest = [c for c in cands if c != mine]
    if not copies:
        return mine, rest
    unknown = [c for c in copies if c not in rest]
    if unknown:
        raise ValueError(
            f"--start-copy {', '.join(unknown)}: not among the records' other candidates ({', '.join(rest)})"
        )
    neither = [c for c in rest if c not in copies]
    if neither:
        raise ValueError(
            f"candidates neither the skeleton ({mine}) nor a start copy ({', '.join(copies)}): {', '.join(neither)}: "
            "time them apart, or name them (--start-copy)"
        )
    return mine, list(copies)


def _opcheck_sides(path: Path, kernel_dir: Path | None = None, candidate: str = "", copies=()):
    """opcheck --json records (opcheck.settle): the incumbent's times the start's, the skeleton's candidate's (_pick)
    the skeleton's, the baseline's beside them, and the start's copies' {name: {key: us}} (validate us: opcheck's
    record holds the mean of its --repeat readings, not each). None for records with no contender's time."""
    from . import opcheck

    lines = []
    for x in path.read_text(errors="replace").splitlines():
        if x.strip().startswith("{"):
            try:
                lines.append(json.loads(x))
            except json.JSONDecodeError:
                return None
    records = [
        r
        for r in opcheck.settle(lines)
        if "contender" in r and not opcheck.unmeasured(r) and r.get("validate_us") == r.get("validate_us")
    ]
    if not records:
        return None
    mine_name, copy_names = _pick(
        {r["contender"] for r in records}, kernel_dir or path.parent, candidate, copies
    )
    start, mine, base, copied = {}, {}, {}, {n: {} for n in copy_names}
    for r in records:
        axes = tuple(sorted((r.get("axes") or {r.get("axis") or "row": r["row"]}).items()))
        key = (r.get("scenario", ""), axes)
        if r["contender"] == "baseline":
            base[key] = r["validate_us"]
        elif r["contender"] == mine_name:
            mine[key] = r["validate_us"]
        elif r["contender"] in copied:
            copied[r["contender"]][key] = r["validate_us"]
        elif not opcheck._candidate(r["contender"]):
            start[key] = r["validate_us"]
    return (
        {k: (v, base.get(k)) for k, v in start.items()},
        {k: (v, base.get(k)) for k, v in mine.items()},
        copied,
        mine_name,
    )


def timing(given: list[str], kernel_dir: Path, candidate: str = "", copies=()) -> tuple[list[dict], str]:
    """Each workload's time, the start's and the skeleton's (us, the baseline's where it was timed beside them),
    and where they came from: two validate --out directories (the start's, then the skeleton's), one holding both
    files (the skeleton's the one whose schemas/ copy holds the skeleton directory's sources), one holding the
    skeleton's file alone (its schemas/ copy the skeleton directory's sources) with the baseline timed beside it (a
    new op: the start is the framework's own call), or
    opcheck --json records (the incumbent the start, --kernel's directory the skeleton). ValueError otherwise."""
    if len(given) == 2:
        sides = []
        for g in given:
            found = _validate_report(Path(g))
            if found is None:
                raise ValueError(
                    f"--timing {g}: not a validate --out directory (no report.json with validators)"
                )
            by = _by_schema(found[0])
            if len(by) != 1:
                raise ValueError(f"--timing {g}: {len(by)} schema files timed; one each when two are given")
            sides.append(next(iter(by.values())))
        start, mine = sides
        source = f"validate, {given[0]} the start's, {given[1]} the skeleton's"
    elif len(given) == 1:
        path = Path(given[0])
        found = _validate_report(path)
        if found is not None:
            doc, root = found
            by = _by_schema(doc)
            only = next(iter(by.values())) if len(by) == 1 else None
            mine_alone = only and _sources_match(root / "schemas" / next(iter(by)), kernel_dir)
            if mine_alone and all(base is not None for _, base in only.values()):
                # a new op: no start file, the start is the framework's own call, its baseline timed beside it
                rows = _rows_of({k: (base, base) for k, (_, base) in only.items()}, only)
                return (
                    rows,
                    f"validate, {given[0]}: a new op's skeleton against the framework's own call (its baseline)",
                )
            if len(by) != 2:
                raise ValueError(
                    f"--timing {given[0]}: {len(by)} schema files timed; a run of both (the start's and the "
                    "skeleton's), or --timing START --timing SKELETON"
                )
            ours = [s for s in by if _sources_match(root / "schemas" / s, kernel_dir)]
            if len(ours) != 1:
                raise ValueError(
                    f"--timing {given[0]}: no schemas/ copy there holds {kernel_dir}'s sources alone, so neither "
                    "file is known as the skeleton's: give --timing START --timing SKELETON"
                )
            mine = by[ours[0]]
            start = next(v for s, v in by.items() if s != ours[0])
            source = f"validate, {given[0]} with both files (the skeleton's by its sources)"
        elif path.is_file() and (sides := _opcheck_sides(path, kernel_dir, candidate, copies)) is not None:
            start, mine, copied, name = sides
            rows = _rows_of(start, mine, copied)
            if not rows:
                raise ValueError(f"--timing {', '.join(given)}: no workload timed on both sides")
            also = f"; the start's copies {', '.join(copied)}" if copied else ""
            return (
                rows,
                f"opcheck, {given[0]} (the incumbent the start, {name} the skeleton{also}; validate us)",
            )
        else:
            raise ValueError(f"--timing {given[0]}: neither validate's --out nor opcheck --json records")
    else:
        raise ValueError("--timing takes one source, or two (the start's, then the skeleton's)")
    rows = _rows_of(start, mine)
    if not rows:
        raise ValueError(f"--timing {', '.join(given)}: no workload timed on both sides")
    return rows, source


def _rows_of(start: dict, mine: dict, copied: dict | None = None) -> list[dict]:
    """A row a workload timed on both sides: the start's, the skeleton's and the baseline's us; with copies of the
    start timed beside them, each copy's, the noise (the farthest copy's |copy / start - 1|), the skeleton over each
    copy, its margin (its least gain over the start and the copies) and whether it is faster than every one."""
    rows = []
    for key in sorted(set(start) & set(mine), key=lambda k: (k[0], _row(k[1]) or 0, k[1])):
        (s, base), (k, _) = start[key], mine[key]
        row = {
            "point": key[0],
            "axes": dict(key[1]),
            "axis": _row_axis(key[1]),
            "row": _row(key[1]),
            "start_us": s,
            "skeleton_us": k,
            "baseline_us": base,
            "ratio": k / s if s else None,
        }
        copies = {n: us[key] for n, us in (copied or {}).items() if key in us}
        if copies and s:
            starts = [s, *copies.values()]
            row |= {
                "copies": copies,
                "noise": max(abs(c / s - 1) for c in copies.values()),
                "ratio_copies": {n: k / c for n, c in copies.items()},
                "margin": min(1 - k / x for x in starts),
                "faster_than_both": all(k < x for x in starts),
            }
        rows.append(row)
    return rows


def _check_timing(args, sk_dir: Path, item, mark, result, say) -> None:
    """The skeleton's time against the start's at each workload: slower is allowed and said; with a triage item
    whose structure is not a launch count, the item's workloads must be faster: those where the item is
    (_at_item: its level's requests, or its rows a call), exactly; none timed there is said, not the nearest."""
    import math

    if not args.timing:
        mark(
            "timing",
            None,
            "no timing (--timing: validate's --out of the start and the skeleton, or opcheck --json)",
        )
        return
    try:
        rows, source = timing(
            args.timing, sk_dir, getattr(args, "candidate", ""), getattr(args, "start_copy", None) or ()
        )
    except ValueError as error:
        mark("timing", None, str(error))
        return
    result["timing"] = {"source": source, "rows": rows}
    copied = any(r.get("copies") for r in rows)
    if not copied:
        why = (
            "no start copy among the contenders: the noise between two readings of one code is unknown (opcheck "
            "--kernel <the skeleton>,<a copy of the start's sources>, Williams' order, --repeat)"
        )
        result["warnings"].append(why)
        say.append(f"   note    {why}")
    ratios = [r["ratio"] for r in rows if r["ratio"]]
    mean = math.exp(sum(math.log(x) for x in ratios) / len(ratios)) if ratios else float("nan")
    for r in rows:
        base = f", the baseline {r['baseline_us']:.1f}" if r["baseline_us"] else ""
        copies = "".join(
            f", the start's copy {n} {c:.1f} ({r['ratio_copies'][n]:.3f}x)"
            for n, c in (r.get("copies") or {}).items()
        )
        spread = f"; the starts {100 * r['noise']:.2f}% apart" if r.get("copies") else ""
        say.append(
            f"   info    {r['point'][:40]} {_label(r)}: the skeleton {r['skeleton_us']:.1f} us, the start "
            f"{r['start_us']:.1f}{base} ({r['ratio']:.3f}x){copies}{spread}"
        )
    slower = [r for r in rows if r["ratio"] and r["ratio"] > 1]
    if slower:
        text = ", ".join(f"{_label(r)} {r['ratio']:.3f}x" for r in slower)
        result["warnings"].append(f"slower than the start (allowed: forge tunes the skeleton): {text}")
        say.append(f"   note    slower than the start at {text} (allowed: forge tunes the skeleton)")
    mark(
        "timing",
        True,
        f"{len(rows)} workloads, the skeleton at {mean:.2f}x the start's time (geomean; {source})",
    )
    if not item:
        return
    top = max(item.get("reasons") or [{"reason": item.get("kind"), "us": 0}], key=lambda r: r.get("us", 0))
    if top["reason"] == "launches" or item.get("stage") == "launches":
        return  # its structure is the launch count, which the launches check judges
    mine = [r for r in rows if r["ratio"] and _at_item(r, item)]
    if not mine:
        mark("item moved", None, f"{item['id']}: {_unmatched(None, [item], rows)}")
        return
    where = f"{item['case']}, {item['rows']} rows a call" if item.get("rows") is not None else item["case"]
    if all(r.get("copies") for r in mine):
        # faster than the start and every copy of it, by more than two readings of the start differ
        faster = all(r["faster_than_both"] and r["margin"] > r["noise"] for r in mine)
        text = "; ".join(
            f"{r['skeleton_us']:.1f} us against the start's {r['start_us']:.1f} and its copy's "
            + ", ".join(f"{c:.1f}" for c in r["copies"].values())
            + f": {100 * r['margin']:+.2f}% against both, the starts {100 * r['noise']:.2f}% apart"
            for r in mine
        )
        mark(
            "item moved",
            faster,
            f"{item['id']} at {_label(mine[0])} ({where}): {text}"
            + (
                ""
                if faster
                else ": not faster than both starts by more than they differ, where its structure was to change"
            ),
        )
        return
    faster = all(r["ratio"] < 1 for r in mine)
    text = ", ".join(f"{r['ratio']:.3f}x" for r in mine)
    mark(
        "item moved",
        faster,
        f"{item['id']} at {_label(mine[0])} ({where}): the skeleton's time over the start's {text}"
        + ("" if faster else ": not faster where its structure was to change")
        + " (no start copy: the noise unknown)",
    )


def _reasons(item: dict) -> str:
    return (
        ", ".join(f"{r['reason']} {r['us']:.1f}" for r in sorted(item["reasons"], key=lambda r: -r["us"]))
        or item["kind"]
    )


# ---------------------------------------------------------------- handoff


def _layer_kinds(docs: dict) -> list[str]:
    """The case names' layer kinds (stages names a case <layer>_r<rows>)."""
    return sorted({name.rsplit("_r", 1)[0] for name in docs if "_r" in name})


def _served_maker(args, docs: dict) -> tuple[str | None, str]:
    if args.served_maker:
        return args.served_maker, "given"
    if args.regime:
        calls = Path(args.regime).with_suffix(".calls")
        if calls.is_dir():
            return (
                "harness/scripts/forge_task/calls_maker.py:make",
                f"a served capture beside the regime ({calls.name}/)",
            )
    from . import stages

    for doc in docs.values():
        try:
            adapter = stages.load_adapter(doc.get("model") or "")
        except Exception:  # noqa: BLE001 -- a report without its adapter: nothing to suggest
            continue
        if getattr(adapter, "SERVED_MAKER", None):
            return adapter.SERVED_MAKER, "the model's adapter (SERVED_MAKER)"
        if getattr(adapter, "EXPERTS", None):
            return None, (
                "a routed op scores on its contract's routing unless the op's maker of serving's inputs is given: "
                "FORGE_SERVED_MAKER=<package.module:function> where it has one"
            )
    return None, ""


def _group(items: list[dict]) -> list[tuple[str, str, list[dict]]]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for i in items:
        groups.setdefault((i["launch"], i["stage"]), []).append(i)
    ordered = sorted(groups.items(), key=lambda kv: -max(i["us"] for i in kv[1]))
    return [(launch, stage, sorted(its, key=lambda i: -i["us"])) for (launch, stage), its in ordered]


# What the loop reads for an item left: the triage's advice is a person's ("write the skeleton by hand").
LOOP_ADVICE = {
    "launches": "the time from one launch's last stamp to the next launch's start; folding them is one change, "
    "measured alone",
    "forge": "earlier rounds on it measured under the noise: take it only with a timeline that shows the stage move",
    "boundary": "the time between the stages, folded into one launch: the later stage's weight loads issued before "
    "its wait, the wait per block and short; measured alone against the start",
}


def _advice(item: dict) -> str:
    top = max(item["reasons"], key=lambda r: r["us"])["reason"] if item["reasons"] else item["kind"]
    text = LOOP_ADVICE.get(top, item["advice"])
    return text[0].upper() + text[1:]


def _noise(tri: dict) -> float:
    return ((tri.get("criteria") or {}).get("noise_pct") or {}).get("value", 0.21)


def _held(sk: dict, md: str, tri: dict, item: dict | None) -> tuple[list[str], list[str], list[dict]]:
    """The brief's first part, what the start holds (SKELETON.md's changes, the forge rounds kept up to the start's
    round, the invariants to keep); the notes for the person; the rounds kept after the start was taken."""
    lines, notes = ["The starting kernel already holds these; do not redo them, tune them:"], []
    changed = bullets(section(md, CHANGED))
    if changed:
        lines += [f"- {c}" for c in changed]
    elif item:
        where = item["case"] + (f", {item['launch']}" if item.get("launch") not in (None, "-") else "")
        lines.append(f"- the structural change of {item['stage']} ({where}): {item['advice']}")
        notes.append(
            f"SKELETON.md lists no change under '{CHANGED}': the brief names the item's advice instead"
        )
    else:
        lines.append("- the skeleton's structural change (SKELETON.md names none: write it there)")
        notes.append(f"SKELETON.md lists no change under '{CHANGED}', and there is no triage item to name")
    kept = tri.get("done") or []
    held = (sk or {}).get("start_round")
    if kept and held is None:
        notes.append(
            "the forge run kept round(s) "
            + ", ".join(str(d["round"]) for d in kept)
            + ": left out of the brief, "
            "as the start's round is not known (skeleton new --start-round N: the start is that run's best after N)"
        )
    for d in kept:
        if held is not None and d["round"] <= held:
            lines.append(f"- {d['direction']} (forge round {d['round']}, {d['gain_pct']:+.2f}%)")
    keep = bullets(section(md, INVARIANTS))
    if keep:
        lines += ["", "Keep:"] + [f"- {k}" for k in keep]
    protocol = bullets(section(md, HANDOFFS))
    if protocol:
        lines += [
            "",
            "Keep the hand-offs' protocol (how no wait is forever, each sync point's bits): a change to it is a new "
            "skeleton, not a tune, and needs the stress again:",
        ] + [f"- {k}" for k in protocol]
    return lines, notes, [d for d in kept if held is not None and d["round"] > held]


def _forge_excluded(tri: dict, item: dict | None) -> list[str]:
    """The forge directions reverted under the noise, a line each."""
    lines = []
    for e in tri.get("excluded") or []:
        gains = " and ".join(f"{g:+.2f}%" for g in e["gains_pct"])
        floor = max(e["floor_pct"]) if e["floor_pct"] else _noise(tri)
        ests = [x for x in e["estimates_pct"] if x]
        argued = f"; argued {ests[0][0]:g}-{ests[0][1]:g}%" if ests else ""
        rounds = ", ".join(map(str, e["rounds"]))
        mine = (
            f"; the skeleton now holds {item['stage']}'s structure"
            if item and item["stage"] in e["stages"]
            else ""
        )
        aimed = f" (aimed at {', '.join(e['stages'])})" if e["stages"] else ""
        lines.append(
            f"- **{e['direction']}**{aimed}: round{'s' if len(e['rounds']) > 1 else ''} {rounds}, {gains} against a "
            f"{floor:g}% noise floor{argued}{mine}."
        )
    return lines


def _later(kept_after: list[dict], n: int) -> list[str]:
    out = []
    for d in kept_after:
        n += 1
        out.append(
            f"{n}. **{d['direction']}**: kept by forge round {d['round']} ({d['gain_pct']:+.2f}%) after the start "
            "was taken; not in it: take it again."
        )
    return out


def _left_table(md: str) -> list[str]:
    out = []
    for n, row in enumerate(table_rows(section(md, LEFT)), 1):
        us = f": {row[1]} us" if len(row) > 1 and row[1] else ""
        what = f". {row[2]}" if len(row) > 2 and row[2] else ""
        out.append(f"{n}. **{row[0]}**{us}{what}")
    return out


def brief(sk: dict, md: str, tri: dict, items: list[dict], top: int) -> tuple[str, list[str]]:
    """The markdown handoff appends to the brief, and what the person should know (printed, not in the brief)."""
    item = sk["item"]
    lines = [
        "",
        "## Direction for this campaign (a hand-written skeleton is the starting kernel; measured, not argued)",
        "",
    ]
    held, notes, later = _held(sk, md, tri, item)
    lines += held
    lines += [
        "",
        "Measured and ruled out (a full round each, or the per-CTA timeline; do not spend a lane on them):",
    ]
    lines += _forge_excluded(tri, item)
    sides = {(i["launch"], i["stage"], i["case"]): i for i in tri["items"] + items if i["kind"] == "side"}
    for launch, stage, its in _group(list(sides.values())):
        each = "; ".join(
            f"{i['case']} {_side_ctas(i)}, {i['us']:.1f} us past the 90th percentile" for i in its
        )
        lines.append(
            f"- **{stage}** ({launch}): a side branch ({each}): those CTAs end after the next stage's "
            "90th-percentile CTA, so the chain does not wait on them. Do not chase it."
        )
    lines += [
        "",
        "What is left, by measured microseconds (the skeleton's per-CTA timeline, `fuse_kernel stages`):",
    ]
    table = _left_table(md)
    lines += table
    n = len(table)
    for launch, stage, its in _group([i for i in items if i["kind"] != "side"])[: max(0, top - n)]:
        n += 1
        each = ", ".join(f"{i['case']} {i['us']:.1f} us {i['kind']}" for i in its[:4])
        own = (
            " (the skeleton's item: its structure is in; what is left of it)"
            if stage == item["stage"]
            else ""
        )
        lines.append(f"{n}. **{stage}** ({launch}){own}: {each}; {_reasons(its[0])}. {_advice(its[0])}.")
    lines += _later(later, n)
    n += len(later)
    if n == 0:
        lines.append("- nothing over the criteria: tune the whole as the loop sees fit")
    return "\n".join(lines) + "\n", notes


def _side_ctas(item: dict) -> str:
    text = next((e for e in item["evidence"] if e.startswith("side branch: ")), "")
    m = re.match(r"side branch: (CTAs? .+?) end at ", text)
    return m[1] if m else "its late CTAs"


def _write_script(path: str, text: str) -> Path:
    script = (
        "#!/bin/bash\n"
        "# fuse_kernel skeleton handoff: the direction for a loop that starts from a hand-written skeleton, appended\n"
        "# to the brief before the first loop (forge/container.sh runs this once and commits the change). Read and\n"
        "# edit it, then put it at $FORGE_SHARED/<tag>/before_loop.sh before the tag's start.\n"
        "cat >> \"$RUN/workspace/program.md\" << 'MD'\n" + text + "MD\n"
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(script)
    out.chmod(0o755)
    return out


def _launcher(args, out: Path, sk_dir: Path, env: list[str]) -> None:
    tag = args.tag or "<tag>"
    env_text = " ".join(e for e in env if e)
    print("the before_loop.sh, then the launcher (not run):")
    print(f"  cp {out} $FORGE_SHARED/{tag}/before_loop.sh")
    print(
        f"  {env_text + ' ' if env_text else ''}bash harness/scripts/fuse_kernel/forge/launcher.sh {tag} "
        f"{args.gpu or '<gpu>'} {args.regime or '<regime.json>'} start --kernel {sk_dir} --max-hours <H>"
    )


def handoff(args) -> int:
    if not args.report:
        return handoff_op(args)
    sk_dir = Path(args.skeleton)
    sk = load_skeleton(sk_dir)
    tri = json.loads(Path(args.triage).read_text())
    md_path = sk_dir / "SKELETON.md"
    md = md_path.read_text() if md_path.is_file() else ""
    try:
        docs = triage.load_report(args.report)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    crit = triage.Criteria.from_json(tri["criteria"])
    noise = tri["criteria"]["noise_pct"]["value"]
    trials = [forge_log.Trial.from_json(t) for t in ((tri.get("forge") or {}).get("trials") or [])]
    pins = {int(k): v for k, v in (tri.get("round_stage") or {}).items()}
    for t in trials:
        if t.stages is not None and t.round not in pins:
            pins[t.round] = "^(" + "|".join(re.escape(s) for s in t.stages) + ")$" if t.stages else "(?!)"
    items = triage.classify(docs, crit, trials, noise, tri.get("xrank"), tri.get("link_bound"), pins)
    text, notes = brief(sk, md, tri, items, args.top)
    out = _write_script(args.out, text)
    check = sk_dir / "check.json"
    counted = json.loads(check.read_text()).get("launches") if check.is_file() else None
    cap = args.max_launches or counted or sk.get("max_launches")
    why = (
        "given"
        if args.max_launches
        else "the skeleton's own count (skeleton check): the loop adds no launch"
        if counted
        else "the skeleton's target (skeleton.json)"
    )
    print(f"wrote {out}")
    for note in notes:
        print(f"note: {note}")
    print("forge settings for the skeleton (printed, not set):")
    if cap:
        print(f"  FORGE_MAX_LAUNCHES={cap}   ({why}; a candidate over it is not correct)")
    kinds = _layer_kinds(docs)
    if args.family:
        print(f"  FORGE_FAMILY={args.family}   (given)")
    elif len(kinds) > 1:
        print(
            f"  FORGE_FAMILY=<the other kinds' regimes>   (the report holds {len(kinds)} layer kinds, {', '.join(kinds)}: "
            "a regime each, one the tag's, the rest here)"
        )
    else:
        print(
            "  FORGE_FAMILY: not needed   (one shape: the cases differ in their rows, the regime's workloads)"
        )
    maker, note = _served_maker(args, docs)
    if maker:
        print(f"  FORGE_SERVED_MAKER={maker}   ({note})")
    elif note:
        print(f"  FORGE_SERVED_MAKER: {note}")
    env = [
        f"FORGE_MAX_LAUNCHES={cap}" if cap else "",
        f"FORGE_FAMILY={args.family}" if args.family else "",
        f"FORGE_SERVED_MAKER={maker}" if maker else "",
    ]
    _launcher(args, out, sk_dir, env)
    return 0


# ---------------------------------------------------------------- handoff of a single op (no stages)


def _op_sites(tri: dict, item: dict | None, pattern: str) -> list[dict]:
    """The triage's items of the op the skeleton is: the families --sites matches, else the item's family, else
    every item (a triage written by hand for the op)."""
    items = tri.get("items") or []
    if pattern:
        return [i for i in items if re.search(pattern, i.get("stage", ""))]
    if item:
        return [i for i in items if i.get("stage") == item.get("stage")]
    return items


def _rows_of_item(i: dict) -> int | None:
    if i.get("rows") is not None:
        return int(i["rows"])
    m = re.search(r"r(\d+)$", str(i.get("case", "")))
    return int(m[1]) if m else None


def brief_op(sk: dict | None, md: str, tri: dict, sites: list[dict], rows: list[dict], top: int):
    """The markdown for a single op's skeleton: what the start holds; what was ruled out (the forge rounds reverted
    under the noise, the op's sites at their floor or off the path); what is left by workload, the farthest from
    its floor first (the skeleton's time over the start's and the baseline's there, and triage's floor gap at the
    workload's own level, _at_item; a workload no level matches is said, in the brief and the notes), then
    SKELETON.md's table. -> (text, notes)."""
    item = (sk or {}).get("item")
    lines = [
        "",
        "## Direction for this campaign (a hand-written skeleton of one op is the starting kernel; measured, not "
        "argued)",
        "",
    ]
    held, notes, later = _held(sk or {}, md, tri, item)
    lines += held
    lines += ["", "Measured and ruled out (do not spend a lane on them):"]
    first = len(lines)
    lines += _forge_excluded(tri, item)
    for kind, why in (
        ("floor", "at its floor there: nothing left to take"),
        ("not on path", "its op is not on the decode path there: the route comes first, not this loop"),
    ):
        groups: dict[str, list[dict]] = {}
        for i in sites:
            if i.get("kind") == kind:
                groups.setdefault(i["stage"], []).append(i)
        for stage, its in groups.items():
            its = sorted(its, key=lambda i: (_rows_of_item(i) or 0, i["case"]))
            each = ", ".join(
                f"{i['case']}"
                + (
                    f" {i['row']['x_floor']:.2f}x its floor"
                    if kind == "floor" and (i.get("row") or {}).get("x_floor")
                    else ""
                )
                for i in its
            )
            lines.append(f"- **{stage}** ({each}): {why}.")
    if len(lines) == first:
        lines.append(
            "- nothing yet: no forge round reverted under the noise, no site of the op at its floor or off the path"
        )
    lines += [
        "",
        "What is left, by workload, the farthest from its floor first (the skeleton's time against the start's and "
        "the baseline's, `skeleton check --timing`; the floor from `fuse_kernel triage`, at the workload's own served "
        "level: as many requests where the op's row axis counts requests, its rows a call where it counts rows):",
    ]
    measured = [i for i in sites if (i.get("row") or {}).get("x_floor")]
    entries = []
    for r in rows:
        own = [i for i in measured if _at_item(r, i)]
        near = max(own, key=lambda i: i.get("us", 0)) if own else None
        if near is None:
            notes.append(f"what is left: {_unmatched(r, measured, rows)}")
        x_now = near["row"]["x_floor"] * r["ratio"] if near and r["ratio"] else None
        entries.append((x_now, r, near))
    entries.sort(
        key=lambda e: (
            e[0] is None,
            -(e[0] or 0),
            -((e[1]["skeleton_us"] / e[1]["baseline_us"]) if e[1]["baseline_us"] else 0),
        )
    )
    n = 0
    for x_now, r, near in entries[:top]:
        n += 1
        axes = ", ".join(f"{k}={v}" for k, v in r["axes"].items())
        base = (
            f", {r['skeleton_us'] / r['baseline_us']:.2f}x the baseline ({r['baseline_us']:.1f})"
            if r["baseline_us"]
            else ""
        )
        text = f"{n}. **{axes}**: the skeleton {r['skeleton_us']:.1f} us, {r['ratio']:.2f}x the start ({r['start_us']:.1f}){base}"
        if near:
            nr = near["row"]
            served = (
                f"{near['case']}: {r['row']} requests, {_rows_of_item(near)} rows a call"
                if _row_axis(r["axes"]) in REQUEST_AXES
                else f"{near['case']}, {_rows_of_item(near)} rows"
            )
            ceil = (
                f" at {100 * nr['ceiling_share']:.1f}% of the ceiling"
                if nr.get("ceiling_share") is not None
                else ""
            )
            text += f"; in serving ({served}) the start ran {nr['x_floor']:.1f}x its floor of {nr['floor_us']:.1f} us{ceil}"
            text += f": about {x_now:.1f}x it now" if x_now is not None else ""
        elif measured:
            text += "; no level of the triage is this workload's (not matched to the nearest: see the notes)"
        lines.append(text + ".")
    table = _left_table(md)
    if table:
        lines += ["", "Left to forge by the skeleton's author:"] + table
    lines += _later(later, n + len(table))
    if not entries:
        notes.append(
            "no timing: give --timing (or run skeleton check --timing first, which keeps it in check.json)"
        )
        if not table and not later:
            lines.append("- no workload timed (skeleton check --timing): tune the whole as the loop sees fit")
    return "\n".join(lines) + "\n", notes


def handoff_op(args) -> int:
    """handoff with no stages report: a single op's skeleton, from its triage, SKELETON.md and skeleton.json, and
    skeleton check's single-op result (check.json, or --timing and --acc read again)."""
    sk_dir = Path(args.skeleton)
    if not sk_dir.is_dir():
        print(f"{sk_dir}: no such directory", file=sys.stderr)
        return 1
    sk = load_skeleton(sk_dir) if (sk_dir / "skeleton.json").is_file() else None
    tri = json.loads(Path(args.triage).read_text())
    md_path = sk_dir / "SKELETON.md"
    md = md_path.read_text() if md_path.is_file() else ""
    done = json.loads((sk_dir / "check.json").read_text()) if (sk_dir / "check.json").is_file() else {}
    notes = []
    if args.timing:
        try:
            rows, _ = timing(args.timing, sk_dir, args.candidate, args.start_copy or ())
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
    else:
        rows = (done.get("timing") or {}).get("rows") or []
    if args.acc:
        ok, why = accuracy(args.acc, sk_dir, args.candidate, args.start_copy or ())
        if not ok:
            notes.append(f"accuracy: {why}: the skeleton is not ready for a loop")
    elif done and not done.get("ready"):
        notes.append("skeleton check said not ready: " + "; ".join(done.get("missing") or []))
    item = (sk or {}).get("item")
    sites = _op_sites(tri, item, args.sites)
    text, more = brief_op(sk, md, tri, sites, rows, args.top)
    out = _write_script(args.out, text)
    print(f"wrote {out}")
    for note in notes + more:
        print(f"note: {note}")
    counted = done.get("launches")
    if args.launches:
        counted, _ = launches(args.launches, sk_dir, args.candidate, args.start_copy or ())
    cap = args.max_launches or counted or (sk or {}).get("max_launches")
    why = (
        "given"
        if args.max_launches
        else "the skeleton's own count: the loop adds no launch"
        if counted
        else "the skeleton's target (skeleton.json)"
    )
    print("forge settings for the skeleton (printed, not set):")
    if cap:
        print(f"  FORGE_MAX_LAUNCHES={cap}   ({why}; a candidate over it is not correct)")
    else:
        print(
            "  FORGE_MAX_LAUNCHES: unknown (skeleton check --launches, or --launches here): give the skeleton's count"
        )
    if args.family:
        print(f"  FORGE_FAMILY={args.family}   (given)")
    else:
        print(
            "  FORGE_FAMILY: the op's other shapes' regimes, where it has several (comma-separated, under FORGE_SHARED)"
        )
    maker = args.served_maker or None
    hits, routes = args.hits or tri.get("hits"), args.routes
    if maker:
        print(f"  FORGE_SERVED_MAKER={maker}   (given)")
    elif args.regime and Path(args.regime).with_suffix(".calls").is_dir():
        maker = "harness/scripts/forge_task/calls_maker.py:make"
        print(f"  FORGE_SERVED_MAKER={maker}   (a served capture beside the regime)")
    elif hits or routes:
        given = ", ".join(
            x for x in (f"hits {hits}" if hits else "", f"routes {routes}" if routes else "") if x
        )
        print(
            f"  FORGE_SERVED_MAKER: serving's routing is recorded ({given}): score on it with the op's maker of "
            "serving's inputs (FORGE_SERVED_MAKER=<package.module:function>), or prepare's --served-routes and "
            "--served-hits by hand"
        )
    env = [
        f"FORGE_MAX_LAUNCHES={cap}" if cap else "",
        f"FORGE_FAMILY={args.family}" if args.family else "",
        f"FORGE_SERVED_MAKER={maker}" if maker else "",
    ]
    _launcher(args, out, sk_dir, env)
    return 0


# ---------------------------------------------------------------- the command


def run(args) -> int:
    return {"new": new, "check": check, "handoff": handoff}[args.verb](args)


def _candidate_args(p) -> None:
    p.add_argument(
        "--candidate",
        default="",
        help="opcheck --timing: the skeleton's contender where several candidates were timed (default c:<the "
        "skeleton's directory name>)",
    )
    p.add_argument(
        "--start-copy",
        action="append",
        default=[],
        help="opcheck --timing: a candidate that is a copy of the start's sources (default: every other candidate); "
        "the skeleton counts faster only than both starts by more than they differ",
    )


def add_arguments(p) -> None:
    verbs = p.add_subparsers(dest="verb", required=True)
    n = verbs.add_parser("new", help="a skeleton's directory from a starting kernel and a triage item")
    n.add_argument(
        "--start",
        required=True,
        help="the starting kernel: its directory (kernel.py and its siblings), or a committed schema's .json (its "
        "kernel.sources written into the skeleton)",
    )
    n.add_argument(
        "--item", required=True, help="the triage item: its id, its rank in the table, or a part of its id"
    )
    n.add_argument("--triage", required=True, help="fuse_kernel triage's triage.json")
    n.add_argument("--out", required=True, help="the skeleton's directory (new or empty)")
    n.add_argument(
        "--max-launches",
        type=int,
        default=0,
        help="the launches a call the skeleton may take (default: the triage's target for a launches item, else "
        "the start's count)",
    )
    n.add_argument(
        "--start-round",
        type=int,
        default=None,
        help="the start is the triaged forge run's best after this round: the rounds it kept up to it are in the "
        "start (handoff says so), the later ones are to take again",
    )
    c = verbs.add_parser(
        "check", help="whether a skeleton is ready for forge, from what was measured (no run)"
    )
    c.add_argument("skeleton", help="the skeleton's directory (skeleton new's --out)")
    c.add_argument(
        "--against",
        default="",
        help="the starting kernel's stages (a run, report.json or its dir); none: one op, judged by --timing",
    )
    c.add_argument(
        "--timing",
        action="append",
        default=[],
        help="an op's times: validate's --out of the start, then of the skeleton (twice), one holding both, or "
        "opcheck --json records",
    )
    c.add_argument("--report", default="", help="the skeleton's stages (stages --kernel SKELETON)")
    c.add_argument(
        "--acc", default="", help="validate's --out directory (report.json), or a forge driver's output"
    )
    c.add_argument(
        "--launches",
        default="",
        help="the launches a call: a number, or a forge driver's output (launches: lines)",
    )
    c.add_argument("--max-launches", type=int, default=0, help="the target (default skeleton.json's)")
    _candidate_args(c)
    c.add_argument(
        "--stress",
        action="append",
        default=[],
        help="opcheck --stress's --json records or its printed output (repeatable): needed where SKELETON.md lists a "
        "hand-off; the largest rows stressed, >= 200 eager calls a row in one process, every row PASS, STRESS_OK",
    )
    c.add_argument(
        "--stress-rows",
        default="",
        help="the rows the stress must reach (comma-separated: the largest counts; default the largest --timing row)",
    )
    c.add_argument(
        "--item-stage",
        default="",
        help="the item's stage under its name in the skeleton's run, where it changed",
    )
    h = verbs.add_parser("handoff", help="forge's before_loop.sh for a skeleton, and its settings (printed)")
    h.add_argument("skeleton", help="the skeleton's directory")
    h.add_argument("--triage", required=True, help="fuse_kernel triage's triage.json")
    h.add_argument(
        "--report",
        default="",
        help="the skeleton's stages (stages --kernel SKELETON); none: a single op, from skeleton check's timing",
    )
    h.add_argument(
        "--timing",
        action="append",
        default=[],
        help="a single op: the times skeleton check reads (else its check.json's)",
    )
    h.add_argument("--acc", default="", help="a single op: validate's --out, or a forge driver's output")
    _candidate_args(h)
    h.add_argument("--launches", default="", help="a single op: the skeleton's launches (else check.json's)")
    h.add_argument(
        "--sites", default="", help="a single op: a pattern on the triage's families that are the op's"
    )
    h.add_argument(
        "--hits", default="", help="serving's recorded routing (fuse_kernel hits), for the maker's hint"
    )
    h.add_argument("--routes", default="", help="a serve_trace --routes capture, for the maker's hint")
    h.add_argument("--out", required=True, help="the before_loop.sh to write")
    h.add_argument(
        "--max-launches",
        type=int,
        default=0,
        help="FORGE_MAX_LAUNCHES (default: skeleton check's count, else skeleton.json's target)",
    )
    h.add_argument(
        "--regime", default="", help="the tag's regime .json, for the command line and its .calls/ capture"
    )
    h.add_argument("--family", default="", help="FORGE_FAMILY: the other regimes, comma-separated")
    h.add_argument(
        "--served-maker", default="", help="FORGE_SERVED_MAKER: the op's maker of serving's inputs"
    )
    h.add_argument("--tag", default="", help="the forge tag, for the command line")
    h.add_argument("--gpu", default="", help="the tag's GPU(s), for the command line")
    h.add_argument("--top", type=int, default=8, help="the stages listed as left (grouped over the cases)")
