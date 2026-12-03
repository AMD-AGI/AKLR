#!/usr/bin/env python3
"""What the book knows about one task, by its shapes: run this before planning or writing a kernel.

    python analysis/advise.py <schema.json> [--times times.json] [--top 5]

Prints, for the op and workloads of an AKLR schema:

1. the lower bound of each workload and which term sets it (`roofline.py`), with attainment when ``--times``
   gives measured times: where the headroom is, and of which kind (bytes, compute, launches);
2. the case pages of the same op and dtype nearest to this shape, nearest first: what to read before any kernel
   source (when a structure applies, when it does not, why it is fast, what lost against it, its code);
3. the delivered kernels of the same op nearest to this shape, nearest first, each with the case that describes
   it: the source to port once its case is read (a kernel tuned at another shape carries that shape's constants);
4. the comparisons measured near this shape, by the decision they inform (`analysis/points.jsonl`): which
   structure won at which shape, by how much, and the test case that shows it. A decision measured only far from
   this task is listed as open: one to measure, not to take from a page.

Distances are in octaves: the sum over the axes two shapes share of |log2 of their ratio|.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOOK = HERE.parent
sys.path.insert(0, str(HERE))
import roofline  # noqa: E402


def repository_root() -> Path:
    for folder in BOOK.parents:
        if (folder / "aklr" / "plugins").is_dir():
            return folder
    raise SystemExit("no AKLR repository above the book: pass a schema of a checked-out AKLR")


def octaves(a: dict, b: dict) -> float:
    """Distance between two places over the numeric axes both have; inf when they share none."""

    def positive(value) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0

    shared = [name for name in a if name in b and positive(a[name]) and positive(b[name])]
    if not shared:
        return math.inf
    return sum(abs(math.log2(a[name] / b[name])) for name in shared)


def constant_axes(raw: dict) -> dict:
    return {name: axis["value"] for name, axis in raw.get("axes", {}).items() if axis.get("type") == "const"}


def named_axes(raw: dict) -> dict:
    """The constant axes a schema's name spells out (``inter_dim512``): the independent ones. A schema also carries
    axes derived from them (``inter_blocks``, ``gate_up_rows``), and a distance over all of them counts one difference
    several times. Every constant axis when the name spells none."""
    axes = constant_axes(raw)
    named = {name: value for name, value in axes.items() if f"{name}{value}" in raw.get("name", "")}
    return named or axes


def variant(raw: dict) -> str:
    """A schema's name without the axes it spells out: the variant of the op (``fused_moe_shuffled_16x16``)."""
    name = raw.get("name", "")
    for axis, value in constant_axes(raw).items():
        name = name.replace(f"_{axis}{value}", "")
    return name


def traits(raw: dict) -> dict:
    """What a kernel is written for beyond its axes: the attrs and each operand's dtype."""
    found = {f"attr {name}": value for name, value in raw.get("attrs", {}).items()}
    for group in ("inputs", "outputs"):
        for name, spec in raw.get(group, {}).items():
            found[f"{name} dtype"] = spec.get("dtype") if isinstance(spec, dict) else None
    return found


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def workload_ranges(raw: dict) -> dict[str, tuple[float, float]]:
    """(low, high) of a schema's workloads on each numeric axis that is not constant."""
    ranges: dict[str, tuple[float, float]] = {}
    varying = [name for name, axis in raw.get("axes", {}).items() if axis.get("type") != "const"]
    for workload in raw.get("workloads", []):
        for name in varying:
            value = workload.get("axes", {}).get(name)
            if _number(value):
                low, high = ranges.get(name, (value, value))
                ranges[name] = (min(low, value), max(high, value))
    return ranges


def workload_span(raw: dict) -> str:
    """A schema's workloads in words: the range on every axis that changes between them (``batch 1..96, m 8..128``)."""
    ranges = workload_ranges(raw)
    if not raw.get("workloads"):
        return ""
    spans = [
        f"{name} {low}..{high}" if low != high else f"{name} {low}" for name, (low, high) in ranges.items()
    ]
    return f"{', '.join(spans) or 'one shape'} ({len(raw['workloads'])} workloads)"


def built_near(schema: dict, raw: dict) -> list[bool]:
    """Per workload of the task: whether the delivered kernel has a workload within half an octave of it on every
    varying axis the two have in common. A kernel was timed, and its per-size rows filled, only at its own
    workloads; between two of them far apart (m 112 and m 893), and past its last one, nothing was."""
    shared = [name for name in workload_ranges(schema) if name in workload_ranges(raw)]
    theirs = [workload.get("axes", {}) for workload in raw.get("workloads", [])]

    def near(mine: dict, other: dict) -> bool:
        return all(
            not (_number(mine.get(name)) and _number(other.get(name)) and mine[name] > 0 and other[name] > 0)
            or abs(math.log2(mine[name] / other[name])) <= 0.5
            for name in shared
        )

    return [
        bool(shared) and any(near(workload.get("axes", {}), other) for other in theirs)
        for workload in schema.get("workloads", [])
    ]


def coverage(schema: dict, raw: dict) -> tuple[int, int]:
    """How many of the task's workloads a delivered kernel was built near (``built_near``): (near, of)."""
    flags = built_near(schema, raw)
    return sum(flags), len(flags)


def sizes_by_kernel(schema: dict, kernels: list[dict]) -> str:
    """For a task whose workloads move along one axis: its sizes, in runs, with the numbers of the listed kernels
    built near each run (``m 1..4: [1] [3] | m 8..128: [1] [2] [3] | m 8192, 16384: none``); '' otherwise."""
    moving = [name for name, (low, high) in workload_ranges(schema).items() if low != high]
    if len(moving) != 1 or not kernels:
        return ""
    axis = moving[0]
    flags = [built_near(schema, raw) for raw in kernels]
    runs: list[tuple[tuple, list]] = []
    for index, workload in enumerate(schema["workloads"]):
        key = tuple(number + 1 for number, row in enumerate(flags) if row[index])
        if runs and runs[-1][0] == key:
            runs[-1][1].append(workload["axes"][axis])
        else:
            runs.append((key, [workload["axes"][axis]]))
    parts = []
    for key, values in runs:
        span = f"{values[0]}..{values[-1]}" if len(values) > 2 else ", ".join(str(value) for value in values)
        parts.append(f"{axis} {span}: " + (" ".join(f"[{number}]" for number in key) if key else "none"))
    return " | ".join(parts)


def short_labels(rows: list[dict]) -> list[str]:
    """A label per row of the floor table: the axes whose value changes between the workloads (``batch=96,m=8``),
    the first axis when none does."""
    parts = [row["workload"].split(",") for row in rows]
    moving = [index for index in range(min(map(len, parts))) if len({part[index] for part in parts}) > 1]
    return [",".join(part[index] for index in (moving or [0])) for part in parts]


def varying_values(raw: dict) -> tuple[str, list]:
    """The first varying axis of a schema and its workloads' values on it."""
    varying = [name for name, axis in raw.get("axes", {}).items() if axis.get("type") != "const"]
    if not varying or not raw.get("workloads"):
        return "", []
    values = [workload["axes"].get(varying[0]) for workload in raw["workloads"]]
    return varying[0], [value for value in values if isinstance(value, (int, float))]


def delivered_verdict(raw: dict) -> str:
    """What a delivered kernel's own file records: on how many of its workloads it reached 1.03 over the baseline
    when it was delivered, the range, and where on its first varying axis it did and did not."""
    axis, _ = varying_values(raw)
    rows = [
        (w["axes"].get(axis), w["speedup"])
        for w in raw.get("workloads", [])
        if isinstance(w.get("speedup"), (int, float))
    ]
    if not rows:
        return ""
    good = [value for value, speedup in rows if speedup >= 1.03]
    weak = [value for value, speedup in rows if speedup < 1.03]

    def span(values):
        values = sorted(v for v in values if isinstance(v, (int, float)))
        return (
            f"{axis} {values[0]}..{values[-1]}"
            if len(values) > 1
            else (f"{axis} {values[0]}" if values else "")
        )

    text = (
        f"as delivered: {min(s for _, s in rows):.2f}..{max(s for _, s in rows):.2f} over the baseline, "
        f"{len(good)} of {len(rows)} workloads at 1.03 or more"
    )
    if good and weak:
        text += f" ({span(good)}); under 1.03 at {len(weak)} within {span(weak)}"
    return text


def case_measured(page: dict, raw: dict) -> str:
    """The `measured:` line of a case page nearest to the task's N and K (its first line when the page states no
    N x K): what the page's kernel reached and at which sizes."""
    lines = re.findall(r'value: "([^"]*)".*?workload: "([^"]*)"', page["front"])
    if not lines:
        return ""
    axes = named_axes(raw)

    def gap(workload: str) -> float:
        found = re.search(r"N (\d+) × K (\d+)", workload)
        if not found or "n" not in axes or "k" not in axes:
            return math.inf
        return abs(math.log2(axes["n"] / int(found.group(1)))) + abs(
            math.log2(axes["k"] / int(found.group(2)))
        )

    value, workload = min(lines, key=lambda line: gap(line[1]))
    where = re.search(r"N \d+ × K \d+", workload)
    text = f"measured{' at ' + where.group(0) if where else ''}: {value}"
    return text if len(text) <= 260 else text[:257] + "..."


def nearest_kernels(schema: dict, root: Path, top: int) -> list[tuple[float, dict, Path]]:
    """Delivered kernels of the schema's op, those of its own variant first, then nearest first: the distance over
    the named axes plus the share of the task's workloads the kernel was not built near (``built_near``), so a
    kernel built for none of the task's sizes ranks one octave farther (several definitions of one shape differ only
    in the sizes they were built for, and a table timed at m 1..8 says nothing at m 8192). The distance returned is
    the axes'."""
    mine = named_axes(schema)
    found = []
    for path in sorted(root.glob("aklr/**/impls/**/*.json")):
        try:
            raw = json.loads(path.read_text())
        except ValueError:
            continue
        if raw.get("contract_id") != schema["contract_id"] or not raw.get("kernel", {}).get("sources"):
            continue
        if raw.get("name") == schema.get("name") and raw.get("workloads") == schema.get("workloads"):
            continue  # the task itself; a kernel of the same shape with other workloads is the nearest there is
        found.append((octaves(mine, named_axes(raw)), raw, path))
    return sorted(
        found,
        key=lambda item: (
            variant(item[1]) != variant(schema),
            rank_distance(schema, item[0], item[1]),
            str(item[2]),
        ),
    )[:top]


def rank_distance(schema: dict, distance: float, raw: dict) -> float:
    """The distance kernels are ranked by: the axes' octaves plus the share of the task's workloads the kernel was
    not built near."""
    inside, of = coverage(schema, raw)
    return round(distance + (1 - inside / of if of else 0.0), 2)


LANGUAGE_PAGES = (
    ("moe", "flydsl/moe.md"),
    ("gemm", "flydsl/gemm.md"),
    ("bmm", "flydsl/gemm.md"),
    ("mla", "flydsl/attention.md"),
    ("attention", "flydsl/attention.md"),
    ("logits", "flydsl/attention.md"),
)


def other_language(raw: dict, schema: dict) -> str:
    """What to take from a delivered kernel written in another language than the task's; '' when it is the same."""
    mine = schema.get("kernel", {}).get("language") or "flydsl"
    theirs = raw.get("kernel", {}).get("language")
    if not theirs or theirs == mine:
        return ""
    op = schema["contract_id"].split("@")[0]
    page = next((page for word, page in LANGUAGE_PAGES if word in op.split("_")), "flydsl/SKILL.md")
    return (
        f"{theirs}: another language than this task's ({mine}). Take its launch decomposition, its sort and "
        f"quantizers and its per-size tables; the kernel bodies are rewritten"
        + (f", see {page}" if mine == "flydsl" else "")
    )


PRIMARY_DTYPES = (
    ("float4_e2m1", "mxfp4"),
    ("float8_e4m3fn", "fp8"),
    ("bfloat16", "bf16"),
    ("float16", "bf16"),
)


def primary_dtype(raw: dict) -> str:
    """The lowest-precision operand dtype of a schema, as the case pages name it (``mxfp4``, ``fp8``, ``bf16``)."""
    present = {spec.get("dtype") for spec in raw.get("inputs", {}).values() if isinstance(spec, dict)}
    return next((tag for dtype, tag in PRIMARY_DTYPES if dtype in present), "")


def _spans(text: str) -> list[tuple[int, int]]:
    """``"8192 / 32768"`` or ``"256–8192"`` as (low, high) alternatives."""
    spans = []
    for part in text.split("/"):
        numbers = [int(number) for number in re.findall(r"\d+", part)]
        if numbers:
            spans.append((min(numbers), max(numbers)))
    return spans


def _axis_gap(value: float, spans: list[tuple[int, int]]) -> float:
    return min(
        0.0 if low <= value <= high else min(abs(math.log2(value / low)), abs(math.log2(value / high)))
        for low, high in spans
    )


def case_pages() -> list[dict]:
    """Every case page: its path, title, front matter text, ops, dtypes, regimes, toolchain and code entries, and from
    analysis/case_kernels.json the contracts it is written for and patterns over the names of the kernels it covers."""
    pages = []
    table = json.loads((HERE / "case_kernels.json").read_text())
    for path in sorted((BOOK / "cases").glob("*.md")):
        text = path.read_text()
        if not text.startswith("---") or "\nkind: case" not in text[:600]:
            continue
        front = text.split("\n---", 1)[0]

        def field(name: str, front: str = front) -> str:
            found = re.search(rf"^{name}: (.*)$", front, re.MULTILINE)
            return found.group(1).strip() if found else ""

        def listed(name: str) -> list[str]:
            return [item.strip().strip('"') for item in field(name).strip("[]").split(",") if item.strip()]

        pages.append(
            {
                "path": path.relative_to(BOOK).as_posix(),
                "stem": path.stem,
                "front": front,
                "title": field("title").strip('"'),
                "ops": listed("ops"),
                "dtypes": listed("dtypes"),
                "regimes": field("regimes").strip("[]").replace('"', ""),
                "flydsl": bool(field("flydsl")),
                "code": len(re.findall(r"^### \d+\. ", text, re.MULTILINE)),
                "contracts": table.get(path.stem, {}).get("contracts", []),
                "kernels": table.get(path.stem, {}).get("kernels", []),
            }
        )
    return pages


def case_fit(raw: dict, page: dict) -> tuple[bool, float, str] | None:
    """Whether a case page is about the schema's op and dtype, and how near its stated shapes are: (the page states
    this shape, a distance to sort by, the nearness in words). None when the page is about another op or dtype."""
    op = raw["contract_id"].split("@")[0]
    words = op.split("_")
    own = op in page["contracts"]
    about_op = (
        own
        or any(case_op == op or case_op in words for case_op in page["ops"])
        or ("logits" in words and "indexer_logits" in page["ops"])
    )
    if not about_op or not (own or (page["dtypes"] and page["dtypes"][0] == primary_dtype(raw))):
        return None
    axes = named_axes(raw)
    if op.startswith("gemm") and "n" in axes and "k" in axes:
        boxes = [
            (_spans(n), _spans(k))
            for n, k in re.findall(r"N \(?([\d–\-/ ]+?)\)? × K ([\d–\-/ ]+)", page["front"])
        ]
        boxes = [(n, k) for n, k in boxes if n and k]
        if not boxes:
            return False, 9.0, "its shapes are not stated as N × K"
        gap = min(_axis_gap(axes["n"], n) + _axis_gap(axes["k"], k) for n, k in boxes)
        return (
            gap == 0,
            gap,
            "this N and K are inside the shapes it states"
            if gap == 0
            else (f"{gap:.1f} octaves from the nearest N × K it states"),
        )
    if own:
        if any(fnmatch.fnmatchcase(raw.get("name", ""), pattern) for pattern in page["kernels"]):
            return True, -1.0, "written for this op at this shape"
        return False, 0.0, "written for this op at other shapes (its title states them)"
    if page["contracts"]:
        return (
            False,
            10.0,
            (
                f"written for another op ({', '.join(page['contracts'])}): a related structure to read "
                "for ideas, none of this op's kernels"
            ),
        )
    # a page the table does not list: digits of its title against the task's axis values, which can be a coincidence
    numbers = set(
        re.findall(r"\d+", re.sub(r"\d+(?:[x×]\d+)+", " ", page["title"]))
    )  # not the 16x16x128 of an MFMA
    hits = sorted(name for name, value in axes.items() if str(value) in numbers)
    note = "not in analysis/case_kernels.json; " + (
        f"numbers in its title equal this task's {', '.join(hits)} (a match of digits: read the title)"
        if hits
        else "none of this task's axis values is in its title"
    )
    return False, 20.0 + len(axes) - len(hits), note


def nearest_cases(raw: dict, top: int) -> list[tuple[dict, bool, str]]:
    """The case pages about the schema's op: those written for the op itself first (FlyDSL ones first among them, then
    nearest stated shapes first), then pages of related ops."""
    found = []
    for page in case_pages():
        fit = case_fit(raw, page)
        if fit is not None:
            found.append((fit[1] >= 10.0, not page["flydsl"], fit[1], page["stem"], page, fit[0], fit[2]))
    return [(page, states, note) for *_, page, states, note in sorted(found, key=lambda item: item[:4])[:top]]


def case_of(raw: dict) -> str:
    """The case page that states a delivered kernel's own shape, or '' when none does."""
    return next((page["path"] for page, states, _ in nearest_cases(raw, 3) if states), "")


def aiter_kernels(op: str) -> list[tuple[dict, bool]]:
    """aiter's own kernels the book names for ``op`` (analysis/aiter_kernels.json), each with whether the file exists
    in the aiter this Python imports (True when no aiter is importable: nothing to check against)."""
    table = json.loads((HERE / "aiter_kernels.json").read_text())
    import importlib.util

    try:
        spec = importlib.util.find_spec("aiter")
    except (ImportError, ValueError):
        spec = None
    root = (
        Path(list(spec.submodule_search_locations)[0]) if spec and spec.submodule_search_locations else None
    )
    return [(entry, root is None or (root / entry["path"]).is_file()) for entry in table.get(op, [])]


def aiter_parts(op: str) -> list[dict]:
    """aiter's FlyDSL kernels of the parts of ``op``: the entries of analysis/aiter_kernels.json under a pattern
    (a key with ``*``) that the op's name matches."""
    table = json.loads((HERE / "aiter_kernels.json").read_text())
    return [
        entry
        for key, entries in table.items()
        if "*" in key and fnmatch.fnmatchcase(op, key)
        for entry in entries
    ]


def nearest_points(places: list[dict], op: str) -> list[tuple[float, str, list[tuple[float, dict]]]]:
    """The measured comparisons of the op by decision: (distance of its nearest place to the task, decision, its
    places nearest first), decisions nearest first. Probe kernels are left out: `roofline.py` carries their floors."""
    file = BOOK / "analysis" / "points.jsonl"
    by_decision: dict[str, list[tuple[float, dict]]] = {}
    if not file.exists():
        return []
    for line in file.read_text().splitlines():
        point = json.loads(line)
        if point["op"] != op or not point.get("decision") or point["check"].startswith("checks/probe__"):
            continue
        distance = min(octaves(mine, point["place"]) for mine in places)
        by_decision.setdefault(point["decision"], []).append((distance, point))
    ranked = [
        (min(d for d, _ in items), name, sorted(items, key=lambda item: item[0]))
        for name, items in by_decision.items()
    ]
    return sorted(ranked, key=lambda item: item[0])


METHOD_PAGES = (
    "measurement.md",
    "workflow.md",
    "autotune.md",
    "attribution.md",
    "INDEX.md",
    "correctness.md",
)


def decision_tier(name: str, page: str, op: str) -> int:
    """0: a choice of structure (which kernel or loop design runs a size); 1: a lever of the op's own cards;
    2: how to measure or tune, a pattern, a pitfall, a page of another op or of a language. The brief prints tier 0
    and 1 before tier 2 and does not cut them at --decisions: a structure result is what a first round needs."""
    package = {"gemm": "gemm/", "fused_moe": "moe/", "bmm": "gemm/"}.get(op.split("_a8w8")[0], "")
    if name.lower().startswith("structure") or re.search(
        r"\b(8|eight|4|four)-wave\b.*\bvs\b|\bvs\b.*\b(8|eight|4|four)-wave\b", name
    ):
        return 0
    if (
        not page
        or page.endswith(METHOD_PAGES)
        or page.startswith(("pitfalls/", "patterns/", "flydsl/", "triton/", "hip/", "("))
    ):
        return 2
    if (
        page.startswith("cases/")
        or (package and page.startswith(package))
        or page.startswith(("attention/", "moe/", "gemm/"))
    ):
        return 1 if (not package or page.startswith((package, "cases/"))) else 2
    return 2


def spread(items: list[tuple[float, dict]], count: int = 5) -> list[tuple[float, dict]]:
    """Up to ``count`` of a decision's places, spread over the axis on which they differ most (its two ends
    included), not the first few of the nearest: a comparison measured along m can change sign along it."""
    if len(items) <= count:
        return items
    numeric = {}
    for _, point in items:
        for key, value in point["place"].items():
            if key != "op" and isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric.setdefault(key, set()).add(value)
    if not numeric:
        return items[:count]
    axis = max(numeric, key=lambda key: len(numeric[key]))
    ordered = sorted(items, key=lambda item: (item[1]["place"].get(axis, 0), item[0]))
    picks = sorted({round(i * (len(ordered) - 1) / (count - 1)) for i in range(count)})
    return [ordered[i] for i in picks]


def winners_along(items: list[tuple[float, dict]]) -> str:
    """When, between the same two candidates, each wins somewhere among a decision's places: which won where, in
    words; '' when one side is ahead or tied at every place it was compared."""
    by_pair: dict[tuple, dict[str, list[dict]]] = {}
    for _, point in items:
        if point["winner"] in ("a", "b"):
            pair = tuple(sorted(point["labels"]))
            winner = point["labels"][0 if point["winner"] == "a" else 1]
            by_pair.setdefault(pair, {}).setdefault(winner, []).append(point["place"])
    for sides in by_pair.values():
        if len(sides) < 2:
            continue
        numeric: dict[str, set] = {}
        for places in sides.values():
            for place in places:
                for key, value in place.items():
                    if key != "op" and isinstance(value, (int, float)) and not isinstance(value, bool):
                        numeric.setdefault(key, set()).add(value)
        axis = max(numeric, key=lambda key: len(numeric[key])) if numeric else ""
        parts = []
        for label, places in sides.items():
            values = sorted({place[axis] for place in places if axis in place})
            where = (
                (f"{axis} {values[0]}" + (f"..{values[-1]}" if len(values) > 1 else ""))
                if values
                else "some places"
            )
            parts.append(f'"{label}" at {where} ({len(places)} place{"s" if len(places) > 1 else ""})')
        return "the winner changes along " + (axis or "the places") + ": " + "; ".join(parts)
    return ""


def outcome(point: dict) -> str:
    """Who won a measured comparison and by how much, in words."""
    a, b = point["labels"]
    if point["winner"] == "tie":
        return f'no difference between "{a}" and "{b}"'
    winner, loser = (a, b) if point["winner"] == "a" else (b, a)
    gain = point["ratio"] - 1 if point["winner"] == "a" else 1 / point["ratio"] - 1
    small = " (a small gap: it can differ by GPU, time it at your shape)" if gain < 0.05 else ""
    return f'"{winner}" {100 * gain:.1f}% faster than "{loser}"{small}'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("schema", type=Path)
    parser.add_argument("--times", type=Path)
    parser.add_argument("--top", type=int, default=5, help="how many delivered kernels to list")
    parser.add_argument("--cases", type=int, default=5, help="how many case pages to list")
    parser.add_argument(
        "--within", type=float, default=2.0, help="how near a measured place must be, in octaves"
    )
    parser.add_argument("--decisions", type=int, default=20, help="how many decisions to list")
    args = parser.parse_args()
    schema = json.loads(args.schema.read_text())
    op = schema["contract_id"].split("@")[0]

    print(f"# {schema.get('name', args.schema.name)} ({schema['contract_id']})\n")
    print("## 1. The floor of each workload\n")
    sys.argv = [sys.argv[0], str(args.schema)] + (["--times", str(args.times)] if args.times else [])
    roofline.main()
    rows = roofline.bounds(args.schema)
    has_floor = rows[0]["floor_us"] is not None
    labels = dict(zip((row["workload"] for row in rows), short_labels(rows), strict=True))
    by_cause: dict[str, list[str]] = {}
    for row in rows:
        by_cause.setdefault(row["set_by"].split(";")[0], []).append(labels[row["workload"]])
    if has_floor:
        for cause, names in by_cause.items():
            print(f"- the floor is set by {cause} at: {', '.join(names)}")
        outside = [row for row in rows if row.get("extrapolated")]
        if outside:
            print(
                f"- extrapolated at: {', '.join(labels[row['workload']] for row in outside)} "
                f"({outside[0]['extrapolated']}): there the floor is an estimate; do not rank workloads by "
                "attainment across the edge of the fit"
            )
        above = [labels[row["workload"]] for row in rows if "the formula reads higher" in row["set_by"]]
        if above:
            print(
                f"- the law reads below the formula at: {', '.join(above)}: the law has no term for what grows "
                "there (compute, heads); attainment against the law overstates the headroom"
            )
        if rows[0]["floor_is"] == "formula, not probed":
            print(
                "- this op was not probed: the floor is the formula alone, an estimate at every workload. Rank the "
                "workloads by kernel time over formula and spend the rounds where that ratio is largest"
            )
    else:
        print(
            "- no floor for this op: do not compute attainment from the table above. Time the baseline, the "
            "kernels of part 3 and a kernel that only reads the bytes the call touches, at your shape, and judge "
            "each workload against the fastest of them"
        )
    near = [
        labels[row["workload"]] for row in rows if has_floor and row["floor_us"] < roofline.KERNEL_US + 2.0
    ]
    if near:
        print(
            f"- within 2 us of the timer's cost of one kernel ({roofline.KERNEL_US} us) at: {', '.join(near)}: there "
            "one launch is the whole budget; a second launch, or anything that delays the first load, costs as "
            "much as the work itself. The floor there is an estimate, not a bound (real kernels have read under "
            "it): do not stop on a workload for being near it. Time a kernel that only reads the call's bytes at "
            "your shape, and the fastest public kernel of the op on the same ruler (for a bf16 GEMM at small m, "
            "the column-strip kernel of cases/bf16_n2560_k5120_whole_k_strip.md and aiter's FlyDSL skinny kernel: "
            "gemm/small_m.md, scope), and judge against the faster of the two"
        )

    print("\n## 2. Cases to read first\n")
    cases = nearest_cases(schema, args.cases)
    if cases and not any(op in page["contracts"] or op.startswith("gemm") for page, _, _ in cases):
        print(
            "No case page is written for this op. The pages below are of related ops (they share a word of its "
            "name): read them for structure, and expect none of their kernels or constants to be this op's."
        )
    for page, _, note in cases:
        code = f"; code: §1–{page['code']}" if page["code"] > 1 else ("; code: §1" if page["code"] else "")
        print(f"- `{page['path']}`: {page['title']}\n  regimes: {page['regimes']}; {note}{code}")
        reached = case_measured(page, schema)
        if reached:
            print(f"  {reached}")
    if cases:
        print(
            "A case's measured line says at which sizes its kernel won: a page that wins at two sizes of thirteen "
            "is a structure for those two, whatever its rank here. "
            "Read these before any kernel source. `## Applies when` and `## Counter-signals` say whether the "
            "structure fits this shape, `## Mechanism` why it is fast and what lost against it, `## Code` what to "
            "copy; the source of part 3 alone carries another shape's constants and none of the reasons. In the "
            "round's notes, leave `Book: matched cases/<page> §<section>` for each part used and `Book: no-match "
            "<question>` for what the page did not answer."
        )
    else:
        print(
            "No case page is about this op and dtype: the op card and part 3 are the starting point; leave "
            "`Book: no-match <question>` in the round's notes for what a case should have answered."
        )

    print("\n## 3. Nearest delivered kernels of this op (the source to port, after its case)\n")
    print(
        'Nearest first. "Built near" a workload: the kernel has a workload of its own within half an octave of '
        "it. A kernel built near none of this task's ranks one octave farther than its axes say: its rows were "
        "not timed at these sizes."
    )
    root = repository_root()
    mine, mine_traits = named_axes(schema), traits(schema)
    told: set[str] = set()
    for number, (distance, raw, path) in enumerate(nearest_kernels(schema, root, args.top), 1):
        differs = {name: value for name, value in named_axes(raw).items() if mine.get(name) != value}
        theirs = traits(raw)
        other = {
            name: theirs.get(name)
            for name in sorted(set(mine_traits) | set(theirs))
            if mine_traits.get(name) != theirs.get(name)
        }
        notes = [f"axes: {differs}" if differs else "the same axes"]
        if variant(raw) != variant(schema):
            notes.append("another variant of the op")
        if other:
            notes.append(f"attrs and dtypes: {other}")
        described = case_of(raw)
        verdict = delivered_verdict(raw)
        inside, of = coverage(schema, raw)
        foreign = other_language(raw, schema) if raw["kernel"]["language"] not in told else ""
        told.add(raw["kernel"]["language"])
        print(
            f"- [{number}] {raw['name']} [{raw['kernel']['language']}], {distance:.1f} octaves away; {workload_span(raw)}, "
            f"built near {inside} of this task's {of} workloads; "
            f"differs in {'; '.join(notes)}\n  source: {path.relative_to(root)}\n  "
            + (f"{verdict}\n  " if verdict else "")
            + (f"[{foreign}]\n  " if foreign else "")
            + (
                f"its case: `{described}` (read it first)"
                if described
                else "no case page states this kernel's shape"
            )
        )
    every = nearest_kernels(schema, root, 10**6)
    shown = [raw for _, raw, _ in every[: args.top]]
    listed = bool(shown)
    if not listed:
        print("No delivered kernel of this op has sources in this tree.")
    if len(every) > args.top:
        last = rank_distance(schema, every[args.top - 1][0], every[args.top - 1][1])
        as_near = sum(
            1 for distance, raw, _ in every[args.top :] if rank_distance(schema, distance, raw) <= last
        )
        more = len(every) - args.top
        print(
            f"({more} more delivered kernel{'s' if more > 1 else ''} of this op not listed"
            + (
                f", {as_near} as near as the last one above (the same shape built for other sizes)"
                if as_near
                else ""
            )
            + f"; --top {len(every)} lists all)"
        )
    by_size = sizes_by_kernel(schema, shown)
    if by_size:
        print(f"This task's sizes, with the kernels above built near each: {by_size}")
    mine_language = schema.get("kernel", {}).get("language") or "flydsl"
    if listed and all(raw["kernel"]["language"] != mine_language for _, raw, _ in every):
        print(
            f"No delivered kernel of this op is written in {mine_language}: there is no source to port line by line "
            "and no partial step, any edit replaces the whole call. The first candidate is the whole pipeline: "
            "build it in the first round, correctness first, with the launch decomposition of the nearest kernel "
            "above and its case, and bodies from kernels of the op's parts (below, and the op's card). Do not gate "
            "the build on the speed of a probe: a probe of another kernel decides nothing about this one. Index ops "
            "left in torch are launches on the timed stream: count them in the trace before keeping them. A round "
            "that ends with the starting kernel untouched has measured nothing."
        )
    near_any = (
        [any(flags) for flags in zip(*(built_near(schema, raw) for raw in shown), strict=True)]
        if shown
        else []
    )
    alone = [index for index, covered in enumerate(near_any) if not covered]
    if alone:
        names = short_labels(
            [{"workload": ",".join(f"{k}={v}" for k, v in w["axes"].items())} for w in schema["workloads"]]
        )
        text = ", ".join(names[index] for index in alone)
        print(
            f"- NOT COVERED by any kernel above: {text} (no workload of theirs within half an octave). Their rows "
            "were never timed there: a row carried to another size is a guess, and a tile sized for a smaller one "
            "makes more rounds of smaller tiles at a larger one."
        )
        reach = [
            (sum(flags[index] for index in alone), d, raw, path)
            for d, raw, path in every[args.top :]
            for flags in [built_near(schema, raw)]
        ]
        reach = [item for item in reach if item[0]]
        if reach:
            count, d, raw, path = max(
                reach, key=lambda item: item[0]
            )  # the first of the nearest that covers most
            print(
                f"  nearest delivered kernel built near {count} of them: {raw['name']} [{raw['kernel']['language']}], "
                f"{d:.1f} octaves away; {workload_span(raw)}\n  source: {path.relative_to(root)}"
            )
        else:
            print(
                "  no delivered kernel of this op was built near them: time aiter's own kernels below and the "
                "baseline there first, and take the structure for those sizes from the op's card."
            )
    own = aiter_kernels(op)
    if own:
        print(
            "\naiter's own kernels of this op (files of the container's aiter: `python3 -c \"import aiter, os; "
            'print(os.path.dirname(aiter.__file__))"`):'
        )
        for entry, present in own:
            print(
                f"- `{entry['path']}`: {entry['what']}"
                + ("" if present else " (NOT in the aiter this Python imports)")
            )
        print(
            "What the baseline runs is not known from this list: AKLR's baseline calls aiter's entry for the op, "
            "which picks a kernel per shape from a tuned table and, for a shape the table has no row for, runs its "
            "default and says so on the first call (for a bf16 GEMM: `not found tuned config ... using torch "
            "solution:0`, the library GEMM, none of the files above). Run the baseline once per workload and read "
            "its first-call lines before planning. A workload where your kernel is slower than the baseline is not "
            "a tuning problem: time the kernels above that cover it and route it to the first that ties."
        )
    parts = aiter_parts(op)
    if parts and not any(raw["kernel"]["language"] == mine_language for _, raw, _ in every):
        print(
            "\nThis op is a pipeline, and aiter has FlyDSL kernels of its parts (the same folder of the container's "
            "aiter). Each is a body to read and adapt, not a drop-in: check its layout and dtypes against this "
            "call's before porting it."
        )
        for entry in parts:
            print(f"- `{entry['path']}`: {entry['what']}")
    if not own and not parts:
        print(
            "\nThe book names no kernel of aiter's for this op: look for one yourself under the container's "
            "`aiter/ops/flydsl/` (and `kernels/` below it) before writing a structure of your own."
        )
    if listed:
        print(
            "Each of these is a starting structure to time, not the answer. Read a kernel's case before its source, "
            "then port the nearest ones with their constants changed, and aiter's own kernels above, and time them "
            "side by side in the first round (their launch counts and reductions differ, and one launch costs what "
            "the floor table says). A kernel that is octaves away was tuned for other bytes and another grid: "
            "expect its tables to be wrong here."
        )
        others = [raw["name"] for raw in shown if raw["name"] != shown[0]["name"]]
        print(
            "First-round race: at one small, one middle and one large size of this task, time side by side "
            f"{shown[0]['name']}"
            + (f", {others[0]}" if others else "")
            + (" and aiter's kernel" if own else "")
            + ", each ported with only its shape constants changed. A file that covers every size is the convenient "
            "base, not the fastest one: keep, per size, the kernel that wins there."
        )
        print(
            "Keep a ported kernel's per-size rows whole in the first build. A field that asserts at your shape (a "
            "helper count that divided the source's grid, a tile width that divided its N, a split that divided its "
            "K) is re-derived for your grid and timed on and off at the sizes that used it; it is not set to zero in "
            "every row, and rows are not merged before they are timed."
        )
        print(
            "After the first port and before any tuning, print for every workload: the path it takes (function and "
            "table row), its tile, its workgroups against the 256 CUs, its waves per workgroup, and its time beside "
            "the source kernel's time at that size on this clock (its case's table in part 2; times in a kernel's "
            "source comments are often kernel-only on a warm cache and read microseconds lower). A workload on "
            "another path than the source's, or on fewer workgroups, is fixed before any row is raced. A check that "
            "returns False instead of asserting changes the path without an error."
        )
        print(
            "After the first kept kernel, the next round's main step is the second structure the cases describe, at "
            "the sizes farthest from the floor; a sweep of the kept kernel's rows comes after it. A structure is "
            "ruled out only by timing that structure: a reading of another kernel that shares a name or a tile with "
            "it rules out nothing."
        )

    print(f"\n## 4. Comparisons measured within {args.within:g} octaves of this shape\n")
    places = [{"op": op, **row["axes"]} for row in rows]
    ranked = nearest_points(places, op)
    near = [item for item in ranked if item[0] <= args.within]
    if not ranked:
        print(
            "No measured comparison of this op is recorded (analysis/points.jsonl): every structure choice is "
            "open, time the candidates."
        )

    def page_of(items):
        return next((point.get("page") for _, point in items if point.get("page")), "") or ""

    tiers = {name: decision_tier(name, page_of(items), op) for _, name, items in near}
    structure = [item for item in near if tiers[item[1]] == 0]  # which kernel or loop design: never cut
    levers = [item for item in near if tiers[item[1]] == 1]  # the op's own cards: cut at --decisions
    rest = [item for item in near if tiers[item[1]] == 2]  # method, patterns, other ops: a few
    first = structure + levers[: args.decisions]
    room = min(args.decisions, 4)
    if structure:
        print(
            "Which kernel or loop design runs a size (every such comparison measured this near, nearest first), then "
            "the op's levers; a place line reads distance, shape, who won:"
        )
    for index, (_, name, items) in enumerate(first + rest[:room]):
        if index == len(first) and rest:
            print("How to measure and tune, patterns, and pages of other ops:")
        page = page_of(items)
        print(f"- **{name}**" + (f" ({page})" if page else ""))
        within = [item for item in items if item[0] <= args.within]
        for gap, point in spread(within):
            axes = " ".join(
                f"{k}={v}" for k, v in point["place"].items() if k != "op" and isinstance(v, (int, float))
            )
            print(f"    {gap:.1f} oct, {axes}: {outcome(point)} [{point.get('page', '')}]")
        changes = winners_along(within)
        if changes:
            print(f"    ({len(within)} places measured this near; {changes})")
        elif len(within) > 5:
            print(f"    ({len(within)} places measured this near, the same side ahead or tied at each)")
    more = max(len(levers) - args.decisions, 0) + max(len(rest) - room, 0)
    if more:
        print(f"({more} more decisions measured this near: --decisions {len(near)})")
    far = [item for item in ranked if item[0] > args.within][:8]
    if far:
        print(
            f"\nMeasured only farther than {args.within:g} octaves from this shape (open here: a result that far "
            "away does not decide it, time both candidates):"
        )
        for distance, name, _ in far:
            print(f"- {name}: nearest measurement {distance:.1f} octaves away")
    return 0


if __name__ == "__main__":
    sys.exit(main())
