#!/usr/bin/env python3
"""What the book knows about one task, by its shapes: run this before planning or writing a kernel.

    python harness/scripts/kernel_book/advise.py <schema.json> [--times times.json] [--top 5]

One of AKLR's own tools beside the book (harness/skills/kernel-optimization-book): the book does not depend on it.

Prints, for the op and workloads of an AKLR schema:

1. the lower bound of each workload and which term sets it (`roofline.py`), with attainment when ``--times``
   gives measured times: where the headroom is, and of which kind (bytes, compute, launches);
2. the case pages of the same op and dtype nearest to this shape, nearest first: what to read before any kernel
   source (when a structure applies, when it does not, why it is fast, what lost against it, its code);
3. the delivered kernels of the same op nearest to this shape, nearest first, each with the case that describes
   it: the source to port once its case is read (a kernel tuned at another shape carries that shape's constants);
4. the comparisons measured near this shape, by the decision they inform (`points.jsonl` beside this script): which
   structure won at which shape, by how much, and the page's evidence line that shows it. A decision measured only far from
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
BOOK = HERE.parents[1] / "skills" / "kernel-optimization-book"
REPOSITORY = HERE.parents[2]
sys.path.insert(0, str(HERE))
import book_sources  # noqa: E402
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
    count = len(raw["workloads"])
    return f"{', '.join(spans) or 'one shape'} ({count} workload{'s' if count != 1 else ''})"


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


def ratio(value: float) -> str:
    """A stored speedup as it is stored, to three decimals: 1.015, 1.2, 0.807."""
    return f"{value:.3f}".rstrip("0").rstrip(".")


def near_sizes(schema: dict, raw: dict) -> list[tuple[int, float] | None]:
    """Per workload of the task: the delivered kernel's own nearest workload (its index) and the speedup stored
    there, where the kernel was built near the task's workload (``built_near``), else None. One size of the kernel
    may be the nearest to several of the task's."""
    shared = [name for name in workload_ranges(schema) if name in workload_ranges(raw)]
    theirs = [(workload.get("axes", {}), workload.get("speedup")) for workload in raw.get("workloads", [])]
    found: list[tuple[int, float] | None] = []
    for workload in schema.get("workloads", []):
        mine = workload.get("axes", {})
        best: tuple[float, int, float] | None = None
        for index, (other, speedup) in enumerate(theirs):
            if not isinstance(speedup, (int, float)):
                continue
            gaps = [
                abs(math.log2(mine[name] / other[name]))
                for name in shared
                if _number(mine.get(name)) and _number(other.get(name)) and mine[name] > 0 and other[name] > 0
            ]
            if shared and all(gap <= 0.5 for gap in gaps) and (best is None or sum(gaps) < best[0]):
                best = (sum(gaps), index, speedup)
        found.append(best[1:] if best is not None else None)
    return found


def stored_near(schema: dict, raw: dict) -> list[float | None]:
    """Per workload of the task: the speedup a delivered kernel stored at its own nearest workload, where it was
    built near the task's, else None. What a kernel reached near the task's sizes; its other sizes say nothing of
    them."""
    return [item[1] if item else None for item in near_sizes(schema, raw)]


def sizes_near(schema: dict, raw: dict) -> list[float]:
    """The speedups a delivered kernel stored at those of its own sizes that lie within half an octave of one of
    the task's workloads, once per size of its own: what it reached near the task's sizes."""
    shared = [name for name in workload_ranges(schema) if name in workload_ranges(raw)]
    mine = [workload.get("axes", {}) for workload in schema.get("workloads", [])]
    found = []
    for workload in raw.get("workloads", []) if shared else []:
        other, speedup = workload.get("axes", {}), workload.get("speedup")
        if not isinstance(speedup, (int, float)):
            continue
        for axes in mine:
            gaps = [
                abs(math.log2(axes[name] / other[name]))
                for name in shared
                if _number(axes.get(name)) and _number(other.get(name)) and axes[name] > 0 and other[name] > 0
            ]
            if all(gap <= 0.5 for gap in gaps):
                found.append(speedup)
                break
    return found


def near_verdict(schema: dict, raw: dict) -> str:
    """`sizes_near` in words; '' for a kernel that stored nothing near the task's sizes."""
    stored = sizes_near(schema, raw)
    if not stored:
        return ""
    good = sum(1 for speedup in stored if speedup >= WON)
    span = f"{ratio(min(stored))}..{ratio(max(stored))}" if min(stored) != max(stored) else ratio(stored[0])
    if len(stored) == 1:
        return f"at its one size within half an octave of this task's it stored {span} over its baseline"
    return (
        f"at its {len(stored)} sizes within half an octave of this task's it stored {span} over its baseline, "
        f"{good} of them at {WON} or more"
    )


SAME_SIZE = 0.03  # octaves: two sizes within 2% are one size (m 335 and 336), a neighbour 6% away is not
# a text of the task's own design races where it stored 3% less time at the size: two stored runs of one code
# differ by 1-2%, and such a text differs from the task's in a row or a class at most
OWN_DESIGN_LOWER = 0.97


def lower_than_own(schema: dict, raw: dict) -> list[bool | None]:
    """Per workload of the task, for a kernel of the task's own shape and variant (one baseline, so stored times
    compare): whether the time the kernel stored at its nearest size is at least 2% under the time the task's own
    kernel stored there (at the task's workload within 2% of that size; two stored runs of one
    code differ by 1-2%). None where either time is not stored."""
    shared = [name for name in workload_ranges(schema) if name in workload_ranges(raw)]
    theirs = raw.get("workloads", [])
    flags: list[bool | None] = []
    for found in near_sizes(schema, raw):
        lower = None
        if found is not None and _number(theirs[found[0]].get("microseconds")):
            other = theirs[found[0]]
            best: tuple[float, float] | None = None
            for workload in schema.get("workloads", []):
                mine = workload.get("axes", {})
                gaps = [
                    abs(math.log2(mine[name] / other["axes"][name]))
                    for name in shared
                    if _number(mine.get(name))
                    and _number(other["axes"].get(name))
                    and mine[name] > 0
                    and other["axes"][name] > 0
                ]
                if (
                    gaps
                    and max(gaps) <= SAME_SIZE
                    and _number(workload.get("microseconds"))
                    and (best is None or sum(gaps) < best[0])
                ):
                    best = (sum(gaps), workload["microseconds"])
            if best is not None:
                lower = other["microseconds"] <= 0.98 * best[1]
        flags.append(lower)
    return flags


def times_beside_own(schema: dict, raw: dict, limit: int = 8, also: tuple[dict, ...] = ()) -> str:
    """For a kernel of the task's own shape and variant: its stored times at the sizes it shares with the task's
    own stored workloads (within 2%), beside the task's own; where they share none, beside the times the task's
    own text stored in its other definitions of this variant (`also`); '' when those share none either."""
    said = _times_beside(schema, raw, schema.get("workloads", []), limit, "kernel")
    if said or not also:
        return said
    twins = [workload for twin in also for workload in twin.get("workloads", [])]
    return _times_beside(schema, raw, twins, limit, "text (in another definition of it)")


def _times_beside(schema: dict, raw: dict, stored: list[dict], limit: int, what: str) -> str:
    """`raw`'s stored times beside those of `stored` (workloads of the task's own text) at the sizes both have."""
    shared = [name for name in workload_ranges(schema) if name in workload_ranges(raw)]
    pairs = []
    for other in raw.get("workloads", []) if shared else []:
        if not _number(other.get("microseconds")):
            continue
        best: tuple[float, float] | None = None
        for workload in stored:
            mine = workload.get("axes", {})
            gaps = [
                abs(math.log2(mine[name] / other["axes"][name]))
                for name in shared
                if _number(mine.get(name))
                and _number(other["axes"].get(name))
                and mine[name] > 0
                and other["axes"][name] > 0
            ]
            if (
                gaps
                and max(gaps) <= SAME_SIZE
                and _number(workload.get("microseconds"))
                and (best is None or sum(gaps) < best[0])
            ):
                best = (sum(gaps), workload["microseconds"])
        if best is not None:
            label = ", ".join(f"{name} {other['axes'][name]:g}" for name in shared)
            if best[0] > 0:
                label += " (this task's nearest size, within 2%)"
            pairs.append((label, other["microseconds"], best[1]))
    if not pairs:
        return ""
    lower = sum(1 for _, theirs, own in pairs if theirs < own)
    step = max(1, -(-len(pairs) // limit))
    shown = pairs[::step]
    if len(pairs) == 1:
        label, theirs, own = pairs[0]
        return (
            f"stored time beside this task's own {what}'s at the one size they share (one run each, in separate "
            "runs): "
            f"{label}: {theirs:g} against {own:g} us"
        )
    return (
        f"stored time beside this task's own {what}'s at the {len(pairs)} sizes they share (one run each, in "
        f"separate runs, whose baseline times can differ): lower at {lower} of them; "
        + "; ".join(f"{label}: {theirs:g} against {own:g} us" for label, theirs, own in shown)
    )


def same_text(lines: frozenset[str], known: frozenset[str]) -> bool:
    """Two source texts of one design: nine in ten of the longer one's lines are in the other."""
    return bool(lines and known) and len(lines & known) >= 0.9 * max(len(lines), len(known))


def text_key(raw: dict) -> str:
    """A kernel definition's source text, to tell two definitions of one text."""
    return json.dumps((raw.get("kernel") or {}).get("sources") or [], sort_keys=True)


def code_lines(raw: dict) -> frozenset[str]:
    """The lines of a kernel's sources that say something: stripped, no comment, longer than a bracket."""
    lines = set()
    for source in (raw.get("kernel") or {}).get("sources") or []:
        for line in str(source.get("content", "")).splitlines() if isinstance(source, dict) else []:
            line = line.strip()
            if len(line) > 12 and not line.startswith("#"):
                lines.add(line)
    return frozenset(lines)


def every_line(raw: dict) -> frozenset[str]:
    """Every line of a kernel's sources but blanks and comments, stripped: `_K = 3072` is a line here, and not in
    `code_lines`, which is for telling texts apart by their bulk."""
    lines = set()
    for source in (raw.get("kernel") or {}).get("sources") or []:
        for line in str(source.get("content", "")).splitlines() if isinstance(source, dict) else []:
            line = line.strip()
            if line and not line.startswith("#"):
                lines.add(line)
    return frozenset(lines)


def shared_lines(schema: dict, raw: dict) -> float:
    """The share of the task's own source lines that another kernel's sources hold: two texts of one design share
    most of them, whatever their definitions are named."""
    mine = code_lines(schema)
    return len(mine & code_lines(raw)) / len(mine) if mine else 0.0


def entry_lines(raw: dict) -> frozenset[str]:
    """The lines of the file a kernel's entry point is in (`kernel.py::run`); of all its sources when it has one
    file or names no entry."""
    kernel = raw.get("kernel") or {}
    name = str(kernel.get("entry_point", "")).split("::")[0]
    files = [
        source
        for source in kernel.get("sources") or []
        if isinstance(source, dict) and name and source.get("path") == name
    ]
    if (
        not files
        or sum(len(str(source.get("content", "")).splitlines()) for source in files) <= HOST_ENTRY_LINES
    ):
        return code_lines(raw)  # a host entry of a few lines: the design is in the files it calls
    return code_lines({"kernel": {"sources": files}})


def octs(distance: float) -> str:
    """A distance in octaves as printed: one decimal, two where one would read 0.0 for a shape that is not the
    task's (N 3584 beside N 3648 is 0.03)."""
    return f"{distance:.2f}" if 0 < distance < 0.05 else f"{distance:.1f}"


def share_of(value: float) -> str:
    """A share as printed, rounded down: 89.6% reads 89%, under the 90% line it is judged against."""
    return f"{math.floor(100 * value + 1e-9)}%"


def files_apart(schema: dict, raw: dict) -> tuple[int, int, bool]:
    """How many of a kernel's files differ from the task's files of the same path (or have none), of how many, and
    whether the file its entry point is in is one of them."""
    mine = {
        source.get("path"): source.get("content")
        for source in (schema.get("kernel") or {}).get("sources") or []
        if isinstance(source, dict)
    }
    theirs = [source for source in (raw.get("kernel") or {}).get("sources") or [] if isinstance(source, dict)]
    apart = [source.get("path") for source in theirs if mine.get(source.get("path")) != source.get("content")]
    entry = str((raw.get("kernel") or {}).get("entry_point", "")).split("::")[0]
    return len(apart), len(theirs), entry in apart


def other_plan(schema: dict, raw: dict) -> str:
    """What a text that shares nearly all of the task's lines but not its entry file is: the task's library files
    under another plan, or a text whose library files differ too."""
    apart, files, entry = files_apart(schema, raw)
    if apart <= 1 or not entry:
        return "the same library files under another plan or other tables"
    return (
        f"{apart} of its {files} files differ from this task's, the entry file and {apart - 1} of the library: "
        "another plan, and builders changed under it (diff those files before taking a line from it)"
    )


def held_by_own(schema: dict, raw: dict) -> float:
    """The share of the lines of a kernel's entry file that the task's entry file holds: a text nearly all of
    whose lines are in the task's is an earlier or smaller text of the task's design, whatever the task added."""
    theirs = entry_lines(raw)
    return len(theirs & entry_lines(schema)) / len(theirs) if theirs else 0.0


def flop_rate(raw: dict, workload: dict) -> float | None:
    """m x n x k (x batch) over the stored time, for a GEMM's workload: what two shapes' stored times compare by.
    None where an axis or the time is not stored."""
    axes = {**named_axes(raw), **workload.get("axes", {})}
    us = workload.get("microseconds")
    if not (_number(us) and us > 0 and all(_number(axes.get(name)) for name in ("m", "n", "k"))):
        return None
    return axes["m"] * axes["n"] * axes["k"] * (axes["batch"] if _number(axes.get("batch")) else 1) / us


def design_share(schema: dict, raw: dict) -> float:
    """The share of the lines of the task's entry file that another kernel's entry file holds. Texts of several
    files share their library files across designs (the stage builders of a MoE, the tile builders of a GEMM
    family): the entry file holds the plan, the tables and the fold, which is where two designs differ."""
    mine = entry_lines(schema)
    return len(mine & entry_lines(raw)) / len(mine) if mine else 0.0


_MAPPED_TEXTS: dict[str, dict[str, tuple[str, str]]] = {}
_MAPPED_LINES: dict[str, list[tuple[frozenset[str], tuple[str, str]]]] = {}
_MAPPED_FILES: dict[str, dict[str, tuple[str, str]]] = {}


def mapped_texts(root: Path) -> dict[str, tuple[str, str]]:
    """Per source text written as a whole kernel for a case page: its file under `sources/` beside this script, and the page.
    A delivered kernel is described by the page that carries its text; a page that only states its N and K may
    describe another text of the shape."""
    key = str(root)
    if key not in _MAPPED_TEXTS:
        found: dict[str, tuple[str, str]] = {}
        lines: list[tuple[frozenset[str], tuple[str, str]]] = []
        files: dict[str, tuple[str, str]] = {}
        try:
            table = book_sources.mapping()
        except book_sources.Unresolved:
            table = {}
        for page, entries in sorted(table.items()):
            for entry, record in sorted(entries.items()):
                try:
                    raw = json.loads(book_sources.located(root, record).read_text())
                except (OSError, ValueError):
                    continue
                folder = "" if "." in entry else "/"
                where = (
                    f"{(book_sources.DATA / 'sources').relative_to(REPOSITORY)}/{page}/{entry}{folder}",
                    f"cases/{page}.md",
                )
                found.setdefault(text_key(raw), where)
                if not record.get("source"):
                    lines.append((code_lines(raw), where))
                for source in raw.get("kernel", {}).get("sources") or []:
                    if isinstance(source, dict) and len(str(source.get("content", "")).splitlines()) > 40:
                        files.setdefault(str(source.get("content")), where)
                for source in raw.get("kernel", {}).get("sources") or [] if record.get("source") else []:
                    if (
                        source.get("path") == record["source"]
                    ):  # one file of the definition is what is carried
                        found.setdefault("file:" + str(source.get("content")), where)
        _MAPPED_TEXTS[key] = found
        _MAPPED_LINES[key] = lines
        _MAPPED_FILES[key] = files
    return _MAPPED_TEXTS[key]


def carried_files(root: Path, raw: dict) -> list[tuple[str, int, str]]:
    """The files of a definition that a whole kernel of a case page holds byte for byte: the file's path in the
    definition, its lines, and the carried kernel that holds it. For a text no page carries whole."""
    mapped_texts(root)
    table = _MAPPED_FILES.get(str(root), {})
    found = []
    for source in (raw.get("kernel") or {}).get("sources") or []:
        where = table.get(str(source.get("content"))) if isinstance(source, dict) else None
        if where:
            found.append(
                (str(source.get("path")), len(str(source.get("content", "")).splitlines()), where[0])
            )
    return found


def nearly_carried(root: Path, raw: dict) -> tuple[tuple[str, str], int, int] | None:
    """The whole kernel of a case page that holds all but a few (2%) of a definition's source lines: its file and
    page, how many of the definition's lines it lacks, and how many lines it has that the definition lacks."""
    mapped_texts(root)
    mine = code_lines(raw)
    best: tuple[tuple[str, str], int, int] | None = None
    for theirs, where in _MAPPED_LINES.get(str(root), []) if mine else []:
        lacking = len(mine - theirs)
        if theirs and lacking <= 0.02 * len(mine) and (best is None or lacking < best[1]):
            best = (where, lacking, len(theirs - mine))
    return best


HOST_ENTRY_LINES = 40  # a host entry beside a carried kernel file: the call, no kernel


def carried_text(root: Path, raw: dict) -> tuple[str, str] | None:
    """The file under `sources/` beside this script that is a kernel definition's text, and its page: its whole sources, or,
    where a page carries one file of a definition, that file beside sources of at most `HOST_ENTRY_LINES` lines."""
    table = mapped_texts(root)
    whole = table.get(text_key(raw))
    if whole:
        return whole
    sources = [s for s in (raw.get("kernel") or {}).get("sources") or [] if isinstance(s, dict)]
    for source in sources:
        where = table.get("file:" + str(source.get("content")))
        rest = sum(
            len(str(other.get("content", "")).splitlines()) for other in sources if other is not source
        )
        if where and rest <= HOST_ENTRY_LINES:
            return where
    return None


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


SIZE_AXES = ("batch", "m", "n_tokens")  # the axes the case pages give sizes in


def varying_values(raw: dict) -> tuple[str, list]:
    """The axis a schema's workloads are told apart by, and their values on it: of the axes that change between
    the workloads, the one the pages give sizes in (`SIZE_AXES`), else the first; the first varying axis when none
    changes."""
    varying = [name for name, axis in raw.get("axes", {}).items() if axis.get("type") != "const"]
    if not varying or not raw.get("workloads"):
        return "", []

    def values(name: str) -> list:
        return [workload["axes"].get(name) for workload in raw["workloads"]]

    moving = [name for name in varying if len({str(value) for value in values(name)}) > 1] or varying
    axis = next((name for name in SIZE_AXES if name in moving), moving[0])
    return axis, [value for value in values(axis) if isinstance(value, (int, float))]


WON = 1.05  # the speedup over the baseline from which the case pages count a size as won


def delivered_verdict(raw: dict) -> str:
    """What a delivered kernel's own file records: on how many of its workloads it reached `WON` over the baseline
    when it was delivered, the range, and where on its first varying axis it did and did not."""
    axis, _ = varying_values(raw)
    rows = [
        (w["axes"].get(axis), w["speedup"])
        for w in raw.get("workloads", [])
        if isinstance(w.get("speedup"), (int, float))
    ]
    if not rows:
        return ""
    good = [value for value, speedup in rows if speedup >= WON]
    weak = [value for value, speedup in rows if speedup < WON]

    def span(values):
        values = sorted(v for v in values if isinstance(v, (int, float)))
        return (
            f"{axis} {values[0]}..{values[-1]}"
            if len(values) > 1
            else (f"{axis} {values[0]}" if values else "")
        )

    text = (
        f"as delivered: {ratio(min(s for _, s in rows))}..{ratio(max(s for _, s in rows))} over the baseline, "
        f"{len(good)} of {len(rows)} workloads at {WON} or more"
    )
    if good and weak:
        numbers = [value for value in good + weak if isinstance(value, (int, float))]
        apart = len(numbers) == len(good) + len(weak) and (max(weak) < min(good) or max(good) < min(weak))
        text += (f" ({span(good)})" if apart else "") + f"; under {WON} at {len(weak)} within {span(weak)}"
    return text


def weak_runs(raw: dict) -> str:
    """The workloads a kernel's own file stores under `WON`, as runs along its first varying axis with the range each
    run stored: `batch 1..5 (5 sizes, 0.868..1.026), 8 (1.013), 86..122 (37 sizes, 0.84..1.028)`; '' when none."""
    axis, _ = varying_values(raw)
    rows = sorted(
        (w["axes"].get(axis), w["speedup"])
        for w in raw.get("workloads", [])
        if isinstance(w.get("speedup"), (int, float)) and isinstance(w["axes"].get(axis), (int, float))
    )
    runs: list[list[tuple[float, float]]] = [[]]
    for value, speedup in rows:
        if speedup < WON:
            runs[-1].append((value, speedup))
        elif runs[-1]:
            runs.append([])
    parts = [
        f"{run[0][0]}..{run[-1][0]} ({len(run)} sizes, {min(s for _, s in run):g}..{max(s for _, s in run):g})"
        if len(run) > 1
        else f"{run[0][0]} ({run[0][1]:g})"
        for run in runs
        if run
    ]
    return f"{axis} " + ", ".join(parts) if parts else ""


def clip(text: str, limit: int) -> str:
    """The text, cut at a word's end with an ellipsis when it is longer than `limit`."""
    if len(text) <= limit:
        return text
    return text[: limit - 3].rsplit(" ", 1)[0].rstrip(",;:") + "..."


DTYPE_WORDS = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "float8_e4m3fn": "fp8",
    "float8_e4m3": "fp8",
    "float8_e5m2": "fp8",
    "float4_e2m1": "mxfp4",
    "int8": "int8",
}


def counter_leads(page: dict, limit: int = 4) -> tuple[int, list[str]]:
    """The line `## Counter-signals` starts on in a case page, and the bold leads of its first bullets: where the
    page says which sizes its kernels are weak at, what they do there and what to try. (0, []) when it has none."""
    text = page.get("text") or Path(BOOK / page["path"]).read_text()
    lines = text.splitlines()
    start = next((index for index, line in enumerate(lines) if line.strip() == "## Counter-signals"), -1)
    if start < 0:
        return 0, []
    leads = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        found = re.match(r"- \*\*(.+?)\*\*", line)
        if found:
            leads.append(found.group(1).rstrip(".:"))
        if len(leads) == limit:
            break
    return start + 1, leads


def case_measured(page: dict, raw: dict) -> list[str]:
    """The `measured:` lines of a case page nearest to the task, at most two: by N and K where a line states them,
    else the lines that state the most of the task's axes with a word of the axis' name, then that hold the most of
    its axis values, then of its words (the words of its name that are no axis, and its outputs' dtypes as the book
    writes them: a task with an fp8 output gets the line about the fp8 output). What the page's kernel reached, at
    which sizes and on which workload, with what the page says the number is."""
    lines = re.findall(r'metric: ("[^"]*"|[^,}]*).*?value: "([^"]*)".*?workload: "([^"]*)"', page["front"])
    if not lines:
        return []
    axes = named_axes(raw)
    mine = {str(int(value)) for value in axes.values() if _number(value) and float(value).is_integer()}
    words = {word for word in raw.get("name", "").lower().split("_") if re.search(r"[a-z]", word)}
    words -= {part for name in raw.get("axes", {}) for part in name.lower().split("_")}
    outputs = [spec.get("dtype") for spec in raw.get("outputs", {}).values() if isinstance(spec, dict)]
    words |= {DTYPE_WORDS[dtype] for dtype in outputs if dtype in DTYPE_WORDS}

    def phrased(text: str) -> int:
        """How many of the task's axes the text states with a word of the axis' name: `inter 512`, `257 experts`.
        A bare number says less: 512 is an intermediate dim on one line and a token count on another."""
        count = 0
        for name, value in axes.items():
            if not (_number(value) and float(value).is_integer()):
                continue
            parts = "|".join(
                re.escape(part) for part in name.lower().split("_") if len(part) > 2 and part != "dim"
            )
            number = str(int(value))
            if parts and re.search(rf"\b(?:{parts})s?[ -]{number}\b|\b{number}[ -](?:{parts})s?\b", text):
                count += 1
        return count

    def other_value(text: str) -> int:
        """How many of the task's axes the text states with another value: `inter 384` for a task at inter 768."""
        count = 0
        for name, value in axes.items():
            if not (_number(value) and float(value).is_integer()):
                continue
            parts = "|".join(
                re.escape(part) for part in name.lower().split("_") if len(part) > 2 and part != "dim"
            )
            found = (
                re.findall(rf"\b(?:{parts})s?[ -](\d+)\b|\b(\d+)[ -](?:{parts})s?\b", text) if parts else []
            )
            numbers = {number for pair in found for number in pair if number}
            count += bool(numbers) and str(int(value)) not in numbers
        return count

    def gap(line: tuple[str, str, str]) -> tuple[float, int, int, int]:
        metric, value, workload = line
        named = len(mine & set(re.findall(r"\d+", workload)))
        said = len(words & set(re.findall(r"[a-z][a-z0-9]*", f"{metric} {value} {workload}".lower())))
        found = re.search(r"N (\d+) × K (\d+)", workload)
        if not found or "n" not in axes or "k" not in axes:
            return math.inf, other_value(workload.lower()) - phrased(workload.lower()), -named, -said
        octaves = abs(math.log2(axes["n"] / int(found.group(1)))) + abs(
            math.log2(axes["k"] / int(found.group(2)))
        )
        return octaves, 0, -named, -said

    def task_first(value: str) -> str:
        """A value of several parts (`8 tokens, no window: ...; 7 tokens, window 2047: ...`) with the parts whose
        heads state the most of the task first: the line is clipped, and the task's part is the one to read."""
        parts = value.split("; ")
        told = mine | set(re.findall(r"\d+", raw.get("name", "")))  # an attr the name spells: `max_q7`

        def stated(part: str) -> tuple[int, int]:
            head = part.split(":", 1)[0].lower()
            return phrased(head), len(told & set(re.findall(r"\d+", head)))

        top = max(stated(part) for part in parts)
        if len(parts) < 2 or top == (0, 0):
            return value
        return "; ".join(sorted(parts, key=lambda part: stated(part) != top))

    best = min(gap(line) for line in lines)
    texts = []
    chosen = [line for line in lines if gap(line) == best][:2]
    for metric, value, workload in chosen:
        value = task_first(value)
        where = re.search(r"N \d+ × K \d+", workload)
        apart = " (not this task's shape)" if 0 < gap((metric, value, workload))[0] < math.inf else ""
        on = f" at {where.group(0)}{apart}" if where else (f" on {workload}" if len(lines) > 1 else "")
        said = metric.strip('"')
        if said.startswith("the same"):  # of the page's line before it
            earlier = [m.strip('"') for m, _, _ in lines[: lines.index((metric, value, workload))]]
            base = next((m for m in reversed(earlier) if not m.startswith("the same")), "")
            if base:
                said = f"{base.split(',')[0]}{said[len('the same') :]}"
        texts.append(clip(f"measured{on}: {value}", 420) + (f" [{clip(said, 160)}]" if said else ""))
    return texts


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
            size_gap(schema, item[1]),
            str(item[2]),
        ),
    )[:top]


def empty_twins(schema: dict, root: Path) -> list[tuple[dict, Path]]:
    """Other definitions of the task's shape and variant that hold no kernel: tasks of the same shape at other
    sizes, nothing written and nothing stored."""
    mine, found = named_axes(schema), []
    for path in sorted(root.glob("aklr/**/impls/**/*.json")):
        try:
            raw = json.loads(path.read_text())
        except ValueError:
            continue
        if (
            raw.get("contract_id") == schema.get("contract_id")
            and not (raw.get("kernel") or {}).get("sources")
            and variant(raw) == variant(schema)
            and named_axes(raw) == mine
            and raw.get("workloads") != schema.get("workloads")
        ):
            found.append((raw, path))
    return found


def size_gap(schema: dict, raw: dict) -> float:
    """How far, in octaves, the kernel's nearest size is from a size of the task's, over the varying axes both have:
    among kernels of one shape with no size near the task's, the one delivered nearest comes first."""
    shared = [name for name in workload_ranges(schema) if name in workload_ranges(raw)]
    gaps = [
        sum(abs(math.log2(mine["axes"][name] / theirs["axes"][name])) for name in shared)
        for mine in schema.get("workloads", [])
        for theirs in raw.get("workloads", [])
        if shared
        and all(
            _number(mine.get("axes", {}).get(name))
            and _number(theirs.get("axes", {}).get(name))
            and mine["axes"][name] > 0
            and theirs["axes"][name] > 0
            for name in shared
        )
    ]
    return round(min(gaps), 2) if gaps else math.inf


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
    if theirs == "hsaco":
        fits = named_axes(raw) == named_axes(schema)
        return (
            "hsaco: precompiled code objects with no device source. "
            + (
                "Where its host entry takes this task's sizes (it may look its code objects up by exact size), run "
                "it as it is, as a second reference beside the baseline"
                if fits
                else "It is of another shape and cannot be rebuilt for this one: not a kernel to run on this task"
            )
            + "; what can be read is its host entry (the sizes it takes, each code object's grid and block)"
        )
    op = schema["contract_id"].split("@")[0]
    page = next((page for word, page in LANGUAGE_PAGES if word in op.split("_")), "flydsl/SKILL.md")
    return (
        f"{theirs}: another language than this task's ({mine}). Take its launch decomposition and its per-size "
        f"choices (for a MoE its sort and quantizers too); the kernel bodies are rewritten"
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
    cases/<page>.json the contracts it is written for and patterns over the names of the kernels it covers."""
    pages = []
    legacy = HERE / "case_kernels.json"  # the one table of a book that has not moved to a file per page
    table = json.loads(legacy.read_text()) if legacy.is_file() else {}
    for mapped in sorted((HERE / "cases").glob("*.json")):
        try:
            record = json.loads(mapped.read_text())
        except ValueError as error:
            raise SystemExit(f"cases/{mapped.name}: not valid JSON: {error}") from None
        if "contracts" in record or "kernels" in record:
            table[mapped.stem] = record
    for path in sorted((BOOK / "cases").glob("*.md")):
        text = path.read_text()
        front = text.split("\n---", 1)[0]
        if not text.startswith("---") or "\nkind: case" not in front:
            continue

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
                "text": text,
                "title": field("title").strip('"'),
                "ops": listed("ops"),
                "dtypes": listed("dtypes"),
                "regimes": field("regimes").strip("[]").replace('"', ""),
                "flydsl": bool(field("flydsl")),
                "pins": {pin for pin in ("flydsl", "triton", "hip") if field(pin)},
                "code": len(re.findall(r"^### \d+\. ", text, re.MULTILINE)),
                "contracts": table.get(path.stem, {}).get("contracts", []),
                "kernels": table.get(path.stem, {}).get("kernels", []),
            }
        )
    return pages


IMPORTED = (
    (
        "Gluon",
        re.compile(
            r"^\s*(?:from|import)\s+\S*gluon|^\s*from\s+triton\S*\s+import\s.*\bgluon\b", re.MULTILINE
        ),
    ),
    ("Triton", re.compile(r"^\s*(?:from|import)\s+triton\b", re.MULTILINE)),
    ("FlyDSL", re.compile(r"^\s*(?:from|import)\s+flydsl\b", re.MULTILINE)),
)


def case_sources(page: dict) -> list[tuple[str, str, str, str]]:
    """The whole kernels written for a case page under sources/<page>/ beside this script: each file, or folder for a
    kernel of several files, as its path from the repository's root, the language it is written in (read from its import lines) with its number of
    lines, what the page's table says it is, and the kernel definition it is written from (a path from the
    checkout's root; empty for a committed file). The kernels a page maps are written first, each time, from the
    kernel definitions cases/<page>.json names (book_sources.py): git keeps no copy of them, a
    copy written earlier may be of a kernel delivered anew since, and what else an earlier run left in the folder is
    removed. A cache or a hidden file in a committed folder is not listed."""
    folder = book_sources.DATA / "sources" / page["stem"]
    try:
        book_sources.write(page["stem"])
    except book_sources.Unresolved as error:
        print(f"sources/{page['stem']}/ is not all written: {error}", file=sys.stderr)
    try:
        mapped = book_sources.mapping().get(page["stem"], {})
    except book_sources.Unresolved:
        mapped = {}
    try:
        root = repository_root()
    except SystemExit:
        root = None
    what: dict[str, str] = {}
    for first, second in re.findall(r"^\|([^|\n]*)\|([^|\n]*)\|", page["text"], re.MULTILINE):
        for name in re.findall(r"`(kernel_\w+(?:\.py|/))`", first):
            what.setdefault(name.rstrip("/"), second.strip())
    found = []
    for entry in sorted(folder.iterdir()) if folder.is_dir() else []:
        if entry.name.startswith((".", "__")):
            continue
        files = [entry]
        if entry.is_dir():
            files = sorted(f for f in entry.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
        text = "\n".join(path.read_text(errors="replace") for path in files)
        if any(path.suffix in (".hip", ".cpp", ".h") for path in files):
            language = "HIP"
        else:
            language = next((name for name, imported in IMPORTED if imported.search(text)), "Python")
        lines = sum(len(path.read_text(errors="replace").splitlines()) for path in files)
        size = f"{lines} lines" + (f" in {len(files)} files" if len(files) > 1 else "")
        path = entry.relative_to(REPOSITORY).as_posix() + ("/" if entry.is_dir() else "")
        record = mapped.get(entry.name)
        definition = book_sources.definition_path(root, record) if record and root else ""
        found.append((path, f"{language}, {size}", what.get(entry.name, ""), definition))
    return found


def kernel_relation(
    schema: dict, schema_path: Path, root: Path, definition: str, delivered: dict[str, dict] | None = None
) -> str:
    """What a whole kernel is to the task, from the definition it is written from: the task's own kernel (the same
    file, or the same sources); a kernel of another op its page also covers; else how far its shape is from the
    task's, how many of the task's workloads it was built near, and what it stored. Nothing for a committed file."""
    if not definition:
        return ""
    path = root / definition
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return ""
    sources = (schema.get("kernel") or {}).get("sources")
    if path.resolve() == schema_path.resolve() or (
        sources and (raw.get("kernel") or {}).get("sources") == sources
    ):
        return "this task's own kernel"
    # the text may be delivered for the task's op at a nearer shape than the definition the page maps
    mapped = raw
    raw = (delivered or {}).get(text_key(raw), raw)
    nearer = (
        "in the delivery of this text nearest this task (the file's own definition is of another shape): "
        if named_axes(raw) != named_axes(mapped)
        else ""
    )
    share = shared_lines(schema, raw)
    mine = code_lines(schema)
    design = design_share(schema, raw)
    if share >= 0.97 and mine and len(code_lines(raw) & mine) >= 0.97 * len(code_lines(raw)):
        if design >= 0.9:
            ours, theirs = every_line(schema), every_line(raw)
            only = sorted(
                theirs - ours, key=len
            )  # the file's lines the task's text does not have, shortest first
            literal = next((line for line in only if re.match(r"_?[A-Z][A-Z0-9_]* = \S+$", line)), "")
            same_shape = named_axes(raw) == named_axes(schema)
            return (
                f"this task's own kernel but for {len(ours - theirs)} of its {len(ours)} lines (blanks and "
                "comments left out)"
                + (
                    ": delivered for this task's shape too (what differs is in those lines, not the shape)"
                    if same_shape
                    else (
                        f", `{literal}` among the file's: its constants are another shape's, change them before "
                        "it runs on this task"
                        if literal
                        else ""
                    )
                )
            )
        return (
            f"shares {share_of(share)} of this task's source lines and {share_of(design)} of the lines of its "
            f"entry file (the plan, the tables, the fold): {other_plan(schema, raw)}"
        )
    sibling = f"; shares {share_of(share)} of this task's source lines" if share >= 0.5 else ""
    theirs_lines = code_lines(raw)
    if not sibling and mine and theirs_lines and len(theirs_lines & mine) >= 0.5 * len(theirs_lines):
        # a smaller text most of which the task's holds: the design the task's was built from, or a part of it
        sibling = f"; {share_of(len(theirs_lines & mine) / len(theirs_lines))} of its source lines are in this task's text"
    if raw.get("contract_id") != schema.get("contract_id"):
        theirs = named_axes(raw)
        told = [
            f"{name} {theirs[name]:g}" + ("" if theirs[name] == value else f" (this task: {value:g})")
            for name, value in named_axes(schema).items()
            if _number(value) and _number(theirs.get(name))
        ]
        span = workload_span(raw)
        parts = Path(definition).parts
        plugin = parts[2] if parts[:2] == ("aklr", "plugins") and len(parts) > 2 else ""
        try:
            own_parts = schema_path.resolve().relative_to(root.resolve()).parts
        except ValueError:
            own_parts = ()
        elsewhere = (
            f", {plugin}'s"
            if plugin and own_parts[:2] == ("aklr", "plugins") and own_parts[2] != plugin
            else ""
        )
        mine_attrs, their_attrs = schema.get("attrs", {}), raw.get("attrs", {})
        attrs = [
            f"{name} {their_attrs[name]} (this task: {mine_attrs[name]})"
            for name in sorted(set(mine_attrs) & set(their_attrs))
            if mine_attrs[name] != their_attrs[name]
        ][:3]
        return (
            f"of another op this page covers ({str(raw.get('contract_id', '')).split('@')[0]}{elsewhere})"
            + (f": {', '.join(told)}" if told else "")
            + (f"; attrs that differ: {', '.join(attrs)}" if attrs else "")
            + (f"; {span}" if span else "")
            + sibling
        )
    mine = named_axes(schema)
    distance = octaves(mine, named_axes(raw))
    differs = [f"{name} {value}" for name, value in named_axes(raw).items() if mine.get(name) != value]
    inside, of = coverage(schema, raw)
    near = nearer + (
        "this task's shape" if not differs else f"{octs(distance)} octaves from this task's shape"
    )
    if differs:
        near += f" ({', '.join(differs[:5])})"
    if variant(raw) != variant(schema):
        near += ", another variant of the op"
    verdict = near_verdict(schema, raw) or delivered_verdict(raw)
    return (
        f"{near}; sizes of its own near {inside} of this task's {of} workloads"
        + (f"; {verdict}" if verdict else "")
        + sibling
    )


REGIME_WORDS = {"m": r"\bM", "n_tokens": r"\btokens", "batch": r"\bbatch"}


def outside_regimes(regimes: str, schema: dict) -> str:
    """The task's sizes that lie outside the size ranges a page's regimes state (``M 1-384, M 893-16384``), in
    words; '' when the regimes do not state the task's size axis or hold every size."""
    axis, sizes = varying_values(schema)
    word = REGIME_WORDS.get(axis)
    spans = (
        [
            (int(low), int(high or low))
            for low, high in re.findall(word + r"\s*(\d+)(?:\s*[-–]\s*(\d+))?", str(regimes))
        ]
        if word
        else []
    )
    outside = sorted(
        {size for size in sizes if _number(size) and not any(low <= size <= high for low, high in spans)}
    )
    if not spans or not outside:
        return ""
    span = f"{outside[0]:g}..{outside[-1]:g}" if len(outside) > 1 else f"{outside[0]:g}"
    return f" (this task's {axis} {span}, {len(outside)} of its sizes, lie outside these: see `## Counter-signals`)"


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
    note = "no cases/<page>.json names its contracts; " + (
        f"numbers in its title equal this task's {', '.join(hits)} (a match of digits: read the title)"
        if hits
        else "none of this task's axis values is in its title"
    )
    return False, 20.0 + len(axes) - len(hits), note


def covered_fit(
    raw: dict, page: dict, delivered: list[tuple[float, dict, Path]]
) -> tuple[bool, float, str] | None:
    """The fit of a page written for the schema's op at other shapes, by the nearest delivered kernel the page covers
    (`delivered`: the op's kernels with their distances, as `nearest_kernels` gives them): one of the task's variant
    before one of another, then the fewer octaves. None when the page covers none of them."""
    mine = variant(raw)
    near = [
        (variant(kernel) != mine, distance)
        for distance, kernel, _ in delivered
        if any(fnmatch.fnmatchcase(kernel.get("name", ""), pattern) for pattern in page["kernels"])
    ]
    if not near:
        return None
    other, distance = min(near)
    return (
        False,
        (5.0 if other else 0.0) + min(distance, 4.9),
        f"written for this op at other shapes: the nearest kernel it covers is {distance:.1f} octaves from this task"
        + (", in another variant of the op" if other else ""),
    )


_PAGE_VARIANTS: dict[str, frozenset[str]] = {}


def page_variants(stem: str) -> frozenset[str]:
    """The variants of the op (`variant`) that a case page's mapped whole kernels are of; empty when it maps none
    or the checkout cannot be read."""
    if stem not in _PAGE_VARIANTS:
        found = set()
        try:
            entries = book_sources.mapping().get(stem, {})
            root = repository_root()
            for record in entries.values():
                found.add(variant(json.loads(book_sources.located(root, record).read_text())))
        except (book_sources.Unresolved, OSError, ValueError, SystemExit):
            found = set()
        _PAGE_VARIANTS[stem] = frozenset(found)
    return _PAGE_VARIANTS[stem]


CARRIER_NOTE = (
    "written for another op, and it carries a kernel that is this shape's text but for a few lines: its sizes and "
    "stored values there are that op's, on that op's baseline"
)


def carrying_pages(root: Path, raw: dict) -> set[str]:
    """The case pages that carry, as a whole kernel, a text holding all but 2% of a definition's source lines."""
    mapped_texts(root)
    mine = code_lines(raw)
    return {
        where[1].split("/")[-1][:-3]
        for theirs, where in _MAPPED_LINES.get(str(root), [])
        if mine and theirs and len(mine - theirs) <= 0.02 * len(mine)
    }


_PAGE_OPS: dict[str, frozenset[str]] = {}


def page_ops(page: dict) -> frozenset[str]:
    """The ops a case page is about: the contracts its mapping file declares, and those of the kernel definitions it
    maps as whole kernels. Empty where it says neither."""
    if page["stem"] not in _PAGE_OPS:
        ops = {str(name).split("@")[0] for name in page.get("contracts") or []}
        try:
            mapped = book_sources.mapping().get(page["stem"], {})
        except book_sources.Unresolved:
            mapped = {}
        for entry in mapped.values():
            try:
                path = book_sources.located(BOOK.parents[2], entry or {})
                contract = json.loads(path.read_text()).get("contract_id", "")
            except (OSError, ValueError):
                contract = ""
            if contract:
                ops.add(contract.split("@")[0])
        _PAGE_OPS[page["stem"]] = frozenset(ops)
    return _PAGE_OPS[page["stem"]]


def nearest_cases(
    raw: dict,
    top: int,
    delivered: list[tuple[float, dict, Path]] | None = None,
    carriers: frozenset[str] = frozenset(),
) -> list[tuple[dict, bool, str]]:
    """The case pages about the schema's op: those written for the op itself first, among them the pages that state
    this shape, then those of the task's variant, then those with kernels in the task's language (FlyDSL where the
    schema names none), then the nearest stated shapes; pages of related ops last. A page that states the shape is
    listed whatever its rank and its language: `top` cuts the others. With `delivered`, the op's delivered kernels
    and their distances, a page written for the op at other shapes is as near as the nearest kernel it covers
    (`covered_fit`); without, such pages are all equally near."""
    language = (raw.get("kernel") or {}).get("language") or "flydsl"
    pin = "hip" if language == "hsaco" else language
    found = []
    for page in case_pages():
        fit = case_fit(raw, page)
        if (
            fit is not None
            and fit[0]
            and raw.get("name")
            and str(raw.get("contract_id", "")).startswith("gemm")
        ):
            kinds = page_variants(page["stem"])
            if kinds and variant(raw) not in kinds:
                # the page states this N and K, for kernels that read another layout
                fit = (
                    False,
                    5.0,
                    f"states this N and K for another variant of the op ({', '.join(sorted(kinds))})",
                )
        if fit is not None and delivered and fit[0] and fit[1] == -1.0:
            # the task's name fits the page's kernel names; the kernels it covers may all be of other shapes
            near = [
                distance
                for distance, kernel, _ in delivered
                if any(fnmatch.fnmatchcase(kernel.get("name", ""), pattern) for pattern in page["kernels"])
            ]
            if near and min(near) > 0 and not (raw.get("kernel") or {}).get("sources"):
                fit = (
                    True,
                    -1.0,
                    "written for this op; no kernel it covers has this task's shape (the nearest is "
                    f"{min(near):.1f} octaves away): its `## Applies when` says which sizes it has times for",
                )
        if fit is not None and delivered and not fit[0] and fit[1] == 0.0:
            # a page that covers no delivered kernel: after the pages of the task's variant, before the others
            fit = covered_fit(raw, page, delivered) or (False, 4.95, fit[2])
        if fit is not None:
            other = 5.0 <= fit[1] < 10.0  # a page of another variant of the op (`covered_fit`)
            mine = pin in page.get("pins", {"flydsl"} if page.get("flydsl") else set())
            # a page about other ops only (its contracts and the kernels it maps), after the pages of this op
            ops = page_ops(page)
            foreign = bool(ops) and str(raw.get("contract_id", "")).split("@")[0] not in ops
            found.append(
                (
                    fit[1] >= 10.0,
                    not fit[0],
                    other or foreign,
                    not mine,
                    fit[1],
                    page["stem"],
                    page,
                    fit[0],
                    fit[2],
                )
            )
    if not found:
        # no page shares a word with the op's name: the pages of its family (the schema's `op_type`), those whose
        # names share the most words with the op's first
        family = str(raw.get("op_type", ""))
        words = set(raw["contract_id"].split("@")[0].split("_"))
        for page in case_pages():
            if family and any(case_op in family.split("_") for case_op in page.get("ops", [])):
                # the words of the op's name in the page's name, then in its title; the task's axis values in
                # its title (a tie on one shared word would leave the order to the alphabet)
                title = page.get("title", "").lower()
                values = {
                    str(int(value))
                    for value in named_axes(raw).values()
                    if _number(value) and float(value).is_integer()
                }
                shared = (
                    len(words & set(page["stem"].split("_")))
                    + 0.5 * len(words & set(re.findall(r"[a-z0-9]+", title)))
                    + 0.5 * len(values & set(re.findall(r"\d+", title)))
                )
                note = (
                    f"written for another op ({', '.join(page.get('contracts', []))}) of this op's family "
                    f"({family}): a related structure to read for ideas, none of this op's kernels"
                )
                found.append((True, True, False, False, 15.0 - shared, page["stem"], page, False, note))
    # the case pages that a page stating this shape names, in its order: its author's nearest structures. They
    # come after the pages of the op and before the pages that only share a word of its name.
    named: list[str] = []
    for item in found:
        if item[7]:
            for stem in re.findall(r"(?:\(|/|`)([a-z0-9_]+)\.md", item[6].get("text", "")):
                if stem != item[5] and stem not in named:
                    named.append(stem)
    listed = {item[5] for item in found}
    for page in case_pages() if named else []:
        if page["stem"] in named and page["stem"] not in listed:
            note = "of another op: a page above links it (a neighbour in the pipeline, or a design it sets apart)"
            found.append((True, True, False, False, 10.0, page["stem"], page, False, note))
    # a page of another op that carries a kernel of this task's shape (one text delivered under two ops): what it
    # stores there is on that op's sizes and baseline
    listed = {item[5] for item in found}
    for page in case_pages() if carriers else []:
        if page["stem"] in carriers and page["stem"] not in listed:
            found.append((True, True, False, False, 10.0, page["stem"], page, False, ""))
    found = [(*item[:8], CARRIER_NOTE) if item[0] and item[5] in carriers else item for item in found]

    def order(item: tuple) -> tuple:
        other_op = item[0]
        near = named.index(item[5]) if other_op and item[5] in named else len(named)
        return (other_op, not (other_op and item[5] in carriers), near, *item[1:6])

    ranked = sorted(found, key=order)
    keep = max(top, sum(1 for item in ranked if item[7]))
    listing = []
    for other_op, *_, page, states, note in ranked[:keep]:
        if other_op and page["stem"] in named and "a page above links it" not in note:
            note += "; a page above links it"
        listing.append((page, states, note))
    return listing


def case_of(raw: dict) -> str:
    """The case page that states a delivered kernel's own shape, or '' when none does."""
    return next((page["path"] for page, states, _ in nearest_cases(raw, 3) if states), "")


def aiter_kernels(op: str) -> list[tuple[dict, bool]]:
    """aiter's own kernels the book names for ``op`` (analysis/aiter_kernels.json), each with whether the file exists
    in the aiter this Python imports (True when no aiter is importable: nothing to check against)."""
    table = json.loads((BOOK / "analysis" / "aiter_kernels.json").read_text())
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
    table = json.loads((BOOK / "analysis" / "aiter_kernels.json").read_text())
    return [
        entry
        for key, entries in table.items()
        if "*" in key and fnmatch.fnmatchcase(op, key)
        for entry in entries
    ]


PLACE_NAMES = {
    "heads": "n_heads",
    "experts": "n_experts",
    "n_queries": "n_tokens",
}  # a place's name of an axis
# a MoE shape written short in a place's label: experts, model dim, inter dim, top-k
SHORT_AXES = {
    "E": "n_experts",
    "G": "n_experts",
    "d": "model_dim",
    "i": "inter_dim",
    "inter": "inter_dim",
    "top": "topk",
}


def nearest_points(
    places: list[dict], op: str, family: str = ""
) -> list[tuple[float, str, list[tuple[float, dict]]]]:
    """The measured comparisons of the op by decision: (distance of its nearest place to the task, decision, its
    places nearest first), decisions nearest first. A place recorded under the op's name without a model's or a
    caller's prefix counts as the op's, and a name is compared without its underscores (`rms_norm` is `rmsnorm`).
    When nothing is recorded under the op's name, the places recorded under its family's (the schema's `op_type`)
    stand in. Probe kernels are left out: `roofline.py` carries their floors."""
    file = HERE / "points.jsonl"
    by_decision: dict[str, list[tuple[float, dict]]] = {}
    if not file.exists():
        return []

    def plain(name: str) -> str:
        return name.replace("_", "")

    points = [json.loads(line) for line in file.read_text().splitlines()]
    points = [p for p in points if p.get("decision")]  # a probe's point informs no decision
    # the same op under a model's or a caller's name
    related = [p for p in points if plain(p["op"]) == plain(op) or op.endswith("_" + p["op"])]
    if not related and family:
        related = [p for p in points if plain(p["op"]) == plain(family)]
    if not related and "_" in op:
        # `situv2_a4w4_moe`: the comparisons of the layer may be recorded under the family's fused op
        tail = op.rsplit("_", 1)[1]
        related = [p for p in points if len(tail) > 2 and p["op"].rsplit("_", 1)[-1] == tail]
    names = [key for key in places[0] if key != "op"] if places else []
    for point in related:
        label = point["place"].get("kernel")
        if isinstance(
            label, str
        ):  # `..._model_dim7168_n_experts384_topk6_inter_dim384`: the axes are in the name
            told = {
                name: int(found.group(1))
                for name in names
                if name not in point["place"]
                for found in [re.search(rf"(?:^|_){re.escape(name)}(\d+)(?:_|$)", label)]
                if found
            }
            if told:
                point["place"] = {**point["place"], **told}
        for key in ("kernel", "shape"):  # `E513_d4096_i512_top11`, `situv2 E896 top16 inter384`
            short = point["place"].get(key)
            found = (
                {
                    SHORT_AXES[prefix]: int(digits)
                    for prefix, digits in re.findall(r"(?:^|[ _])(E|G|d|i|inter|top)(\d+)(?=[ _]|$)", short)
                    if SHORT_AXES[prefix] in names and SHORT_AXES[prefix] not in point["place"]
                }
                if isinstance(short, str)
                else {}
            )
            if len(found) >= 2:
                point["place"] = {**point["place"], **found}
        renamed = {
            PLACE_NAMES[key]: value
            for key, value in point["place"].items()
            if key in PLACE_NAMES and PLACE_NAMES[key] in names and PLACE_NAMES[key] not in point["place"]
        }
        if renamed:
            point["place"] = {**point["place"], **renamed}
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
    included), not the first few of the nearest: a comparison measured along m can change sign along it. The place
    nearest to the task is always among them."""
    if len(items) <= count:
        return items
    nearest = min(items, key=lambda item: item[0])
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
    chosen = [ordered[i] for i in picks]
    return (
        chosen if any(item is nearest for item in chosen) else sorted([*chosen, nearest], key=ordered.index)
    )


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
        if axis and len(numeric[axis]) < 2:
            # no number moves between the places: a named setting does (a page layout, a variant)
            named: dict[str, set] = {}
            for places in sides.values():
                for place in places:
                    for key, value in place.items():
                        if key != "op" and isinstance(value, str):
                            named.setdefault(key, set()).add(value)
            moving = [key for key, values in named.items() if len(values) > 1]
            axis = max(moving, key=lambda key: len(named[key])) if moving else ""
        parts = []
        for label, places in sides.items():
            values = sorted({place[axis] for place in places if axis in place})
            where = (
                (f"{axis} {values[0]}" + (f"..{values[-1]}" if len(values) > 1 else ""))
                if values
                else "some places"
            )
            parts.append(f'"{label}" at {where} ({len(places)} place{"s" if len(places) > 1 else ""})')
        between = (
            "between two of the arms raced (the lines above have the others) " if len(by_pair) > 1 else ""
        )
        return f"{between}the winner changes along " + (axis or "the places") + ": " + "; ".join(parts)
    return ""


def fastest_along(items: list[tuple[float, dict]]) -> str:
    """Where one arm was raced against several others at each place (the kernel's own pick against two, four and
    eight splits), the fastest of them per place along the axis the places differ on most; '' when no place has
    such a set. A pair of arms read alone would name the winner of that pair, not the fastest arm."""
    numeric: dict[str, set] = {}
    for _, point in items:
        for key, value in point["place"].items():
            if key != "op" and isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric.setdefault(key, set()).add(value)
    if not numeric:
        return ""
    axis = max(numeric, key=lambda key: len(numeric[key]))
    at: dict[float, list[dict]] = {}
    for _, point in items:
        if axis in point["place"]:
            at.setdefault(point["place"][axis], []).append(point)
    parts = []
    for value in sorted(at):
        points = at[value]
        common = set(points[0]["labels"]).intersection(*(point["labels"] for point in points[1:]))
        if len(points) < 2 or len(common) != 1:
            continue
        hub = common.pop()
        if all(point["winner"] == "tie" for point in points):
            parts.append(f"{axis} {value:g}: no difference")
            continue
        best, least = hub, 1.0  # an arm's time over the hub's
        level = []  # the arms that tied the hub
        for point in points:
            other = point["labels"][1] if point["labels"][0] == hub else point["labels"][0]
            ratio = point["ratio"] if point["labels"][0] == hub else 1 / point["ratio"]
            if point["winner"] == "tie":
                level.append(other)
            elif ratio < least:
                best, least = other, ratio
        gain = f', {100 * (1 / least - 1):.1f}% faster than "{hub}"' if best != hub else ""
        if best == hub and level:
            gain = " (no difference from " + ", ".join(f'"{other}"' for other in sorted(set(level))) + ")"
        elif level and 1 / least - 1 < 0.03:
            # a small lead over an arm that another arm tied: the three are not told apart at this place
            gain += " (a small gap, and " + ", ".join(f'"{other}"' for other in sorted(set(level)))
            gain += f' read no difference from "{hub}")'
        parts.append(f'{axis} {value:g}: "{best}"{gain}')
    if len(parts) < 2:
        return ""
    return "the fastest of the arms raced at each place: " + "; ".join(parts)


def outcome(point: dict) -> str:
    """Who won a measured comparison and by how much, in words."""
    a, b = point["labels"]
    if a == b:  # two arms recorded under one label: the page says which two
        a, b = f"{a} (the first of two the page times under this label)", f"{b} (the second)"
    if point["winner"] == "tie":
        return f'no difference between "{a}" and "{b}"'
    winner, loser = (a, b) if point["winner"] == "a" else (b, a)
    gain = point["ratio"] - 1 if point["winner"] == "a" else 1 / point["ratio"] - 1
    sizes = [re.fullmatch(r"(\w+)=(\S+)", label) for label in point["labels"]]
    if all(sizes) and sizes[0].group(1) == sizes[1].group(1):  # two sizes of one kernel, not two candidates
        return (
            f'"{loser}" takes {100 * gain:.1f}% longer than "{winner}" (the time along {sizes[0].group(1)}, not a '
            "choice between two kernels)"
        )
    small = " (a small gap: it can differ by GPU, time it at your shape)" if gain < 0.05 else ""
    less = f" ({100 * gain / (1 + gain):.1f}% less time)" if gain >= 0.1 else ""
    return f'"{winner}" {100 * gain:.1f}% faster{less} than "{loser}"{small}'


DEFAULT_DECISIONS = 20
FULL_LEVERS = 8  # the op's levers listed place by place; the next ones get one line each


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("schema", type=Path)
    parser.add_argument("--times", type=Path)
    parser.add_argument("--top", type=int, default=5, help="how many delivered kernels to list")
    parser.add_argument("--cases", type=int, default=5, help="how many case pages to list")
    parser.add_argument(
        "--within", type=float, default=2.0, help="how near a measured place must be, in octaves"
    )
    parser.add_argument("--decisions", type=int, default=DEFAULT_DECISIONS, help="how many decisions to list")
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
    order = [labels[row["workload"]] for row in rows]

    def runs(names: list[str]) -> str:
        """Workload labels in the table's order, a run of neighbours as its two ends: `m=1..m=64, m=512`."""
        if len(names) == len(order) and len(order) > 3:
            return f"every workload ({order[0]}..{order[-1]})"
        chosen, parts = set(names), []
        for index, name in enumerate(order):
            if name in chosen:
                if parts and parts[-1][1] == index - 1:
                    parts[-1][1:] = [index, name]
                else:
                    parts.append([name, index, name])
        return ", ".join(first if first == last else f"{first}..{last}" for first, _, last in parts)

    by_cause: dict[str, list[str]] = {}
    for row in rows:
        by_cause.setdefault(row["set_by"].split(";")[0], []).append(labels[row["workload"]])
    if has_floor:
        for cause, names in by_cause.items():
            print(f"- the floor is set by {cause} at: {runs(names)}")
        outside: dict[str, list[str]] = {}
        for row in rows:
            if row.get("extrapolated"):
                outside.setdefault(row["extrapolated"], []).append(labels[row["workload"]])
        if outside:
            print(
                "- extrapolated at: "
                + "; ".join(f"{runs(names)} ({why})" for why, names in outside.items())
                + ": there the floor is an estimate; do not rank workloads by attainment across the edge of the fit"
            )
        above = [labels[row["workload"]] for row in rows if "the formula reads higher" in row["set_by"]]
        if above:
            print(
                f"- the law reads below the formula at: {runs(above)}: the law has no term for what grows "
                "there (compute, heads); attainment against the law overstates the headroom"
            )
        if rows[0]["floor_is"] == "formula, not probed":
            print(
                "- this op was not probed: the floor is the formula, never under the timer's cost of one kernel, an "
                "estimate at every workload. Rank the workloads by kernel time over that floor and spend the rounds "
                "where the ratio is largest"
            )
        stored = [w.get("microseconds") for w in schema.get("workloads", [])]
        if len(stored) == len(rows) and all(isinstance(value, (int, float)) for value in stored):
            speedups = [w.get("speedup") for w in schema.get("workloads", [])]
            over = sorted(
                (
                    (
                        not (isinstance(speedup, (int, float)) and speedup < WON),
                        -value / max(row["floor_us"], row["formula_us"]),
                        labels[row["workload"]],
                        f" ({speedup:g})" if isinstance(speedup, (int, float)) else "",
                    )
                    for value, speedup, row in zip(stored, speedups, rows, strict=True)
                )
            )
            weak = sum(1 for served, *_ in over if not served)
            print(
                "- this task's own kernel, stored time over the larger of floor and formula (its stored speedup "
                f"over the baseline): the sizes stored under {WON} first (there the baseline keeps the call: a "
                f"kernel is used at a size only where it stored {WON} or more)"
                + (f" ({weak} of {len(over)})" if weak else " (none)")
                + ", then the others, each group largest first: "
                + ", ".join(f"{name} {-ratio:.2f}{speedup}" for _, ratio, name, speedup in over[:12])
                + (f" ... {over[-1][2]} {-over[-1][1]:.2f}{over[-1][3]}" if len(over) > 12 else "")
                + ". The ratio says where time is left, and where the floor is the timer's cost of one kernel it "
                "only grows with the size: there the stored speedup and the times of part 4 say more"
                + (
                    f". Where compute sets the floor it is computed at {roofline.BF16_FLOPS / 1e12:.0f} TF/s; "
                    "roofline.py notes that a whole bf16 GEMM has reached 1476-1512 TF/s (a note, with "
                    "no evidence line): the last tenth or so over a compute floor may not be time left"
                    if op.startswith(("gemm", "bmm"))
                    and any(str(row.get("set_by", "")).startswith("compute") for row in rows)
                    else ""
                )
            )
    else:
        print(
            "- no floor for this op: do not compute attainment from the table above. Time the baseline, the "
            "kernels of part 3 (where it lists any) and, where you write one, a probe that only reads the bytes "
            "the call touches, at your shape, and judge each workload against the fastest of them"
        )
        stored = [
            (labels[row["workload"]], w.get("microseconds"), w.get("speedup"))
            for w, row in zip(schema.get("workloads", []), rows, strict=False)
        ]
        if "moe" in op:
            print(
                "- for a fused MoE the op's index estimates a call from the touched experts' weights and the "
                "launches: `moe/INDEX.md` § Bottleneck by regime"
            )
        if not any(isinstance(us, (int, float)) for _, us, _ in stored):
            print(
                "- this task stores no time yet: the first numbers of the run are the baseline's and the first "
                "kernel's, timed per workload on one ruler"
            )
        if len(stored) == len(rows) and all(isinstance(us, (int, float)) for _, us, _ in stored):
            if len(stored) <= 16:
                print(
                    "- this task's own kernel, stored time in us (stored speedup over the baseline): "
                    + ", ".join(
                        f"{name} {us:g}" + (f" ({speedup:g})" if isinstance(speedup, (int, float)) else "")
                        for name, us, speedup in stored
                    )
                )
            else:
                times = [us for _, us, _ in stored]
                print(
                    f"- this task's own kernel stores {min(times):g}..{max(times):g} us over its {len(stored)} "
                    f"workloads (part 3 has the sizes it stores under {WON} over the baseline)"
                )
                if not has_floor and all(isinstance(speedup, (int, float)) for _, _, speedup in stored):
                    print(
                        "  per workload, stored kernel time / the baseline's time estimated as stored speedup x "
                        "stored time, in us: "
                        + ", ".join(f"{name} {us:g} / {us * speedup:.1f}" for name, us, speedup in stored)
                    )
            flat = [name for name, us, _ in stored if us < roofline.KERNEL_US + 1.0]
            if flat:
                print(
                    f"- at {flat[0]}" + (f" to {flat[-1]}" if len(flat) > 1 else "") + ", "
                    f"{len(flat)} of {len(stored)} workloads, the stored time is within 1 us of what this timer reads "
                    f"for one kernel that does nothing ({roofline.KERNEL_US} us here; 3.9-4.5 us across the book's "
                    "runs, pitfalls/profiled_timer_floor.md): the ratio there says how far the baseline sits above "
                    "that reading, not how good the kernel is. Time an empty kernel in the same rounds before "
                    "spending a round on those sizes"
                )
    probed = has_floor and rows[0]["floor_is"] != "formula, not probed"
    near = [labels[row["workload"]] for row in rows if probed and row["floor_us"] < roofline.KERNEL_US + 2.0]
    if near:
        print(
            f"- the floor is within 2 us of the timer's cost of one kernel ({roofline.KERNEL_US} us) at: "
            f"{runs(near)}: by the floor, one launch is most of the budget there, and a second launch, or anything "
            "that delays the first load, costs as much as the work itself (a stored time far above the floor says "
            "the kernel is not near it, not that the floor is wrong). The floor there is an estimate, not a bound "
            "(real kernels have read under it): do not stop on a workload for being near it. Time a kernel that "
            "only reads the call's bytes at your shape, and the fastest public kernel of the op on the same ruler "
            "(for a bf16 GEMM: at m up to 16 the column-strip kernel of cases/bf16_n2560_k5120_whole_k_strip.md, "
            "at m up to 128 aiter's FlyDSL skinny kernel: gemm/small_m.md, scope), and judge against the faster of "
            "the two"
        )

    print("\n## 2. Cases to read first\n")
    root = repository_root()
    of_op = nearest_kernels(schema, root, 10**6)
    by_text: dict[str, dict] = {}
    for _, raw, _ in of_op:  # nearest first: per text, the nearest definition that delivers it
        by_text.setdefault(text_key(raw), raw)
    # the pages that carry a kernel of the task's own shape, whatever op they are written for
    at_shape = [raw for distance, raw, _ in of_op if distance == 0 and variant(raw) == variant(schema)][:12]
    carriers = frozenset(stem for raw in at_shape for stem in carrying_pages(root, raw))
    cases = nearest_cases(schema, args.cases, of_op, carriers)
    listed_lines: list[tuple[str, frozenset[str]]] = []
    carried = own_listed = own_design_listed = 0
    foreign = bool(cases) and not any(
        op in page["contracts"] or op.startswith("gemm") for page, _, _ in cases
    )
    if foreign:
        print(
            "No case page is written for this op. The pages below are of related ops (they share a word of its "
            "name, or its family): read them for structure, and expect none of their kernels or constants to be "
            "this op's."
        )
    for page, _, note in cases:
        code = f"; code: §1–{page['code']}" if page["code"] > 1 else ("; code: §1" if page["code"] else "")
        stated = note.startswith(("written for this op at this shape", "this N and K are inside"))
        # a page of several shapes gives each its regimes (a GEMM page states N x K boxes; `M 2-128 (N 7168 x K
        # 512)`): they are not all this task's, and no note is made
        one_shape = note.startswith("written for this op at this shape") and "(" not in str(page["regimes"])
        beyond = outside_regimes(page["regimes"], schema) if one_shape else ""
        print(f"- `{page['path']}`: {page['title']}\n  regimes: {page['regimes']}{beyond}; {note}{code}")
        for reached in case_measured(page, schema):
            print(f"  {reached}")
        if cases.index((page, _, note)) < 2:
            line, leads = counter_leads(page)
            if leads:
                print(
                    f"  read first: its `## Counter-signals` (line {line}: the sizes its kernels are weak at, what "
                    "they do there, what to try), before its whole kernels; it opens with: "
                    + "; ".join(f'"{lead}"' for lead in leads)
                )
        whole = case_sources(page)
        carried += bool(whole)
        if not whole:
            print("  (no whole kernel is written for this page: what it has is in its `## Code` entries)")
        for path, size, what, definition in whole:
            relation = kernel_relation(schema, args.schema, root, definition, by_text)
            if not definition:
                relation = "the book's own copy: delivered nowhere in this tree, no stored value"
            else:
                try:
                    lines = code_lines(json.loads((root / definition).read_text()))
                except (OSError, ValueError):
                    lines = frozenset()
                twin = next(
                    (
                        earlier
                        for earlier, known in listed_lines
                        if lines and known and len(lines & known) >= 0.95 * max(len(lines), len(known))
                    ),
                    "",
                )
                if twin and not relation.startswith("this task's own kernel"):
                    relation += f"; the text of `{twin}` but for a few lines"
                listed_lines.append((path, lines))
            own_listed += relation.startswith("this task's own kernel")
            said = re.search(r"shares (\d+)% of this task's source lines", relation)
            own_design_listed += bool(said) and int(said.group(1)) >= 90 and "another plan" not in relation
            print(
                f"  whole kernel `{path}` ({size})"
                + (f" [{relation}]" if relation else "")
                + (
                    f": {clip(what, 700 if relation.startswith('this task') or stated else 400)}"
                    if what
                    else ""
                )
            )
    if own_listed:
        print(
            "This task already has a kernel, the file marked as its own: its stored times are the times to beat, and "
            "running it again only checks the ruler. The first candidate is another source text of this op that "
            "takes the task's sizes as they are (a file above, or a kernel of part 3: read its host entry, which "
            "may be keyed by exact sizes and refuse others), run at the task's weak sizes first; where there is "
            "none, it is what the own file's page says was weak or not timed (`## Counter-signals`, the end of "
            "`## Result`), built on the task's own kernel. Continue in the language of the file you start from; a "
            "page's `## Result` says what a rewrite in another language read beside its kernel, where one was timed."
        )
    elif carried and foreign:
        language = (schema.get("kernel") or {}).get("language") or ""
        entry = BOOK / ("hip" if language == "hsaco" else language) / "SKILL.md" if language else None
        print(
            "No file above is this op's: none takes this task's operands, so none is a first run. The first kernel "
            "of the op is this task's to write. Port its loop from the file above whose tag and description name "
            "the most of this task's axes and whose sizes are nearest (the same size axis, over the same range); "
            "how this op differs from the file's op (it may compute more, or less: a port can be a deletion) is "
            "in the op's own reference (part 3 "
            "names the file), and the page of the file you port from says what is written into it for its shape."
            + (
                f" This task's kernel is to be written in {language}: `{entry.relative_to(BOOK).as_posix()}` is that "
                "language's entry page, with its delivered kernels to take the entry and the builtins from."
                if entry is not None and entry.is_file()
                else ""
            )
        )
    elif carried:
        print(
            "Start from a whole kernel. The first candidate of the run is the nearest file listed above that has "
            "sizes near this task's workloads, run on them before any kernel of your own, after changing what its "
            "page lists as written into it for its shape and sizes (a table keyed by exact sizes, shape constants); "
            "it runs as it is only where its page says shape and sizes come from the call. A file with no size near "
            "them, or one that stored under the baseline at these sizes, is a structure to read, not a start: then "
            "the start is the nearest kernel of part 3 (a kernel's files are the `kernel.sources` of its "
            "definition; where that is the same file, it is changed for this task's shape and sizes as its page "
            "lists before it runs)."
            + (
                " A file tagged as sharing most of this task's source lines is this task's own design: its stored "
                "times say what the design reached, and the first candidate is a text of another design (part 3's "
                "race)."
                if (schema.get("kernel") or {}).get("sources") and own_design_listed
                else ""
            )
            + " Continue in the language of the file you start from; in a run whose language is "
            "already set, take the nearest file in that language and read the others for their structure. A page's "
            "`## Result` says what a rewrite in another language read beside its kernel, where one was timed."
        )
    if cases:
        print(
            "This tool writes the whole kernels of the pages it lists; for a case page reached by a link, "
            "`python harness/scripts/kernel_book/book_sources.py <page>` writes that page's."
        )
        print(
            "A case's measured line says at which sizes its kernel won: a page that wins at two sizes of thirteen "
            "is a structure for those two, whatever its rank here. "
            "Read these before any kernel source. `## Applies when` and `## Counter-signals` say whether the "
            "structure fits this shape, `## Mechanism` why it is fast and what lost against it, `## Code` what to "
            "copy; a kernel source read alone carries its own shape's constants and none of the reasons. In the "
            "round's notes, leave `Book: matched cases/<page> §<section>` for each part used and `Book: no-match "
            "<question>` for what the page did not answer."
        )
    else:
        print(
            "No case page is about this op and dtype: the op card and part 3 are the starting point; leave "
            "`Book: no-match <question>` in the round's notes for what a case should have answered."
        )

    print("\n## 3. Nearest delivered kernels of this op (the source to port, after its case)\n")
    home = args.schema.resolve().parents[3] if len(args.schema.resolve().parents) > 3 else None
    own_files = [
        (name, what)
        for name, what in (
            ("reference.py", "what the op computes"),
            ("baseline.py", "what the baseline calls"),
            ("contract.py", "operands, attributes and the accuracy bound"),
        )
        if home is not None and (home / name).is_file()
    ]
    if own_files:
        try:
            shown_home = home.relative_to(root).as_posix()
        except ValueError:
            shown_home = str(home)
        print(
            "Paths: `cases/...` and the other pages are in the book's folder; `aklr/...` is from the checkout's root."
        )
        print(
            "The op's own files, beside its kernels: "
            + ", ".join(f"`{shown_home}/{name}` ({what})" for name, what in own_files)
            + "."
        )
    if nearest_kernels(schema, root, 1):
        print(
            "Nearest first: by the axes, plus up to one octave for the share of this task's workloads the kernel "
            'has no size near. "A size near" a workload: a workload of the kernel\'s own within half an octave of '
            "it. It says where the kernel was timed, not that it runs at the task's size or shape: a text keyed by "
            "exact sizes or shapes refuses another, or sends it to a default row."
        )
    mine, mine_traits = named_axes(schema), traits(schema)
    mine_language = schema.get("kernel", {}).get("language") or "flydsl"
    own_verdict = delivered_verdict(schema)
    if own_verdict:
        print(
            f"This task's own kernel [{mine_language}], {own_verdict}: any other kernel is judged against that."
        )
    if own_verdict and weak_runs(schema):
        pattern = BOOK / "patterns" / "slower_than_baseline_at_some_sizes.md"
        own_page = case_of(schema)
        has_row = bool(own_page) and pattern.is_file() and own_page in pattern.read_text()
        print(
            f"  under {WON}: {weak_runs(schema)} ("
            + (
                "patterns/slower_than_baseline_at_some_sizes.md has rows of this task's case page: read whether one is of "
                "this kernel's sizes; its § Rule out first applies to any)"
                if has_row
                else "patterns/slower_than_baseline_at_some_sizes.md has no row of this task's case page: its causes are "
                "those of other kernels, its § Rule out first applies to any)"
            )
        )
    if own_verdict and weak_runs(schema):
        weak_axis, weak_sizes = varying_values(schema)
        if len(set(weak_sizes)) < len(weak_sizes):  # several workloads a size: name each by every moving axis
            weak_axis = "workload"
            weak_sizes = short_labels(
                [
                    {"workload": ",".join(f"{k}={v}" for k, v in w["axes"].items())}
                    for w in schema["workloads"]
                ]
            )
        else:
            weak_sizes = [f"{size:g}" if _number(size) else str(size) for size in weak_sizes]
        needs = [
            (size, workload["microseconds"], workload["microseconds"] * workload["speedup"] / WON)
            for size, workload in zip(weak_sizes, schema.get("workloads", []), strict=False)
            if _number(workload.get("speedup"))
            and workload["speedup"] < WON
            and _number(workload.get("microseconds"))
        ]
        # where the time the bar needs is under the floor of part 1, one of the two estimates is off
        below = (
            [
                size
                for size, workload, row in zip(weak_sizes, schema.get("workloads", []), rows, strict=False)
                if _number(workload.get("speedup"))
                and workload["speedup"] < WON
                and _number(workload.get("microseconds"))
                and workload["microseconds"] * workload["speedup"] / WON < row["floor_us"]
            ]
            if has_floor and len(rows) == len(schema.get("workloads", []))
            else []
        )
        if needs and len(weak_sizes) == len(schema.get("workloads", [])):
            print(
                f"  to store {WON} there the kernel's time has to fall to (stored time in brackets; the baseline's "
                f"time estimated as stored speedup x stored time), {weak_axis}: us: "
                + ", ".join(f"{size}: {need:.4g} ({us:g})" for size, us, need in needs[:40])
                + (f", ... ({len(needs) - 40} more)" if len(needs) > 40 else "")
                + (
                    f". At {weak_axis} {', '.join(below[:12])} that time is under the floor of part 1: by that "
                    "floor the bar is out of reach there. The floor is an estimate where part 1 marks it so, and "
                    "the baseline's time is one stored run: time both before spending rounds on those sizes"
                    if below
                    else ""
                )
            )
    every = nearest_kernels(schema, root, 10**6)
    mine_sources = (schema.get("kernel") or {}).get("sources")
    if not mine_sources:
        print(
            "This task holds no kernel yet"
            + (": every kernel below is another definition's." if every else ".")
        )
    elif not own_listed:
        # a page may describe a text it does not carry, in a row that gives the text's line count
        count = sum(len(str(source.get("content", "")).splitlines()) for source in mine_sources)
        naming = [
            page["path"]
            for page, _, _ in cases
            if count >= 300 and re.search(rf"(?<![\d,.–-]){count:,}(?:\s+lines|\))", page.get("text", ""))
        ]
        print(
            "No case page carries this task's own text as a whole kernel: a file of part 2 that shares most of its "
            "source lines is the same design in another text, and its page describes that text, not this one."
            + (
                f" `{naming[0]}` names a text of {count:,} lines, this text's count: find that row (its "
                "`## Counter-signals` tables) before the rest; it is what the book says of this text."
                if naming
                else ""
            )
        )
    twins = [item for item in every if mine_sources and item[1]["kernel"]["sources"] == mine_sources]
    if twins:
        print(
            f"This task's own source text is delivered in {len(twins)} more definition"
            f"{'s' if len(twins) > 1 else ''}, for other sizes or variants of the op: the same kernel, more stored "
            "sizes, nothing to race."
        )
        mine_at = [workload.get("axes", {}) for workload in schema.get("workloads", [])]
        weak_at = [
            workload.get("axes", {})
            for workload in schema.get("workloads", [])
            if _number(workload.get("speedup")) and workload["speedup"] < WON
        ]
        for _, raw, path in twins[:6]:
            other = ", another variant of the op" if variant(raw) != variant(schema) else ""
            verdict = delivered_verdict(raw)
            theirs_at = [workload.get("axes", {}) for workload in raw.get("workloads", [])]
            same = (
                ""
                if other
                else f"; it stores {sum(1 for axes in mine_at if axes in theirs_at)} of this task's {len(mine_at)} "
                f"sizes"
                + (
                    f", {sum(1 for axes in weak_at if axes in theirs_at)} of the {len(weak_at)} this task stores "
                    f"under {WON}"
                    if weak_at
                    else ""
                )
            )
            print(
                f"  - {raw['name']}{other}: {workload_span(raw)}"
                + (f"; {verdict}" if verdict else "")
                + same
                + f"\n    {path.relative_to(root)}"
            )
        if len(twins) > 6:
            print(f"  ({len(twins) - 6} more)")
    empty = empty_twins(schema, root)
    if empty:
        print(
            f"Of this task's shape and variant, {len(empty)} more definition"
            + ("s hold" if len(empty) > 1 else " holds")
            + " no kernel (tasks of other sizes, nothing written, nothing stored): "
            + "; ".join(f"{workload_span(raw)} ({path.relative_to(root)})" for raw, path in empty[:3])
            + ". A kernel written here may serve those sizes too, where its host entry takes them."
        )
    held: dict[int, tuple[float, float, dict, Path]] = {}
    for _, raw, path in every:
        same_shape = (
            variant(raw) == variant(schema)
            and named_axes(raw) == mine
            and (raw, path) not in [(twin[1], twin[2]) for twin in twins]
        )
        for index, workload in enumerate(schema.get("workloads", []) if same_shape else []):
            for theirs_at in raw.get("workloads", []):
                speedup, time = theirs_at.get("speedup"), theirs_at.get("microseconds")
                if theirs_at.get("axes") == workload.get("axes") and _number(speedup) and _number(time):
                    if index not in held or speedup > held[index][0]:
                        held[index] = (speedup, time, raw, path)
    if held:
        speedups, times = [item[0] for item in held.values()], [item[1] for item in held.values()]
        holders: dict[str, int] = {}
        for _, _, raw, path in held.values():
            where = f"{raw['name']} [{raw['kernel']['language']}], {path.relative_to(root)}"
            holders[where] = holders.get(where, 0) + 1
        most = max(holders, key=holders.get)
        print(
            f"Other definitions of this shape and variant already store a value at {len(held)} of this task's "
            f"{len(schema.get('workloads', []))} sizes: {ratio(min(speedups))}..{ratio(max(speedups))} over the "
            f"baseline on {min(times):g}..{max(times):g} us (most of them in {most}). At those sizes a new kernel "
            f"has two times to beat: the baseline's by {WON} (the time the bar needs, above) and that kernel's "
            f"stored time; where that kernel stores {WON} or more it is the one served at the size, and a new "
            "kernel has to be faster than it, not only than the baseline."
            + (
                f" Those times are within 1 us of what this timer reads for one kernel that does nothing "
                f"({roofline.KERNEL_US} us here; 3.9-4.5 us across the book's runs, pitfalls/profiled_timer_floor.md): "
                "on this ruler a new kernel cannot read much lower. Time an empty kernel in the same rounds before "
                "any change, and read what is left from a back-to-back timing."
                if max(times) < roofline.KERNEL_US + 1.0
                else ""
            )
            + (
                " A text of this shape named in the race below is that incumbent: running it reproduces the time to "
                "beat; it is where the run starts, not a gain."
                if not mine_sources
                else ""
            )
        )
    texts: dict[str, list[dict]] = {}
    for _, raw, _ in every:
        texts.setdefault(json.dumps(raw["kernel"]["sources"], sort_keys=True), []).append(raw)
    again = {id(group[0]): group[1:] for group in texts.values()}  # per text, its other definitions
    every = [item for item in every if id(item[1]) in again and item not in twins]
    listing = every[: args.top]
    if listing and all(raw["kernel"]["language"] != mine_language for _, raw, _ in listing):
        same = next(
            (item for item in every[args.top :] if item[1]["kernel"]["language"] == mine_language), None
        )
        if same:
            listing = [*listing, same]  # the nearest in the task's language, whatever its rank
    # the texts to race first, whatever `--top` is: per size of the task, the nearest text within one octave
    # that stored the bar near it. A text built near every size and under its baseline at each is no start, and
    # a text that shares nearly all of the task's lines is the task's own design: racing it measures nothing.
    # A text of the task's own shape races where it stored a lower time than the task's own kernel (one baseline;
    # the bar where the task stored none), and a text that is nearly a nearer one that lost near a size does not
    # race there.
    winner: list[int | None] = [None] * len(schema.get("workloads", []))
    lost: list[list[tuple[frozenset[str], float]]] = [[] for _ in winner]
    at_shape = [item[0] == 0 and variant(item[1]) == variant(schema) for item in every]
    own_over = [
        _number(workload.get("speedup")) and workload["speedup"] >= WON
        for workload in schema.get("workloads", [])
    ]  # where the task's own kernel stores the bar: only a text of its shape with a lower time races there
    # the task's own shape first (what a text stored there is on the task's baseline and bytes), then by the axes
    # per size, the stored time of the text of its shape that holds it, where it stored the size itself
    least: list[float] = [math.inf] * len(winner)
    own_design: dict[int, bool] = {}
    own_carried = carried_text(root, schema) if (schema.get("kernel") or {}).get("sources") else None

    def own_file(raw: dict) -> bool:
        """A text a page carries as the same file as the task's own: the task's design under another host entry."""
        return own_carried is not None and carried_text(root, raw) == own_carried

    for rank in sorted(
        range(len(every)),
        key=lambda rank: (
            not at_shape[rank],
            every[rank][0],
            every[rank][1]["kernel"]["language"] != mine_language,
            rank,
        ),
    ):
        distance, raw, _ = every[rank]
        # the task's design in another text (or an earlier text the task's holds nearly whole) is no other kernel:
        # it races only at the task's shape, where it stored a lower time than the task's own at the size
        own_design[rank] = design_share(schema, raw) >= 0.9 or held_by_own(schema, raw) >= 0.9
        if (
            distance <= 1.0
            and variant(raw) == variant(schema)  # another variant takes other operands: a structure, no racer
            and (not own_design[rank] or at_shape[rank])
            and not own_file(raw)
        ):
            lines = entry_lines(raw)  # where two designs differ; their library files may be the same
            lower = lower_than_own(schema, raw) if at_shape[rank] else []
            found_at = near_sizes(schema, raw)
            times = [
                raw["workloads"][found[0]].get("microseconds") if found else None
                for found in near_sizes(schema, raw)
            ]
            theirs = [workload.get("axes", {}) for workload in raw.get("workloads", [])]
            exact = [workload.get("axes", {}) in theirs for workload in schema.get("workloads", [])]
            for index, speedup in enumerate(stored_near(schema, raw)):
                if speedup is None or (own_over[index] and not at_shape[rank]):
                    continue
                if own_over[index] and (not lower or lower[index] is not True):
                    continue  # the own kernel is over the bar there and this text stored no lower time at the size
                mine_at = schema["workloads"][index]
                theirs_at = raw["workloads"][found_at[index][0]]
                if not at_shape[rank] and op.startswith(("gemm", "bmm")):
                    # another shape's speedup is over another baseline: its flops a second against the task's own
                    own_rate, rate = flop_rate(schema, mine_at), flop_rate(raw, theirs_at)
                    if own_rate is not None and rate is not None and rate < own_rate:
                        continue
                gap = sum(
                    abs(math.log2(mine_at["axes"][name] / theirs_at["axes"][name]))
                    for name in mine_at.get("axes", {})
                    if _number(mine_at["axes"][name])
                    and _number(theirs_at.get("axes", {}).get(name))
                    and mine_at["axes"][name] > 0
                    and theirs_at["axes"][name] > 0
                )
                if own_design[rank] and not (
                    gap <= SAME_SIZE
                    and _number(theirs_at.get("microseconds"))
                    and _number(mine_at.get("microseconds"))
                    and theirs_at["microseconds"] <= OWN_DESIGN_LOWER * mine_at["microseconds"]
                ):
                    continue  # the same design: only a time well under the own kernel's, at the size itself
                # a time compares only where the text stored this very size: its time at a neighbour is of
                # another size
                us = times[index] if at_shape[rank] and exact[index] and _number(times[index]) else math.inf
                held = winner[index]
                if held is not None and not (at_shape[rank] and at_shape[held] and us < least[index]):
                    continue  # a size is held; only a text of the shape that stored less time there takes it
                # a text that is nearly one that lost near the size does not race there, unless its own stored
                # size is nearer the task's than the loser's was
                repeat = any(same_text(lines, known) and gap >= at - 0.05 for known, at in lost[index])
                good = speedup >= WON if not lower or lower[index] is None else lower[index]
                if good and not repeat:
                    winner[index], least[index] = rank, us
                elif not repeat:
                    lost[index].append((lines, gap))
    held = sorted({rank for rank in winner if rank is not None}, key=lambda rank: (-winner.count(rank), rank))
    first = [every[rank] for rank in held[:6]]  # the six that hold the most sizes
    # texts of the task's own shape, of another design, whose stored sizes lie on both sides of a size of the
    # task's without one near it: they take the size on some row of theirs, with no stored value to go by
    size_axis, own_sizes = varying_values(schema)
    spanning = []
    for item in every:
        distance, raw, _ = item
        if distance == 0 and variant(raw) == variant(schema) and design_share(schema, raw) < 0.9:
            theirs = [value for value in varying_values(raw)[1] if _number(value)]
            flags = built_near(schema, raw)
            if (
                theirs
                and varying_values(raw)[0] == size_axis
                and len(own_sizes) == len(flags)
                and any(
                    not near and _number(size) and min(theirs) < size < max(theirs)
                    for size, near in zip(own_sizes, flags, strict=True)
                )
                and not any(same_text(code_lines(raw), code_lines(other[1])) for other in spanning)
            ):
                spanning.append(item)
    spanning = spanning[:2]
    listing = [*listing, *(item for item in [*first, *spanning] if item not in listing)]
    told: set[str] = set()
    # the task's own text in its other definitions of this shape and variant: more stored sizes of the same kernel
    own_twins = tuple(
        twin[1] for twin in twins if variant(twin[1]) == variant(schema) and named_axes(twin[1]) == mine
    )
    beside_printed = 0
    for number, (distance, raw, path) in enumerate(listing, 1):
        differs = {name: value for name, value in named_axes(raw).items() if mine.get(name) != value}
        theirs = traits(raw)
        other = {
            name: theirs.get(name)
            for name in sorted(set(mine_traits) | set(theirs))
            if mine_traits.get(name) != theirs.get(name)
        }
        notes = [f"axes that differ: {differs}" if differs else "the task's own constant axes"]
        if again[id(raw)]:
            group = [raw, *again[id(raw)]]
            reach: dict[str, tuple[float, float]] = {}
            for member in group:
                for name, (low, high) in workload_ranges(member).items():
                    known = reach.get(name, (low, high))
                    reach[name] = (min(known[0], low), max(known[1], high))
            over = ", ".join(f"{name} {low}..{high}" for name, (low, high) in reach.items() if low != high)
            kinds = len({variant(member) for member in group})
            notes.append(
                f"the same text is delivered in {len(group) - 1} more definition{'s' if len(group) > 2 else ''}"
                + (f", {kinds} variants of the op" if kinds > 1 else "")
                + (f", {over} over all of them" if over else "")
            )
        if variant(raw) != variant(schema):
            notes.append("another variant of the op")
        if other:
            notes.append(f"attrs and dtypes: {other}")
        share = shared_lines(schema, raw)
        if share >= 0.5:
            design = design_share(schema, raw)
            notes.append(
                f"shares {share_of(share)} of this task's source lines"
                + (f" (all but {len(code_lines(schema) - code_lines(raw))})" if share >= 0.9 else "")
                + ": "
                + (
                    "the task's own design in another text (no other kernel: it races only at this task's "
                    "shape, and there only where it stored a time 3% or more under the task's own at a size both "
                    "store, where a row or a class of it may differ)"
                    if share >= 0.9 and design >= 0.9
                    else (
                        f"a sibling text ({share_of(design)} of its entry file: {other_plan(schema, raw)})"
                        if share >= 0.9
                        else "a sibling text"
                        + (
                            " (close: diff it against the task's own, it may be the task's design with one path "
                            "changed)"
                            if share >= 0.8
                            else ""
                        )
                    )
                )
            )
        if held_by_own(schema, raw) >= 0.9 and design_share(schema, raw) < 0.9:
            notes.append(
                f"{share_of(held_by_own(schema, raw))} of the lines of its entry file are in this task's: an earlier "
                "or smaller text of the task's design, which races only as the task's own design does"
            )
        carried_as = carried_text(root, raw)
        nearly = None if carried_as else nearly_carried(root, raw)
        beside_own = (
            times_beside_own(schema, raw, also=own_twins)
            if distance == 0 and variant(raw) == variant(schema)
            else ""
        )
        beside_printed += bool(beside_own)
        described = case_of(raw)
        verdict = "; ".join(part for part in (delivered_verdict(raw), near_verdict(schema, raw)) if part)
        inside, of = coverage(schema, raw)
        foreign = other_language(raw, schema) if raw["kernel"]["language"] not in told else ""
        told.add(raw["kernel"]["language"])
        print(
            f"- [{number}] {raw['name']} [{raw['kernel']['language']}], {octs(distance)} octaves away; {workload_span(raw)}, "
            f"sizes of its own near {inside} of this task's {of} workloads; "
            f"{'; '.join(notes)}\n  source: {path.relative_to(root)}\n  "
            + (f"{verdict}\n  " if verdict else "")
            + (f"{beside_own}\n  " if beside_own else "")
            + (f"[{foreign}]\n  " if foreign else "")
            + (
                f"its text is `{carried_as[0]}` of `{carried_as[1]}` (read that page first)"
                if carried_as
                else (
                    ("all" if not nearly[1] else f"all but {nearly[1]}")
                    + f" of its source lines are in `{nearly[0][0]}` of `{nearly[0][1]}`, which has {nearly[2]} "
                    "lines it lacks (read that page first; diff the two before porting)"
                )
                if nearly
                else (
                    "no page carries this text"
                    + (
                        " whole; "
                        + ", ".join(
                            f"its `{name}` ({count} lines) is a file of `{where}`"
                            for name, count, where in carried_files(root, raw)
                        )
                        if carried_files(root, raw)
                        else ""
                    )
                    + f"; the case that states its shape: `{described}` (read it first: "
                    "it may describe another text of the shape)"
                    if described
                    else "no case page carries this text or states its shape"
                )
            )
        )
    shown = [raw for _, raw, _ in listing]
    listed = bool(shown)
    if not listed and not twins:
        print(
            "This op has no other delivered kernel with sources in this tree: the task's own is the only one"
            + (" (part 2 lists it)." if own_listed else ".")
            if mine_sources
            else "This op has no delivered kernel with sources in this tree: the first kernel of the op is this "
            "task's to write. Take the structure from the cases of part 2 and, where the list below has one, "
            "from aiter's kernel of the op."
        )
    if len(every) > len(listing):
        last = rank_distance(schema, every[args.top - 1][0], every[args.top - 1][1])
        as_near = sum(
            1 for distance, raw, _ in every[args.top :] if rank_distance(schema, distance, raw) <= last
        )
        more = len(every) - len(listing)
        print(
            f"({more} more delivered kernel{'s' if more > 1 else ''} of this op not listed"
            + (f", {as_near} of them as near as the last one above by this ranking" if as_near else "")
            + f"; --top {len(every)} lists all)"
        )
    unranked = [
        item for item in every if item not in listing and item[0] == 0 and variant(item[1]) == variant(schema)
    ]
    for _, raw, path in unranked[:4]:
        held_by = carried_text(root, raw)
        almost = None if held_by else nearly_carried(root, raw)
        verdict = delivered_verdict(raw)
        print(
            f"- also of this task's shape, ranked below those above for the sizes it has: {path.relative_to(root)}; "
            f"{workload_span(raw)}"
            + (f"; {verdict}" if verdict else "")
            + (
                f"; its text is `{held_by[0]}` of `{held_by[1]}`"
                if held_by
                else (
                    f"; nearly all of its source lines are in `{almost[0][0]}` of `{almost[0][1]}`"
                    if almost
                    else "; no page carries this text"
                )
            )
        )
    if len(unranked) > 4:
        print(f"  ({len(unranked) - 4} more of this task's shape; --top {len(every)} lists all)")
    by_size = sizes_by_kernel(schema, shown)
    if by_size:
        print(f"This task's sizes, with the kernels above that have a size of their own near each: {by_size}")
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
    tabled = op.startswith(("gemm", "bmm")) or "moe" in op  # kernels with per-size table rows and tiles
    if alone:
        names = short_labels(
            [{"workload": ",".join(f"{k}={v}" for k, v in w["axes"].items())} for w in schema["workloads"]]
        )
        text = "the sizes marked none above" if by_size else ", ".join(names[index] for index in alone)
        print(
            (
                f"- No kernel above has a size near {text} (no workload of theirs within half an octave): there the "
                "task's own kernel is the only one with stored times. "
                if own_verdict
                else f"- NOT COVERED by any kernel above: {text} (no workload of theirs within half an octave). "
            )
            + (
                "Their rows were never timed there: a row carried to another size is a guess, and a tile sized for "
                "a smaller one makes more rounds of smaller tiles at a larger one."
                if tabled
                else "They were never timed there: what a text does at a size none of its stored sizes is near is "
                "read from its host entry (its grid, the branch it takes), not from its stored values."
            )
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
            verdict = delivered_verdict(raw)
            print(
                f"  nearest delivered kernel with sizes near {count} of them: {raw['name']} [{raw['kernel']['language']}], "
                f"{d:.1f} octaves away"
                + (", another variant of the op" if variant(raw) != variant(schema) else "")
                + f"; {workload_span(raw)}"
                + (f"; {verdict}" if verdict else "")
                + f"\n  source: {path.relative_to(root)}"
            )
        elif own_verdict and all(own_over[index] for index in alone):
            print(
                f"  no other text of this op has a size near them, and the task's own kernel stores {WON} or more "
                "at each: nothing to time there first."
            )
        elif own_verdict:
            print(
                "  no other text of this op has a size near them: where the task's own kernel stores under "
                f"{WON} there, a kernel above whose host entry takes those sizes "
                "as they are is the candidate to time, beside what the own kernel's page says it does at "
                "them (`## Counter-signals`)."
            )
        else:
            print(
                "  no delivered kernel of this op has a size near them: time the baseline there first (and aiter's "
                "own kernels of the op, where the list below has any); the structure for those sizes is what the "
                "op's case page and its index say of them."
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
            (
                "What the baseline runs is not known from this list: AKLR's baseline calls aiter's entry for the "
                "op, which picks a kernel per shape from a tuned table and, for a shape the table has no row for, "
                "runs its default and says so on the first call (for a bf16 GEMM: `not found tuned config ... using "
                "torch solution:0`, the library GEMM, none of the files above). "
                if op.startswith(("gemm", "bmm"))
                else "What the baseline runs is the call the op's own baseline file makes (above); the files of "
                "this list are aiter's kernels of the op, of which that call may reach one. "
            )
            + "Run the baseline once per workload and read "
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
        related = [
            (name, entry, present)
            for page, _, _ in cases
            for name in page["contracts"]
            if name != op
            for entry, present in aiter_kernels(name)
        ]
        print(
            "\nThe book's list of aiter's FlyDSL kernels (analysis/aiter_kernels.json) has none for this op. What "
            "the baseline runs is "
            + (
                "what the op's own baseline file calls (above): no case of this op names it. "
                if foreign or not cases
                else "named on the op's case page (its opening, `## Applies when` or `## Result`). "
            )
            + "Where it is aiter's, its kernel may be HIP "
            "or Triton, or a FlyDSL one added since (the container's `aiter/ops/`); where it is the serving "
            "framework's own kernel, that is the one to read before writing a structure of your own."
        )
        seen: set[str] = set()
        for name, entry, present in related:
            if entry["path"] not in seen:
                seen.add(entry["path"])
                print(
                    f"- aiter's kernel of a related op ({name}): `{entry['path']}`: {entry['what']}"
                    + ("" if present else " (NOT in the aiter this Python imports)")
                )
    if listed:
        print(
            "Each of these is a starting structure, not the answer: read a kernel's case before its source. Their "
            "launch counts and reductions differ, and one launch costs what the floor table says. A kernel that is "
            "octaves away was tuned for other bytes and another grid: expect its tables to be wrong here."
        )
        axis, sizes = varying_values(schema)
        sizes = sizes if len(sizes) == len(winner) else list(range(len(winner)))

        def at(rank: int | None) -> str:
            return span(index for index, held_by in enumerate(winner) if held_by == rank)

        # workloads that share a size on the first size axis differ on another axis: name them by every axis
        # that moves, or one size would stand on two sides of the line
        whole = short_labels(
            [{"workload": ",".join(f"{k}={v}" for k, v in w["axes"].items())} for w in schema["workloads"]]
        )
        shared_size = len(set(sizes)) < len(sizes) and len(whole) == len(sizes)
        if shared_size:
            axis = "the workloads"

        def span(indexes) -> str:
            if shared_size:
                names = [whole[index] for index in indexes]
                return "; ".join(names[:8]) + (f"; ... ({len(names) - 8} more)" if len(names) > 8 else "")
            mine = sorted({sizes[index] for index in indexes})
            runs: list[list] = []
            for value in mine:
                position = sorted(set(sizes)).index(value)
                if runs and runs[-1][1] == position - 1:
                    runs[-1][1:] = [position, value]
                else:
                    runs.append([value, position, value])
            return ", ".join(f"{low:g}..{high:g}" if low != high else f"{low:g}" for low, _, high in runs)

        def beside(rank: int) -> str:
            """A text of another shape, or one that stored near a size here and not at it: its host entry may be
            keyed to its shape, or refuse the size."""
            theirs = set(varying_values(every[rank][1])[1])
            mine = {sizes[index] for index, held_by in enumerate(winner) if held_by == rank}
            apart, between = every[rank][0] > 0, not mine <= theirs
            near = (
                "stored near, not at, each of these"
                if not mine & theirs
                else f"stored at {len(mine & theirs)} of these and near, not at, the others"
            )
            if own_design.get(rank):
                return (
                    " (this task's design in another text, with a stored time 3% or more under the task's "
                    "own there: diff the two for the row or class these sizes take; where it is the same, the "
                    "gap is between two runs)"
                )
            if apart and between:
                return f" (another shape, and {near}: read how its host entry takes shape and size)"
            if apart:
                return " (another shape: read how its host entry takes the shape)"
            return f" ({near}: read its host entry)" if between else ""

        if spanning:
            print(
                "Of this task's own shape, in another text (its page says whether it is another design), with "
                "stored sizes on both sides of some of this task's sizes and none near them: "
                + ", ".join(f"[{shown.index(item[1]) + 1}]" for item in spanning)
                + ". Such a text may take those sizes on some row of its table, or send them to its fallback (a "
                "default configuration, `torch.matmul`): read its host entry first; where a row takes them it is a "
                "candidate to time there, with no stored value to go by."
            )
        racers = [(shown.index(item[1]) + 1, every.index(item)) for item in first]
        weak_all = [index for index in range(len(winner)) if not own_over[index]] if own_verdict else []
        beyond, seen_texts = [], []
        for distance, raw, path in every:
            if not (1.0 < distance <= 2.0) or variant(raw) != variant(schema):
                continue
            if any(same_text(code_lines(raw), known) for known in seen_texts):
                continue  # one line a text: its other definitions are of the same kernel
            found_at = near_sizes(schema, raw)
            hits = []
            for index in weak_all:
                if found_at[index] is None or found_at[index][1] < WON:
                    continue
                if op.startswith(("gemm", "bmm")):
                    own_rate = flop_rate(schema, schema["workloads"][index])
                    rate = flop_rate(raw, raw["workloads"][found_at[index][0]])
                    if own_rate is not None and rate is not None and rate < own_rate:
                        continue  # another shape's speedup over another baseline: slower per flop than the own
                hits.append(index)
            if len(hits) >= 2:
                seen_texts.append(code_lines(raw))
                beyond.append((len(hits), distance, raw, path, hits))
        beyond.sort(key=lambda item: (-item[0], item[1]))
        # texts listed above of the task's shape and variant, not its own text: candidates no stored value ranks
        unranked_here = (
            [
                number
                for number, (distance, raw, _) in enumerate(listing, 1)
                if distance == 0
                and variant(raw) == variant(schema)
                and design_share(schema, raw) < 0.9
                and held_by_own(schema, raw) < 0.9
                and not own_file(raw)
            ]
            if own_verdict and not all(own_over)
            else []
        )
        unheld = [index for index, held_by in enumerate(winner) if held_by is None and not own_over[index]]
        kept = [index for index, held_by in enumerate(winner) if held_by is None and own_over[index]]
        if racers:
            print(
                "First-round race: per size of this task, the nearest delivered text of this variant of the op (of "
                "this task's shape first, then of a shape within one octave"
                + (
                    ", and there only where its stored flops a second are at least the task's own kernel's"
                    if op.startswith(("gemm", "bmm")) and own_verdict
                    else ""
                )
                + "; another text of the task's own design only where it stored a time 3% or more under the "
                "task's own at the size) that stored "
                f"{WON} or more within half an octave of it"
                + (
                    ", or, where it is of this task's own shape, a time at least 2% under the task's own kernel's: "
                    if own_verdict
                    else ": "
                )
                + "; ".join(f"[{number}] at {axis} {at(rank)}{beside(rank)}" for number, rank in racers)
                + (
                    f"; other texts, each at fewer sizes, at {axis} "
                    + ", ".join(at(rank) for rank in held[6:])
                    + f" (--top {len(every)} lists them)"
                    if held[6:]
                    else ""
                )
                + (f"; none at {axis} {span(unheld)}" if unheld else "")
                + (
                    f"; at {axis} {span(kept)} the task's own kernel stores {WON} or more and "
                    + (
                        "no text of its shape stored a time 2% or more under it at one of these sizes (a time "
                        "at a neighbouring size is of another size: the lines above have those)"
                        if any(
                            at_shape[rank] and design_share(schema, every[rank][1]) < 0.9
                            for rank in range(len(every))
                        )
                        else "no other design is delivered for its shape"
                    )
                    + ": no delivered text to race there (a structure measured faster than this "
                    "design, if any, is in part 4)"
                    if kept
                    else ""
                )
                + ". Time those texts at those sizes"
                + (", beside the task's own kernel" if own_verdict else "")
                + (" and aiter's kernel" if own else "")
                + ", each ported with only what its shape needs changed (a kernel in another language, or of "
                "another head count or layout, is a structure to rebuild, not a port; a text keyed by exact sizes "
                "refuses a size it was not built for, and one that takes any size may run a path no stored size "
                "ran). A file that covers every size is the convenient base, not the fastest one: keep, per size, "
                "the kernel that wins there."
            )
        else:
            print(
                (
                    f"No delivered text of another design within one octave races here: none of another shape "
                    f"stored {WON} or more near a size this task's own kernel stores under it, and none of this "
                    "task's shape stored a time at least 2% under the task's own at a size both store ("
                    + (
                        "the lines above have the times"
                        if beside_printed
                        else "no text of this task's shape listed above stores a size of this task's"
                    )
                    + "). "
                    if mine_sources
                    else f"No delivered text of this variant within one octave stored {WON} or more within half "
                    "an octave of a size of this task's. "
                )
                + (
                    "The stored values name no kernel for the first round; they do not rule one out. The texts above "
                    "of this task's shape and variant that are not its own ("
                    + ", ".join(f"[{number}]" for number in unranked_here)
                    + ") have no stored size near the sizes this task stores under "
                    f"{WON}: read each host entry for whether it takes those sizes as they are, and time the ones "
                    "that do there, beside the task's own kernel. "
                    if unranked_here
                    else "There is no kernel to race in the first round. "
                )
                + "A text built "
                "near these sizes that stored under its baseline is the "
                "plan that lost here: read its case for why. The "
                + ("other " if unranked_here else "")
                + "candidates are what the cases of part 2 list as "
                "weak or not timed"
                + (
                    ", built on the task's own kernel or in the form its page names for the change"
                    if own_verdict
                    else ""
                )
                + (", and aiter's kernel." if own else ".")
            )
        if beyond:
            print(
                "Past one octave (another shape; not in the race above), texts of this variant that stored "
                f"{WON} or more near sizes this task stores under it: "
                + "; ".join(
                    f"{raw['name']} [{raw['kernel']['language']}], {octs(distance)} octaves, at {count} of them "
                    f"({axis} {span(hits)}; {path.relative_to(root)})"
                    for count, distance, raw, path, hits in beyond[:3]
                )
                + ". Their speedups are over their own baselines"
                + (
                    " (counted only where its stored flops a second are at least this task's own kernel's)"
                    if op.startswith(("gemm", "bmm"))
                    else ""
                )
                + ": read how its host entry takes this shape before taking one as a candidate."
            )
        if tabled:
            print(
                "Keep a ported kernel's per-size rows whole in the first build. A field that asserts at your shape "
                "(a helper count that divided the source's grid, a tile width that divided its N, a split that "
                "divided its K) is re-derived for your grid and timed on and off at the sizes that used it; it is "
                "not set to zero in every row, and rows are not merged before they are timed."
            )
        print(
            "After the first port and before any tuning, print for every workload: the path it takes ("
            + ("function and table row), its tile, " if tabled else "function and branch), ")
            + "its workgroups against the 256 CUs, its waves per workgroup, and its time beside "
            "the source kernel's time at that size on this clock (its case's `## Result`; times in a kernel's "
            "source comments are often kernel-only on a warm cache and read microseconds lower). A workload on "
            "another path than the source's, or on fewer workgroups, is fixed before any row is raced. A check that "
            "returns False instead of asserting changes the path without an error."
        )
        print(
            "After the first kept kernel, the next round's main step is the second structure the cases describe, at "
            + (
                "the sizes farthest from the floor"
                if has_floor
                else "the sizes stored lowest over the baseline"
            )
            + "; a sweep of the kept kernel's rows comes after it. A structure is "
            "ruled out only by timing that structure: a reading of another kernel that shares a name or a tile with "
            "it rules out nothing."
        )

    print(f"\n## 4. Comparisons measured within {args.within:g} octaves of this shape\n")
    places = [{"op": op, **row["axes"]} for row in rows]
    ranked = nearest_points(places, op, schema.get("op_type", ""))
    near = [item for item in ranked if item[0] <= args.within]
    if not ranked:
        print(
            "No measured comparison of this op is recorded (points.jsonl): what the case pages of part "
            "2 store side by side (their `## Result`; pages of related ops where none is of this op) is all the "
            "book has; time the candidates."
        )
    elif not near:
        print(
            "None this near: the comparisons recorded for this op are of shapes farther away (below). The cards of "
            "the op's index hold measurements by technique, whatever the shape: read the index's route for this "
            "task's regime."
        )

    def page_of(items):
        return next((point.get("page") for _, point in items if point.get("page")), "") or ""

    tiers = {name: decision_tier(name, page_of(items), op) for _, name, items in near}
    structure = [item for item in near if tiers[item[1]] == 0]  # which kernel or loop design: never cut
    levers = [item for item in near if tiers[item[1]] == 1]  # the op's own cards: cut at --decisions
    rest = [item for item in near if tiers[item[1]] == 2]  # method, patterns, other ops: a few
    first = structure + levers[: args.decisions]
    room = (
        4 if args.decisions <= DEFAULT_DECISIONS else args.decisions
    )  # method pages: a few unless asked for
    stated = set(named_axes(schema))
    if structure:
        print(
            "Which kernel or loop design runs a size (every such comparison measured this near, nearest first), then "
            "the op's levers; a place line reads distance, shape, who won:"
        )
    for index, (_, name, items) in enumerate(first + rest[:room]):
        if index == len(first) and rest:
            print("How to measure and tune, patterns, and pages of other ops:")
        page = page_of(items)
        within = [item for item in items if item[0] <= args.within]
        lever = len(structure) <= index < len(first)
        if (lever and index - len(structure) >= FULL_LEVERS) or (index >= len(first) and within[0][0] > 0.5):
            gap, point = within[0]
            more = f", {len(within)} places this near" if len(within) > 1 else ""
            print(
                f"- **{name}**"
                + (f" ({page})" if page else "")
                + f": {gap:.1f} oct{more}; nearest: {outcome(point)}"
            )
            continue
        print(f"- **{name}**" + (f" ({page})" if page else ""))
        for gap, point in spread(within, 5 if within[0][0] <= 1.0 else 2):
            place = point["place"]
            axes = " ".join(f"{k}={v}" for k, v in place.items() if k != "op" and not isinstance(v, bool))
            unstated = sorted(stated - set(place))
            partial = f" (the place does not state {', '.join(unstated)}: read its page)" if unstated else ""
            adrift = bool(stated) and len(unstated) == len(stated)
            if adrift:
                partial = (
                    f"not placed (the place states none of {', '.join(unstated)}: it may be another layer or "
                    "shape: read its page)"
                )
            same = point["op"].replace("_", "") == op.replace("_", "")
            other = (
                "" if same else f" [recorded as {point['op']}: measured on that op's kernel, not this one's]"
            )
            where = partial if adrift else f"{gap:.1f} oct{partial}"
            print(f"    {where}, {axes}: {outcome(point)} [{point.get('page', '')}]{other}")
        changes = fastest_along(within) or winners_along(within)
        if changes:
            print(f"    ({len(within)} places measured this near; {changes})")
        elif len(within) > 5:
            pairs = {tuple(sorted(point["labels"])) for _, point in within}
            print(
                f"    ({len(within)} places measured this near, the same side ahead or tied at each)"
                if len(pairs) == 1
                else f"    ({len(within)} places measured this near, over {len(pairs)} pairs of arms: the page has "
                "the ones not shown, and a pair not shown can point the other way)"
            )
    more = max(len(levers) - args.decisions, 0) + max(len(rest) - room, 0)
    if more:
        print(
            f"({more} more decisions measured this near: --decisions "
            f"{max(len(levers), len(rest), DEFAULT_DECISIONS + 1)})"
        )
    far = [item for item in ranked if item[0] > args.within][:8]
    if far:
        print(
            f"\nMeasured only farther than {args.within:g} octaves from this shape (open here: a result that far "
            "away does not decide it, time both candidates):"
        )
        for distance, name, items in far:
            page = page_of(items)
            print(
                f"- {name}"
                + (f" ({page})" if page else "")
                + (
                    f": nearest measurement {distance:.1f} octaves away"
                    if distance < math.inf
                    else ": no place of it states this task's axes"
                )
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
