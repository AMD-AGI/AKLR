#!/usr/bin/env python3
"""What forge-loop campaigns looked up in this skill, and what it did not answer.

Reads each campaign's forge_experiments/: the skill files each round opened (`skill_reads` of the
`iteration_result` events) and the `Book:` lines of each round's lesson (`Book: matched <page> §<n>`,
`Book: no-match <question>`, `Book: none`). A lesson the loop wrote itself, because the round's agent
wrote none, is counted as not recorded rather than as a round that looked nothing up. A campaign recorded while
this skill was named `kb` wrote the lines as `KB:` and its reads as `kb/<page>`: both count as today's.

The lessons are the loop's files under `lessons/`, readable to their owner alone when the loop ran as root; a
round whose file cannot be read, or is not there, is read from `dashboard.json`, which holds each round's lesson as
its `account`. The planning agent's own lookups are in `candidates/index.jsonl`, each measured candidate's `plan`:
its `KB:` lines are counted apart, as the plan's. `skill_reads` lists only files of a skill the loop was given
with `--skill-dir`: a campaign started without one records none, whatever its agents read.

    python maintenance/book_gaps.py <campaign folder, $RUN, its workspace or forge_experiments dir> ...
    python maintenance/book_gaps.py ws1 ws2 --json gaps.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

BOOK_LINE_RE = re.compile(
    r"^\s*[-*]?\s*`?(?:Book|KB):\s*(matched|no-match|none)\b`?\s*(.*?)`?\s*$", re.IGNORECASE
)
# A plan writes its lookups anywhere in a line, its label bold or in a code span: `- **KB:** no-match. Question: ...`,
# `` `KB: matched gemm/x.md §4`: ... ``.
PLAN_BOOK_RE = re.compile(
    r"(?:\*\*)?`?(?:Book|KB)(?:\*\*)?:(?:\*\*)?\s*`?(matched|no-match|none)\b`?[.:;,—\s-]*(.*)", re.IGNORECASE
)
# What, before the lookup, makes a plan line an instruction about the round's line rather than a lookup of its own.
INSTRUCTION_RE = re.compile(r"\b(?:log the|record|write|unless|if (?:it|the|they)|would)\b", re.IGNORECASE)
# The pages a `Book: matched` line names; it may name several and say more about each in words.
PAGE_RE = re.compile(r"[\w./+-]+\.md")
FALLBACK_MARK = "(no agent summary)"
SKILL_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Gaps:
    campaigns: int = 0
    rounds: int = 0
    rounds_opening_the_skill: int = 0
    lessons_by_agent: int = 0
    lessons_not_recorded: int = 0
    lessons_with_book_lines: int = 0
    lessons_book_none: int = 0
    opened: Counter = field(default_factory=Counter)
    matched: Counter = field(default_factory=Counter)
    no_match: list = field(default_factory=list)
    plans: int = 0
    plans_with_book_lines: int = 0
    plan_matched: Counter = field(default_factory=Counter)
    plan_no_match: list = field(default_factory=list)


def experiments_dir(path: Path) -> Path | None:
    """The forge_experiments/ of a campaign given as its folder (`<campaign>/run/workspace/`), its task folder `$RUN`
    (`$RUN/workspace/`), its workspace, or the folder itself."""
    for candidate in (
        path / "run" / "workspace" / "forge_experiments",
        path / "workspace" / "forge_experiments",
        path / "forge_experiments",
        path,
    ):
        if (candidate / "lessons").is_dir() or (candidate / "events.jsonl").is_file():
            return candidate
    return None


def _page(text: str) -> str:
    """A page as its path inside this skill, or as `<skill>/<path>` for a page of another skill (KernelForge records
    reads as `<skill>/<path>`; `kb` is this skill's earlier name), without a § reference after it."""
    page = text.split("§", 1)[0].strip().strip("`").strip()
    first, _, rest = page.partition("/")
    return rest if rest and first in (SKILL_ROOT.name, "kb", "flydsl-kernel-optimization") else page


def read_campaign(root: Path, gaps: Gaps) -> None:
    gaps.campaigns += 1
    events = root / "events.jsonl"
    if events.is_file():
        for line in events.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") != "iteration_result":
                continue
            gaps.rounds += 1
            reads = event.get("skill_reads") or []
            gaps.rounds_opening_the_skill += bool(reads)
            gaps.opened.update(_page(read) for read in reads)
    for name, text in lessons(root):
        if FALLBACK_MARK in text or text.startswith("lane "):
            gaps.lessons_not_recorded += 1
            continue
        gaps.lessons_by_agent += 1
        found = [m for m in map(BOOK_LINE_RE.match, text.splitlines()) if m]
        gaps.lessons_with_book_lines += bool(found)
        for match in found:
            verdict, rest = match.group(1).lower(), match.group(2)
            if verdict == "matched":
                pages = {_page(page) for page in PAGE_RE.findall(rest)} or {_page(rest)}
                gaps.matched.update(pages)
            elif verdict == "no-match":
                gaps.no_match.append(f"{campaign_name(root)}/{name}: {rest}")
            else:
                gaps.lessons_book_none += 1
    read_plans(root, gaps)


def campaign_name(root: Path) -> str:
    """The campaign a forge_experiments/ belongs to: the task folder `$RUN` of `$RUN/workspace/forge_experiments`, or
    the folder above it when the task folder has a fixed name (`<campaign>/run/`, `<campaign>/task/`)."""
    root = root.resolve()
    if root.parent.name != "workspace":
        return root.parent.name if root.name == "forge_experiments" else root.name
    run = root.parent.parent
    return run.parent.name if run.name in ("run", "task") else run.name


def lessons(root: Path) -> list[tuple[str, str]]:
    """Each round's lesson as (iter_NNN, text): its file under lessons/, or the dashboard's copy of a round whose file
    cannot be read or is not there."""
    found = {}
    try:
        rounds = json.loads((root / "dashboard.json").read_text(encoding="utf-8")).get("rounds") or []
    except (OSError, ValueError, AttributeError):
        rounds = []
    for r in rounds:
        if isinstance(r, dict) and r.get("account"):
            found[f"iter_{int(r.get('iter') or 0):03d}"] = r["account"]
    try:
        files = sorted((root / "lessons").glob("iter_*.md"))
    except OSError:
        files = []
    for lesson in files:
        try:
            found[lesson.stem] = lesson.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
    return sorted(found.items())


def read_plans(root: Path, gaps: Gaps) -> None:
    """The planning agent's lookups: the `KB:` lines of each measured candidate's plan."""
    index = root / "candidates" / "index.jsonl"
    if not index.is_file():
        return
    for line in index.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            candidate = json.loads(line)
        except ValueError:
            continue
        gaps.plans += 1
        found = False
        for text_line in (candidate.get("plan") or "").splitlines():
            match = PLAN_BOOK_RE.search(text_line)
            if not match or INSTRUCTION_RE.search(text_line[: match.start()]):
                continue
            found = True
            verdict, rest = match.group(1).lower(), match.group(2).strip()
            if verdict == "matched":
                gaps.plan_matched.update({_page(page) for page in PAGE_RE.findall(rest)} or {_page(rest)})
            elif verdict == "no-match":
                gaps.plan_no_match.append(
                    f"{campaign_name(root)}/iter_{int(candidate.get('iter') or 0):03d}: {rest}"
                )
        gaps.plans_with_book_lines += found


def report(gaps: Gaps) -> str:
    lines = [
        f"{gaps.campaigns} campaigns, {gaps.rounds} rounds; {gaps.rounds_opening_the_skill} opened a skill file",
        (
            f"lessons: {gaps.lessons_by_agent} by the round's agent ({gaps.lessons_with_book_lines} with Book: lines, "
            f"{gaps.lessons_book_none} Book: none), {gaps.lessons_not_recorded} not recorded"
        ),
        "",
        f"plans: {gaps.plans} measured candidates, {gaps.plans_with_book_lines} with KB: lines",
        "",
        "page  opened  matched  plan-matched",
    ]
    pages = set(gaps.opened) | set(gaps.matched) | set(gaps.plan_matched)
    for page in sorted(pages, key=lambda p: (-gaps.opened[p], -gaps.plan_matched[p], p)):
        lines.append(f"{page}  {gaps.opened[page]}  {gaps.matched[page]}  {gaps.plan_matched[page]}")
    lines += [
        "",
        f"no-match questions ({len(gaps.no_match)}):",
        *(f"- {q}" for q in gaps.no_match),
        "",
        f"no-match questions of the plans ({len(gaps.plan_no_match)}):",
        *(f"- {q}" for q in gaps.plan_no_match),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "campaigns",
        nargs="+",
        type=Path,
        help="campaign folders, task folders ($RUN), their workspaces or forge_experiments/",
    )
    parser.add_argument("--json", type=Path, help="also write the counts and questions here")
    args = parser.parse_args(argv)
    gaps = Gaps()
    for path in args.campaigns:
        root = experiments_dir(path)
        if root is None:
            print(
                f"skipped {path}: no forge_experiments/ with lessons/ or events.jsonl",
                file=sys.stderr,
            )
            continue
        read_campaign(root, gaps)
    print(report(gaps))
    if args.json:
        payload = {
            **gaps.__dict__,
            "opened": dict(gaps.opened),
            "matched": dict(gaps.matched),
            "plan_matched": dict(gaps.plan_matched),
        }
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
