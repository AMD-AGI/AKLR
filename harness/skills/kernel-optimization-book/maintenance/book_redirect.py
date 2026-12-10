#!/usr/bin/env python3
"""Move the book's references when pages are merged or removed, as maintenance/redirects.tsv says.

Each line of the table, tab-separated, says where a page or one of its sections went:

    old.md          new.md       the page went to new.md whole; its numbered sections keep their numbers there
    old.md §3       new.md §5    section 3 went to section 5 of new.md (a merge renumbers what it moves)
    old.md          -            the page was removed with nothing in its place

    python maintenance/book_redirect.py --dry-run   # the references it would rewrite, and those it cannot
    python maintenance/book_redirect.py             # rewrite them in every page and in analysis/points.jsonl

Rewritten, outside fenced code: a Markdown link and a path alone in a code span (resolved from the citing page as
maintenance/book_lint.py resolves it), with the `§n` after it; the `page` of analysis/points.jsonl. A page that went
elsewhere takes its analysis/cases/<page>.json with it, which is deleted. Not rewritten, and listed, so that a person
fixes them: a `§n` of a page that went elsewhere and whose sections the table renumbers but not that one (a page
that stays keeps the numbers of the sections it keeps), a reference to a removed page, a
section list or range (`§3–5`, `§3, §7`), and an evidence line `- S<n> page.md:<line>`, which
maintenance/book_reanchor.py moves. Run maintenance/book_index.py and maintenance/book_lint.py after it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent
TABLE = SKILL_ROOT / "maintenance" / "redirects.tsv"
POINTS = SKILL_ROOT / "analysis" / "points.jsonl"
CASE_MAPS = SKILL_ROOT / "analysis" / "cases"

FENCE_RE = re.compile(r"^[ \t]*```.*?^[ \t]*```[^\n]*$", re.MULTILINE | re.DOTALL)
# a link or a path alone in a code span, then an optional section reference
REF_RE = re.compile(
    r"(?P<link>\[[^\]]*\]\()(?P<ltarget>[^)\s#]+\.md)(?P<lrest>(?:#[^)]*)?\))"
    r"|`(?P<ctarget>[\w./-]+\.md)`"
)
SECTION_AFTER_RE = re.compile(r"\s*§\s?(\d+(?:\s*[–-]\s*\d+)?(?:\s*,\s*§\s?\d+(?:\s*[–-]\s*\d+)?)*)")
EVIDENCE_LINE_RE = re.compile(r"^- S\d+ (?P<page>[\w./-]+\.md):\d+", re.MULTILINE)
ENTRY_RE = re.compile(r"^(?P<page>[\w./-]+\.md)(?:\s*§\s?(?P<section>\d+))?$")


@dataclass
class Table:
    pages: dict = field(default_factory=dict)  # old page -> new page, or None when removed
    sections: dict = field(default_factory=dict)  # (old page, section) -> (new page, section)

    def renumbered(self, page: str) -> bool:
        return any(old == page for old, _ in self.sections)


def read_table(path: Path) -> Table:
    table = Table()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = [part.strip() for part in line.split("\t")]
        if len(parts) != 2:
            raise SystemExit(f"{path.name}:{number}: two fields, tab-separated: {line!r}")
        old = ENTRY_RE.match(parts[0])
        if not old:
            raise SystemExit(f"{path.name}:{number}: not a page or `page §n`: {parts[0]!r}")
        if parts[1] == "-":
            if old.group("section"):
                raise SystemExit(f"{path.name}:{number}: a section moves somewhere; remove the page instead")
            table.pages[old.group("page")] = None
            continue
        new = ENTRY_RE.match(parts[1])
        if not new:
            raise SystemExit(f"{path.name}:{number}: not a page or `page §n`: {parts[1]!r}")
        if old.group("section"):
            if not new.group("section"):
                raise SystemExit(f"{path.name}:{number}: a section goes to a section: `new.md §n`")
            table.sections[(old.group("page"), old.group("section"))] = (
                new.group("page"),
                new.group("section"),
            )
        else:
            table.pages[old.group("page")] = new.group("page")
    return table


def resolve(citing: Path, target: str, link: bool) -> str | None:
    """The book path a reference names: a link from the citing page's folder; a code span from there or from the
    book's root."""
    bases = [citing.parent] if link else [citing.parent, SKILL_ROOT]
    for base in bases:
        candidate = (base / target).resolve()
        try:
            rel = candidate.relative_to(SKILL_ROOT.resolve()).as_posix()
        except ValueError:
            continue
        return rel
    return None


def spell(citing: Path, page: str, like: str, link: bool) -> str:
    """How the citing page writes the path of `page`: as the reference it replaces did, relative to the citing page's
    folder or to the book's root."""
    if (
        not link
        and not like.startswith(("./", "../"))
        and (SKILL_ROOT / like).resolve() != (citing.parent / like).resolve()
    ):
        return page
    return os.path.relpath(SKILL_ROOT / page, citing.parent).replace(os.sep, "/")


@dataclass
class Result:
    rewritten: list = field(default_factory=list)
    unresolved: list = field(default_factory=list)


def rewrite_text(citing: Path, text: str, table: Table, result: Result) -> str:
    rel_citing = citing.relative_to(SKILL_ROOT).as_posix()
    out, last = [], 0
    fences = [(m.start(), m.end()) for m in FENCE_RE.finditer(text)]

    def in_fence(pos: int) -> bool:
        return any(start <= pos < end for start, end in fences)

    for match in REF_RE.finditer(text):
        if in_fence(match.start()):
            continue
        link = match.group("ltarget") is not None
        target = match.group("ltarget") if link else match.group("ctarget")
        page = resolve(citing, target, link)
        if page is None:
            continue
        after = SECTION_AFTER_RE.match(text, match.end())
        sections = after.group(1) if after else None
        line = text.count("\n", 0, match.start()) + 1
        where = f"{rel_citing}:{line}"
        new_page, new_section = page, None
        moved = False
        if sections and re.fullmatch(r"\d+", sections.strip()) and (page, sections.strip()) in table.sections:
            new_page, new_section = table.sections[(page, sections.strip())]
            moved = True
        elif page in table.pages:
            if table.pages[page] is None:
                result.unresolved.append(f"{where}: cites {page}, which was removed")
                continue
            if sections and table.renumbered(page):
                result.unresolved.append(
                    f"{where}: cites {page} §{sections}: the table renumbers its sections but not this"
                )
                continue
            if sections and not re.fullmatch(r"\d+", sections.strip()):
                result.unresolved.append(
                    f"{where}: cites {page} §{sections}: a list or range, move it by hand"
                )
                continue
            new_page = table.pages[page]
            moved = True
        if not moved:
            continue
        spelled = spell(citing, new_page, target, link)
        if link:
            replacement = f"{match.group('link')}{spelled}{match.group('lrest')}"
        else:
            replacement = f"`{spelled}`"
        end = match.end()
        if new_section is not None:
            replacement += f" §{new_section}"
            end = after.end()
        out.append(text[last : match.start()])
        out.append(replacement)
        last = end
        result.rewritten.append(
            f"{where}: {page}{f' §{sections}' if sections else ''} -> {new_page}"
            f"{f' §{new_section}' if new_section else (f' §{sections}' if sections else '')}"
        )
    out.append(text[last:])
    new_text = "".join(out)
    for match in EVIDENCE_LINE_RE.finditer(new_text):
        if match.group("page") in table.pages or any(old == match.group("page") for old, _ in table.sections):
            line = new_text.count("\n", 0, match.start()) + 1
            result.unresolved.append(
                f"{rel_citing}:{line}: evidence line cites {match.group('page')}: book_reanchor.py"
            )
    return new_text


def rewrite_points(table: Table, result: Result, write: bool) -> None:
    if not POINTS.is_file():
        return
    lines, changed = [], 0
    for line in POINTS.read_text(encoding="utf-8").splitlines():
        try:
            point = json.loads(line)
        except ValueError:
            lines.append(line)
            continue
        page = point.get("page")
        if page in table.pages:
            if table.pages[page] is None:
                result.unresolved.append(f"analysis/points.jsonl: a point of {page}, which was removed")
            else:
                point["page"] = table.pages[page]
                changed += 1
                line = json.dumps(point, ensure_ascii=False)
        lines.append(line)
    if changed:
        result.rewritten.append(f"analysis/points.jsonl: {changed} points moved")
        if write:
            POINTS.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--table", type=Path, default=TABLE, help="the redirect table (default maintenance/redirects.tsv)"
    )
    parser.add_argument("--dry-run", action="store_true", help="write nothing: list what it would do")
    args = parser.parse_args(argv)
    if not args.table.is_file():
        print(f"no table at {args.table}: nothing to move")
        return 0
    table = read_table(args.table)
    result = Result()
    for page in sorted(SKILL_ROOT.rglob("*.md")):
        if "cases/sources/" in page.as_posix():
            continue
        text = page.read_text(encoding="utf-8")
        new_text = rewrite_text(page, text, table, result)
        if new_text != text and not args.dry_run:
            page.write_text(new_text, encoding="utf-8")
    rewrite_points(table, result, not args.dry_run)
    for old, new in sorted(table.pages.items()):
        mapping = CASE_MAPS / f"{Path(old).stem}.json"
        if old.startswith("cases/") and mapping.is_file():
            result.rewritten.append(f"analysis/cases/{mapping.name}: deleted ({old} -> {new or 'removed'})")
            if not args.dry_run:
                mapping.unlink()
    print(f"{len(result.rewritten)} rewritten, {len(result.unresolved)} left for a person")
    for line in result.rewritten:
        print(f"  {line}")
    for line in result.unresolved:
        print(f"! {line}")
    return 1 if result.unresolved else 0


if __name__ == "__main__":
    sys.exit(main())
