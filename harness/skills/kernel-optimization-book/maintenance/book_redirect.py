#!/usr/bin/env python3
"""Move the book's references when pages are merged or removed, as maintenance/redirects.tsv says.

Each line of the table, tab-separated, says where a page or one of its sections went:

    old.md          new.md       the page went to new.md whole; its numbered sections keep their numbers there
    old.md §3       new.md §5    section 3 went to section 5 of new.md (a merge renumbers what it moves)
    old.md          -            the page was removed with nothing in its place

    python maintenance/book_redirect.py --dry-run   # the references it would rewrite, and those it cannot
    python maintenance/book_redirect.py             # rewrite them in every page and in the measured points

Rewritten, outside fenced code: a Markdown link and a path alone in a code span (resolved from the citing page as
maintenance/book_lint.py resolves it, to a page that is there or that the table moves), with the `§n` after it; the
`page` of the measured points kept beside the book. A removed case page's mapping to its kernels, kept beside the
book too, is deleted. Not rewritten, and listed, so that a person
fixes them: a `§n` of a page that went elsewhere and whose sections the table renumbers but not that one (a page
that stays keeps the numbers of the sections it keeps), a reference to a removed page, a section list or range
(`§3–5`, `§2–§4`, `§3, §7`) of a page that went elsewhere, a list, range or subsection (`§3.2`) that takes in a
section the table moves, an evidence line `- S<n> page.md:<line>`, which maintenance/book_reanchor.py moves, one
`- S<n> page.md:` with no line, and the mapping of a case page that went elsewhere, whose kernels and contracts go
into the new page's by hand. Run maintenance/book_index.py and maintenance/book_lint.py after it.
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
# the measured points and the case pages' mappings to kernels, beside the book with the tools that read them
KERNEL_BOOK = SKILL_ROOT.parent.parent / "scripts" / "kernel_book"
POINTS = KERNEL_BOOK / "points.jsonl"
CASE_MAPS = KERNEL_BOOK / "cases"

FENCE_RE = re.compile(r"^[ \t]*```.*?^[ \t]*```[^\n]*$", re.MULTILINE | re.DOTALL)
# a link or a path alone in a code span, then an optional section reference
REF_RE = re.compile(
    r"(?P<link>\[[^\]]*\]\()(?P<ltarget>[^)\s#]+\.md)(?P<lrest>(?:#[^)]*)?\))"
    r"|`(?P<ctarget>[\w./-]+\.md)`"
)
# the section reference after a page, whole: one section (`§3`, `§3.2`), or a range or list of them (`§3–5`, `§2–§4`,
# `§3, §7`, `§3 and §7`)
SECTION_AFTER_RE = re.compile(
    r"\s*§\s?\d+(?:\.\d+)*(?:(?:\s*[–-]\s*(?:§\s?)?|\s*,\s*§\s?|\s+(?:and|or)\s+§\s?)\d+(?:\.\d+)*)*"
)
SINGLE_SECTION_RE = re.compile(r"§\s?(?P<number>\d+)(?P<sub>(?:\.\d+)*)")
EVIDENCE_LINE_RE = re.compile(r"^- S\d+ (?P<page>[\w./-]+\.md)(?P<line>:\d+)?", re.MULTILINE)
ENTRY_RE = re.compile(r"^(?P<page>[\w./-]+\.md)(?:\s*§\s?(?P<section>\d+))?$")


@dataclass
class Table:
    pages: dict = field(default_factory=dict)  # old page -> new page, or None when removed
    sections: dict = field(default_factory=dict)  # (old page, section) -> (new page, section)

    def renumbered(self, page: str) -> set[str]:
        """The sections of `page` the table moves."""
        return {section for old, section in self.sections if old == page}

    def moves(self, page: str) -> bool:
        return page in self.pages or bool(self.renumbered(page))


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


def resolve(citing: Path, target: str, link: bool, table: Table) -> str | None:
    """The book path a reference names: a link from the citing page's folder; a code span from there or from the
    book's root, whichever names a page that is there or that the table moves (it may be deleted already)."""
    bases = [citing.parent] if link else [citing.parent, SKILL_ROOT]
    for base in bases:
        candidate = (base / target).resolve()
        try:
            rel = candidate.relative_to(SKILL_ROOT.resolve()).as_posix()
        except ValueError:
            continue
        if link or candidate.is_file() or table.moves(rel):
            return rel
    return None


def section_numbers(ref: str) -> set[str]:
    """The sections a section reference names, by their top-level number, those inside a range included."""
    numbers = set()
    for part in re.split(r",|\band\b|\bor\b", ref):
        ends = [int(n) for n in re.findall(r"(\d+)(?:\.\d+)*", part)]
        if ends:
            numbers.update(str(n) for n in range(min(ends), max(ends) + 1))
    return numbers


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
        page = resolve(citing, target, link, table)
        if page is None or not table.moves(page):
            continue
        after = SECTION_AFTER_RE.match(text, match.end())
        ref = after.group(0).strip() if after else ""
        single = SINGLE_SECTION_RE.fullmatch(ref)
        line = text.count("\n", 0, match.start()) + 1
        where = f"{rel_citing}:{line}"
        new_page, new_section = page, None
        if single and not single.group("sub") and (page, single.group("number")) in table.sections:
            new_page, new_section = table.sections[(page, single.group("number"))]
        elif page in table.pages:
            if table.pages[page] is None:
                result.unresolved.append(f"{where}: cites {page}, which was removed")
                continue
            if ref and not single:
                result.unresolved.append(f"{where}: cites {page} {ref}: a list or range, move it by hand")
                continue
            if ref and table.renumbered(page):
                result.unresolved.append(
                    f"{where}: cites {page} {ref}: the table renumbers its sections but not this"
                )
                continue
            new_page = table.pages[page]
        else:
            # the page stays: a list, range or subsection that takes in a section the table moves is a person's
            if ref and section_numbers(ref) & table.renumbered(page):
                result.unresolved.append(
                    f"{where}: cites {page} {ref}: a list, range or subsection of a section the table moves, "
                    "move it by hand"
                )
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
            f"{where}: {page}{f' {ref}' if ref else ''} -> {new_page}"
            f"{f' §{new_section}' if new_section else (f' {ref}' if ref else '')}"
        )
    out.append(text[last:])
    new_text = "".join(out)
    for match in EVIDENCE_LINE_RE.finditer(new_text):
        page = resolve(citing, match.group("page"), False, table)
        if page is None:
            continue
        line = new_text.count("\n", 0, match.start()) + 1
        if match.group("line") and table.moves(page):
            result.unresolved.append(f"{rel_citing}:{line}: evidence line cites {page}: book_reanchor.py")
        elif not match.group("line") and page in table.pages:
            # what it says of the page (`its E1–E3`) may not hold of the new one: a person reads it again
            went = f"went to {table.pages[page]}" if table.pages[page] else "was removed"
            result.unresolved.append(
                f"{rel_citing}:{line}: evidence line cites {page}, which {went}, with no line: fix it by hand"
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
                result.unresolved.append(f"kernel_book/points.jsonl: a point of {page}, which was removed")
            else:
                point["page"] = table.pages[page]
                changed += 1
                line = json.dumps(point, ensure_ascii=False)
        lines.append(line)
    if changed:
        result.rewritten.append(f"kernel_book/points.jsonl: {changed} points moved")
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
        if not old.startswith("cases/") or not mapping.is_file():
            continue
        if new is None:
            result.rewritten.append(f"kernel_book/cases/{mapping.name}: deleted ({old} removed)")
            if not args.dry_run:
                mapping.unlink()
        else:
            # its kernels and contracts are not to be lost: the new page's entries and rows take them by hand
            result.unresolved.append(
                f"kernel_book/cases/{mapping.name}: {old} went to {new}: merge its sources and contracts into "
                f"kernel_book/cases/{Path(new).stem}.json by hand, then delete it"
            )
    print(f"{len(result.rewritten)} rewritten, {len(result.unresolved)} left for a person")
    for line in result.rewritten:
        print(f"  {line}")
    for line in result.unresolved:
        print(f"! {line}")
    return 1 if result.unresolved else 0


if __name__ == "__main__":
    sys.exit(main())
