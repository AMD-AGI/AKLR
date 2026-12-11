#!/usr/bin/env python3
"""The book's size, and whether a change keeps it from growing.

Counts the book's pages but the ISA manuals' transcriptions (`hardware/<arch>/cdna*/`, kept as AMD wrote them and
outside the budget) and the whole kernels under `cases/sources/`: pages, prose words (outside the front matter, fenced
code and HTML comments), words of code, the prose words under `## Evidence`, and bytes. A word is a run of letters and
digits (with `_`, `'`, `-`, `.` inside) or one CJK character.

    python maintenance/book_budget.py                         # totals, by folder, and the pages over a cap
    python maintenance/book_budget.py --against main          # the change since a revision: totals, words in and out
    python maintenance/book_budget.py --check main            # exit 1 if the change grows the book or a page over a cap
    python maintenance/book_budget.py --check main --weekly   # ... or shrinks the book less than a week's cut
    python maintenance/book_budget.py --json budget.json      # the counts, per page too

`--check` holds a change to these, against the revision it names:

- pages, prose words and bytes do not grow; with `--weekly`, pages drop by `WEEKLY_PAGES` and prose words by
  `WEEKLY_CUT` until they reach `TARGET_PAGES` and `TARGET_WORDS`, and do not grow after;
- the prose words the change removes are at least `REMOVE_PER_ADD` times those it adds (git's word diff of the
  counted pages, and every word of a counted page git does not track yet), and each page it adds goes with
  `PAGES_PER_NEW_PAGE` pages it removes;
- a page goes over no cap it was under (`CASE_WORDS` for a case page, `CARD_WORDS` for any other page;
  `TITLE_WORDS` for a title; `EVIDENCE_SHARE` of a page's prose under `## Evidence`); a page over a cap does not
  grow in what that cap measures, and one the change edits (git's diff names it, but for the case pages of its
  `sources`, which book_index.py writes, the links book_redirect.py moves, their text and `§n` with them, and a
  title made shorter) shrinks by `SHRINK_ON_EDIT`; a page
  the change adds is under every cap. The entry pages and the indexes have no word cap.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent

# what the budget leaves out: the ISA manuals as transcribed, and the kernels the case pages carry
EXCLUDED_PARTS = ("hardware/gfx950/cdna4/", "hardware/gfx942/cdna3/", "cases/sources/")
# pages with no word cap: the entries and the generated indexes
UNCAPPED = ("SKILL.md", "CONTRIBUTING.md", "INDEX.md")

CASE_WORDS = 3500
CARD_WORDS = 7000
TITLE_WORDS = 25
EVIDENCE_SHARE = 0.5
SHRINK_ON_EDIT = 0.10
WEEKLY_PAGES = 1
WEEKLY_CUT = 0.02
TARGET_PAGES = 160
TARGET_WORDS = 550_000
REMOVE_PER_ADD = 1.5
PAGES_PER_NEW_PAGE = 2

WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_'\-.]*|[㐀-鿿]")
FRONT_MATTER_RE = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
FENCE_RE = re.compile(r"^[ \t]*```.*?^[ \t]*```[^\n]*$", re.MULTILINE | re.DOTALL)
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
H2_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
TITLE_RE = re.compile(r"^title:\s*(.+?)\s*$", re.MULTILINE)


def words(text: str) -> int:
    return len(WORD_RE.findall(text))


@dataclass
class PageSize:
    path: str
    prose: int
    code: int
    evidence: int
    title: int
    size: int

    @property
    def cap(self) -> int | None:
        name = self.path.rsplit("/", 1)[-1]
        if name in UNCAPPED:
            return None
        return CASE_WORDS if self.path.startswith("cases/") else CARD_WORDS

    def measures(self) -> dict[str, float]:
        """What the caps hold the page to: its words, its title's words, the share of its prose under Evidence."""
        return {
            "words": self.prose + self.code,
            "title": self.title,
            "evidence": self.evidence / self.prose if self.prose else 0.0,
        }

    def over(self) -> dict[str, str]:
        """The caps the page is over, by measure, as words a reader can act on."""
        reasons = {}
        cap = self.cap
        if cap is not None and self.prose + self.code > cap:
            reasons["words"] = f"{self.prose + self.code} words > {cap}"
        if self.title > TITLE_WORDS:
            reasons["title"] = f"title {self.title} words > {TITLE_WORDS}"
        if cap is not None and self.prose and self.evidence > EVIDENCE_SHARE * self.prose:
            reasons["evidence"] = (
                f"Evidence {self.evidence / self.prose:.0%} of its prose > {EVIDENCE_SHARE:.0%}"
            )
        return reasons


def measure(path: str, text: str) -> PageSize:
    front = FRONT_MATTER_RE.match(text)
    body = text[front.end() :] if front else text
    title = TITLE_RE.search(front.group(1)) if front else None
    code = sum(words(m.group(0)) for m in FENCE_RE.finditer(body))
    prose = COMMENT_RE.sub("", FENCE_RE.sub("", body))
    evidence = 0
    headings = list(H2_RE.finditer(prose))
    for i, heading in enumerate(headings):
        if heading.group(1).strip().lower() == "evidence":
            end = headings[i + 1].start() if i + 1 < len(headings) else len(prose)
            evidence += words(prose[heading.end() : end])
    return PageSize(
        path=path,
        prose=words(prose),
        code=code,
        evidence=evidence,
        title=words(title.group(1).strip("'\"")) if title else 0,
        size=len(text.encode("utf-8")),
    )


def counted(path: str) -> bool:
    return path.endswith(".md") and not any(part in path for part in EXCLUDED_PARTS)


def pages_in_tree(root: Path) -> dict[str, PageSize]:
    out = {}
    for page in sorted(root.rglob("*.md")):
        rel = page.relative_to(root).as_posix()
        if counted(rel):
            out[rel] = measure(rel, page.read_text(encoding="utf-8", errors="replace"))
    return out


def _top() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], cwd=SKILL_ROOT, capture_output=True, text=True
    )
    return Path(out.stdout.strip()).resolve()


def _git(*args: str) -> str:
    """git run from the repository's top, so that paths in and out are the repository's."""
    return subprocess.run(["git", *args], cwd=_top(), capture_output=True, text=True, check=True).stdout


def _book_prefix() -> str:
    return SKILL_ROOT.resolve().relative_to(_top()).as_posix()


def pages_at(rev: str) -> dict[str, PageSize]:
    prefix = _book_prefix()
    out = {}
    for name in _git("ls-tree", "-r", "--name-only", rev, "--", prefix).splitlines():
        rel = name[len(prefix) + 1 :]
        if counted(rel):
            out[rel] = measure(rel, _git("show", f"{rev}:{name}"))
    return out


def untracked() -> list[str]:
    """The counted pages of the working tree that git does not track: `git diff` leaves them out."""
    prefix = _book_prefix()
    names = _git("ls-files", "--others", "--", prefix).splitlines()
    return [rel for rel in (name[len(prefix) + 1 :] for name in names) if counted(rel)]


# A case page among a page's `sources`, one a line: maintenance/book_index.py writes these, so a page whose diff
# is these lines alone was not edited (a page removed or renamed elsewhere changes them).
GENERATED_SOURCE_RE = re.compile(r"^[ \t]+-[ \t]+[\"']?cases/[\w.-]+\.md[\"']?[ \t]*$")
# What maintenance/book_redirect.py rewrites when a page is merged or removed: a link (its text too, which then
# names the old page), a page's path in a code span, and the section number after it. A line that differs from
# the one it replaces in these alone was not edited.
MOVED_REFERENCE_RE = re.compile(r"\[[^\]\n]*\]\([^)\s]*\)|`[\w./-]+\.md`|§\s?\d+")


def edited(rev: str) -> set[str]:
    """The counted pages the working tree changes against `rev`, by git's diff, but those whose change is the case
    pages of their `sources`, which maintenance/book_index.py writes, the references maintenance/book_redirect.py
    moves, and a shorter title: none of these is a reason to cut the page."""
    prefix = _book_prefix()
    names = _git("diff", "--name-only", rev, "--", prefix).splitlines()
    pages = {rel for rel in (name[len(prefix) + 1 :] for name in names) if counted(rel)}
    return {rel for rel in pages if not _not_an_edit(rev, f"{prefix}/{rel}")}


def _not_an_edit(rev: str, name: str) -> bool:
    diff = _git("diff", "-U0", "--no-color", rev, "--", name)
    changed = {"+": [], "-": []}
    for line in diff.splitlines():
        if (
            line[:1] in changed
            and not line.startswith(("+++", "---"))
            and not GENERATED_SOURCE_RE.match(line[1:])
        ):
            changed[line[0]].append(line[1:])
    titles = {sign: [line for line in changed[sign] if TITLE_RE.fullmatch(line)] for sign in "+-"}
    if len(titles["+"]) == len(titles["-"]) == 1:
        new, old = (words(TITLE_RE.fullmatch(titles[sign][0]).group(1).strip("'\"")) for sign in "+-")
        if new < old:  # a shorter title is a cut of its own
            for sign in "+-":
                changed[sign].remove(titles[sign][0])
    # book_redirect.py may join a reference split over two lines, so the text is compared, not its lines
    added, removed = (" ".join(MOVED_REFERENCE_RE.sub("@", " ".join(changed[sign])).split()) for sign in "+-")
    return bool(diff.strip()) and added == removed


def words_in_and_out(rev: str) -> tuple[int, int]:
    """Prose and code words the working tree adds and removes against `rev`, by git's word diff of the counted
    pages; every word of a counted page git does not track yet is added."""
    prefix = _book_prefix()
    diff = _git("diff", "--word-diff=porcelain", "--no-color", "-U0", rev, "--", prefix)
    added = removed = 0
    path = ""
    for line in diff.splitlines():
        if line.startswith("+++ ") or line.startswith("--- "):
            name = line[4:].split("/", 1)[-1] if line[4:] != "/dev/null" else ""
            if name:
                path = name[len(prefix) + 1 :] if name.startswith(prefix + "/") else name
            continue
        if not counted(path):
            continue
        if line.startswith("+"):
            added += words(line[1:])
        elif line.startswith("-"):
            removed += words(line[1:])
    for rel in untracked():
        added += words((SKILL_ROOT / rel).read_text(encoding="utf-8", errors="replace"))
    return added, removed


@dataclass
class Totals:
    pages: int = 0
    prose: int = 0
    code: int = 0
    evidence: int = 0
    size: int = 0
    by_folder: dict = field(default_factory=dict)


def totals(pages: dict[str, PageSize]) -> Totals:
    t = Totals()
    for page in pages.values():
        t.pages += 1
        t.prose += page.prose
        t.code += page.code
        t.evidence += page.evidence
        t.size += page.size
        folder = page.path.split("/", 1)[0] if "/" in page.path else "."
        row = t.by_folder.setdefault(folder, {"pages": 0, "prose": 0, "code": 0})
        row["pages"] += 1
        row["prose"] += page.prose
        row["code"] += page.code
    return t


def describe(t: Totals) -> list[str]:
    lines = [
        f"{t.pages} pages, {t.prose} prose words ({t.evidence} under Evidence), {t.code} words of code, {t.size} bytes",
        "",
        "folder  pages  prose  code",
    ]
    for folder, row in sorted(t.by_folder.items(), key=lambda kv: -kv[1]["prose"]):
        lines.append(f"{folder}  {row['pages']}  {row['prose']}  {row['code']}")
    return lines


def check(old: dict[str, PageSize], new: dict[str, PageSize], weekly: bool, rev: str) -> list[str]:
    """What the working tree breaks of the budget against `rev`'s pages."""
    t_old, t_new = totals(old), totals(new)
    broken = []
    for what, before, after in (
        ("pages", t_old.pages, t_new.pages),
        ("prose words", t_old.prose, t_new.prose),
        ("bytes", t_old.size, t_new.size),
    ):
        if after > before:
            broken.append(f"{what} grew: {before} -> {after}")
    if weekly:
        if t_old.pages > TARGET_PAGES and t_new.pages > max(TARGET_PAGES, t_old.pages - WEEKLY_PAGES):
            broken.append(
                f"pages {t_old.pages} -> {t_new.pages}: a week cuts {WEEKLY_PAGES} until {TARGET_PAGES}"
            )
        if t_old.prose > TARGET_WORDS and t_new.prose > max(TARGET_WORDS, (1 - WEEKLY_CUT) * t_old.prose):
            broken.append(
                f"prose words {t_old.prose} -> {t_new.prose}: a week cuts {WEEKLY_CUT:.0%} until {TARGET_WORDS}"
            )
    added, removed = words_in_and_out(rev)
    if added and removed < REMOVE_PER_ADD * added:
        broken.append(f"words added {added}, removed {removed}: remove {REMOVE_PER_ADD}x what you add")
    new_pages = sorted(set(new) - set(old))
    gone_pages = sorted(set(old) - set(new))
    if new_pages and len(gone_pages) < PAGES_PER_NEW_PAGE * len(new_pages):
        broken.append(
            f"{len(new_pages)} page(s) added ({', '.join(new_pages)}), {len(gone_pages)} removed: "
            f"remove {PAGES_PER_NEW_PAGE} for each one added"
        )
    changed = edited(rev)
    for path, page in sorted(new.items()):
        reasons = page.over()
        if not reasons:
            continue
        before = old.get(path)
        if before is None:
            broken.append(f"{path} is new and over a cap: {'; '.join(reasons.values())}")
            continue
        was_over, now, then = before.over(), page.measures(), before.measures()
        newly = [reason for what, reason in reasons.items() if what not in was_over]
        grown = [reason for what, reason in reasons.items() if what in was_over and now[what] > then[what]]
        shrunk = page.prose + page.code <= (1 - SHRINK_ON_EDIT) * (before.prose + before.code)
        if newly:
            broken.append(f"{path} goes over a cap: {'; '.join(newly)}")
        if grown:
            broken.append(f"{path} is over a cap and the change grows it: {'; '.join(grown)}")
        if path in changed and not newly and not grown and not shrunk:
            broken.append(
                f"{path} is over a cap ({'; '.join(reasons.values())}) and the change cuts it by less than "
                f"{SHRINK_ON_EDIT:.0%}"
            )
    return broken


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--against", metavar="REV", help="show the change since this revision")
    parser.add_argument(
        "--check", metavar="REV", help="exit 1 if the change since this revision breaks the budget"
    )
    parser.add_argument(
        "--weekly", action="store_true", help="with --check: also hold the change to a week's cut"
    )
    parser.add_argument("--json", type=Path, help="also write the counts here")
    args = parser.parse_args(argv)

    new = pages_in_tree(SKILL_ROOT)
    t_new = totals(new)
    print("\n".join(describe(t_new)))
    over = {path: page.over() for path, page in new.items() if page.over()}
    print(f"\n{len(over)} pages over a cap")
    for path, reasons in sorted(over.items()):
        print(f"- {path}: {'; '.join(reasons.values())}")

    rev = args.check or args.against
    status = 0
    if rev:
        old = pages_at(rev)
        t_old = totals(old)
        added, removed = words_in_and_out(rev)
        print(
            f"\nagainst {rev}: pages {t_old.pages} -> {t_new.pages}, prose words {t_old.prose} -> {t_new.prose}, "
            f"bytes {t_old.size} -> {t_new.size}; words added {added}, removed {removed}; "
            f"pages added {len(set(new) - set(old))}, removed {len(set(old) - set(new))}"
        )
        if args.check:
            broken = check(old, new, args.weekly, rev)
            for line in broken:
                print(f"BUDGET: {line}")
            status = 1 if broken else 0
    if args.json:
        payload = {"totals": asdict(t_new), "pages": {path: asdict(page) for path, page in new.items()}}
        args.json.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return status


if __name__ == "__main__":
    sys.exit(main())
