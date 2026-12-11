#!/usr/bin/env python3
"""Lint the kernel optimization book, its language folders included, against CONTRIBUTING.md.

Pages of the new kinds (technique, pattern, op, case, pitfall, language-note, topic, method) and SKILL.md are held
to the rules: an error fails the run. Pages written before the rules (kinds language, index, reference,
and pages without front matter) only get warnings until they are converted.

    python maintenance/book_lint.py                     # the whole skill
    python maintenance/book_lint.py moe/foo.md          # some pages
    python maintenance/book_lint.py --stale 0.3.2       # pages and evidence lines checked against another FlyDSL version
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


def _repository_of(skill_root: Path) -> Path:
    """The repository a skill in place sits in: <repo>/harness/skills/<skill>."""
    return skill_root.parents[2] if len(skill_root.parents) > 2 else skill_root


# --skill-root lints another skill by the same rules; --repo-root names the repository of a copy of the skill.
SKILL_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = _repository_of(SKILL_ROOT)
# Where the skill sits in its repository: SKILL_ROOT, unless SKILL_ROOT is a copy outside REPO_ROOT.
HOME_ROOT = SKILL_ROOT
# Off under --cites-host-repository, for a skill linted by these rules that is not the book.
CHECK_HOST_REPOSITORY = True
# The architectures a page may cover, and every name each goes by (ISA family, product). A page names only the
# architectures of its own `gens` (gfx950 when it has none); SKILL.md, CONTRIBUTING.md and index pages may name any.
ARCH_NAMES = {
    "gfx950": frozenset({"gfx950", "CDNA4", "MI350", "MI355"}),
    "gfx942": frozenset({"gfx942", "CDNA3", "MI300", "MI308", "MI325"}),
}
DEFAULT_GENS = ("gfx950",)
# Whole names and family forms (gfx9, gfx95x, gfx94*); the `*` of a bold `**gfx950**` is not a wildcard.
ARCH_TOKEN_RE = re.compile(r"\bgfx\d{1,4}(?:[a-z]\b|\*(?!\*)|\b)|\bCDNA ?\d\b|\bMI\d{3}X?\b")
PINNED_FLYDSL = "0.3.2"
# The Triton the pages under triton/ and the cases of Triton kernels were checked against; they give it in `triton`
# where other pages give `flydsl`.
PINNED_TRITON = "3.8.0"
SKILL_MD_MAX_LINES = 150  # forge-loop inlines SKILL.md into every round's prompt
SKILL_MD_MAX_BYTES = 12_000  # of the body it inlines; the front matter is stripped
CARD_MAX_LINES = 600
CASE_MAX_LINES = 300  # a run reads its case page first: what to try, not every measured size

# Not knowledge pages: the ISA chapters, code snapshots, review notes and the scripts.
SKIP_PARTS = ("gfx950/cdna4/", "gfx942/cdna3/", "reference/", "maintenance/", "analysis/")

NEW_KINDS = (
    "technique",
    "pattern",
    "op",
    "case",
    "pitfall",
    "language-note",
    "topic",
    "method",
)
LEGACY_KINDS = ("language", "index", "reference")

REQUIRED_FIELDS = {
    "technique": (
        "title",
        "lever",
        "ops",
        "dtypes",
        "regimes",
        "gens",
        "flydsl",
        "basis",
    ),
    "pattern": ("title", "signals", "ops", "gens", "flydsl", "basis"),
    "op": ("title", "ops", "dtypes", "gens", "flydsl", "basis"),
    "case": (
        "title",
        "ops",
        "dtypes",
        "regimes",
        "accuracy",
        "gens",
        "flydsl",
        "basis",
        "measured",
    ),
    "pitfall": ("title", "scope", "gens", "flydsl", "basis"),
    "language-note": ("title", "gens", "flydsl", "basis", "sources"),
    "topic": ("title", "ops", "dtypes", "regimes", "gens", "flydsl"),
    "method": ("title", "ops", "gens", "flydsl"),
}
REQUIRED_SECTIONS = {
    "technique": (
        "What it does",
        "How to write it",
        "When it applies",
        "Counter-signals",
        "How to confirm it took effect",
        "Cost and risk",
        "Evidence",
    ),
    "pattern": (
        "Symptom",
        "Likely causes",
        "Rule out first",
        "Candidate techniques",
        "Evidence",
    ),
    "op": (
        "What it computes",
        "Bottleneck by regime",
        "Techniques that apply",
        "Kernels to start from",
    ),
    "case": (
        "Applies when",
        "Counter-signals",
        "Mechanism",
        "Result",
    ),
    "pitfall": ("Symptom", "Root cause", "How to detect", "Fix or workaround", "Scope"),
    "language-note": (),
    "topic": ("Route here when",),
    "method": ("Route here when",),
}
# run_ref is optional: a measurement with no public record (commit, PR, CI run, URL) states the result alone.
MEASURED_KEYS = ("metric", "value", "gpu", "workload", "date")

BASIS_RE = re.compile(r"^(source-semantics|measured N=\d+\b.*|single-observation)$")
FORBIDDEN_HEADING_RE = re.compile(
    r"^#{2,4}\s+(tried|what we tried|track record|history|timeline|changelog|attempts?)\b",
    re.IGNORECASE | re.MULTILINE,
)
# Every way a measured number has been marked; only the first form below is accepted on a new page.
FIELD_ANY_RE = re.compile(r"\*\(field\b[^)]*\)\*|\*field:\*|\(field:[^)]*\)")
FIELD_CANON_RE = re.compile(r"\*\(field,\s*(E\d+(?:,\s*E\d+)*)\)\*")
EVIDENCE_E_RE = re.compile(r"^-\s+(E\d+)\s+\[(\d{4}-\d{2}),([^\]]*)\](.*)$")
# an S line cites public source as file:line, or states what source without a public copy does
EVIDENCE_S_RE = re.compile(r"^-\s+(S\d+)\s+\S")
N_RE = re.compile(r"\bN=(\d+|\?)")
TOOLCHAIN_RE = re.compile(r"\bFlyDSL\s+(\d[\w.+-]*|\?)")
CHECK_RE = re.compile(r"\bcheck:\s+(checks/[\w./+-]+\.py)\b")
# An evidence line a statement cites must name a test case with a frozen result (--require-checks: an error;
# otherwise a warning, counted). Statements under this heading are records nobody could test here.
REQUIRE_CHECKS = False


def frozen_checks() -> frozenset[str]:
    """The test cases with a frozen result, by the name evidence lines cite them under. The test cases are kept
    outside the book; this list is what the book knows of them: name, the day frozen, the places frozen."""
    return _frozen_checks(SKILL_ROOT / "maintenance" / "frozen_checks.txt")


@functools.cache
def _frozen_checks(listing: Path) -> frozenset[str]:
    if not listing.is_file():
        return frozenset()
    return frozenset(line.split("\t")[0] for line in listing.read_text().splitlines() if line.strip())


# The tools that compute an op's floor and nearest measurements from its schema run on the host repository's
# contracts: they import it and name its kernels. So does the tool that writes the whole kernels of the case pages
# from its kernel definitions. Pages do not.
RUNS_ON_HOST_REPOSITORY = (
    "analysis/roofline.py",
    "analysis/advise.py",
    "maintenance/book_case_kernels.py",
    "maintenance/book_sources.py",
)
UNVERIFIED_HEADING = "unverified records"
# This is a public repository: a page names no file of one machine, wherever it appears.
LOCAL_TRACE_RE = re.compile(r"\blocal:(?=[/~])|(?<![\w$}/.-])/workspace/code/|/shared_nfs\b")
# The book cites nothing of the repository it is kept in: not its name, its files, the names and hashes of its
# kernel definitions, its commands, its pull requests, commits or CI runs. Each entry is one of those: what the
# match is, and the pattern. Citations of other repositories are written `owner/repo@commit:path:line` and
# `owner/repo#<n>`, which none of these match.
HOST_REPOSITORY = (
    (
        "names the repository this book is kept in",
        re.compile(r"(?<![a-z0-9])aklr(?![a-z0-9])", re.IGNORECASE),
    ),
    (
        "is the hash of a kernel definition file",
        re.compile(
            r"(?<![\w.@-])[0-9a-f]{16}(?![\w-])|(?<![\w.@/-])[0-9a-f]{4,12}(?:…|\.\.\.)"
            r"|\b(?:flydsl|triton|gluon|hip|tilelang):[a-z][a-z0-9_]*:[0-9a-f]{12}\b"
        ),
    ),
    (
        "is the name of a kernel definition or of its contract",
        re.compile(
            r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)*_n\d+_k\d+\b"
            r"|(?<![\w/.-])[a-z][a-z0-9_]*@\d+\.\d+\b"
            r"|\.json#|\bimpls/(?:flydsl|triton|hip)/"
        ),
    ),
    (
        "is a path of the repository this book is kept in",
        re.compile(
            r"(?<![\w./:@-])(?:harness|benchmarks|\.github)/[\w./-]+"
            r"|(?<![\w./:@-])tests/(?:core|ops|plugins|benchmarks)/[\w./-]*"
            r"|(?<![\w./-])stack\.json\b"
        ),
    ),
    (
        "is a pull request or issue number with no repository",
        re.compile(r"(?<![\w/&#])#\d{2,5}(?![\w-])|\bPR #?\d+\b"),
    ),
    ("is a commit of the repository this book is kept in", re.compile(r"\bmain(?: at)? [0-9a-f]{7,40}\b")),
    (
        "is a CI run or a measurement profile of the repository this book is kept in",
        re.compile(r"\b(?:CI )?run \d{9,}\b|\bruns/\d{6,}\b|\bmeasurement profile \d+\b", re.IGNORECASE),
    ),
)
# In files that are not pages (ISA snapshots, review notes) hexadecimal words and `#<n>` are the source's own.
HOST_REPOSITORY_ALWAYS = (0, 3, 5, 6)
# `sources` names what a page rests on. Public source of another repository at a fixed revision (a commit or a
# tag, not a branch), or a URL; a note in parentheses may follow either. And the book's own case pages, as paths
# from its root: a kernel with no public copy is no source, it is written up as a case page.
SOURCE_RE = re.compile(
    r"^(?:https?://\S+|[\w.-]+/[\w.-]+@(?!(?:main|master|HEAD)(?:[: ]|$))[\w.-]+(?::\S+)?)(?: \([^()]*\))?$"
)
CASES_FOLDER = "cases"
CASE_SOURCE_RE = re.compile(rf"^{CASES_FOLDER}/[\w.-]+\.md$")
CODE_SECTION_RE = re.compile(r"^## Code\s*$", re.MULTILINE)
ABSOLUTE_RE = re.compile(r"\b(always|never)\b", re.IGNORECASE)
MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s#]+)(?:#[^)]*)?\)")
CODE_PATH_RE = re.compile(r"`([\w./-]+\.md)`")
SECTION_REF_RE = re.compile(
    r"(?:`([\w./-]+\.md)`|\]\(([\w./-]+\.md)\))\s*§\s?(\d+(?:\s*[–-]\s*\d+)?(?:\s*,\s*§\s?\d+(?:\s*[–-]\s*\d+)?)*)"
)
# `## 3. Title`: the number of a section. `### 2.1 …` and `### 1.5× faster` are not numbered sections.
NUMBERED_HEADING_RE = re.compile(r"^#{1,4}[ \t]+(?:Chapter[ \t]+)?(\d+)\.(?!\d)", re.MULTILINE)
# `path.md §3` inside one code span: the section is not checked there
SPAN_SECTION_RE = re.compile(r"`([\w./-]+\.md)\s*§[^`\n]*`")
FENCE_RE = re.compile(r"^[ \t]*```.*?^[ \t]*```", re.MULTILINE | re.DOTALL)
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
H2_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
BLOCK_START_RE = re.compile(r"^\s*(?:[-*+]\s|\d+\.\s|\|)")


@dataclass(frozen=True)
class Issue:
    level: str  # "error" or "warn"
    path: str
    line: int
    message: str

    def __str__(self) -> str:
        tag = "ERROR" if self.level == "error" else "warn "
        return f"{tag} {self.path}:{self.line}: {self.message}"


@dataclass
class Page:
    path: Path
    text: str
    front: dict | None
    body: str
    body_line: int  # 1-based line of the body's first line
    front_error: str | None = None  # set when the front matter is not valid YAML

    @property
    def rel(self) -> str:
        if self.path.is_relative_to(SKILL_ROOT):
            return self.path.relative_to(SKILL_ROOT).as_posix()
        return self.path.as_posix()

    @property
    def kind(self) -> str:
        if self.path.name == "SKILL.md":  # the book's and each language folder's
            return "entry"
        if self.path.name == "CONTRIBUTING.md":
            return "guide"
        if self.front is None:
            return "untyped"
        if "kind" in self.front:
            return str(self.front["kind"])
        if "name" in self.front and "description" in self.front:
            return "upstream"  # a copy of one of FlyDSL's own skills
        return "untyped"


@dataclass(frozen=True)
class Evidence:
    ident: str
    line: int
    n: str | None  # "3", "?" or None for an S line
    flydsl: str | None  # the FlyDSL version the line names
    check: str | None = None  # the test case that measures the line: `check: checks/<order>/check_1.py`


def _flat_front(text: str) -> dict:
    """Top-level `key: value` pairs, for front matter that is not valid YAML."""
    front: dict = {}
    for line in text.splitlines():
        match = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
        if match:
            front[match.group(1)] = match.group(2).strip() or None
    return front


def _parse_front(text: str) -> tuple[dict, str | None]:
    """The front matter and, when it is not valid YAML, why."""
    try:
        import yaml
    except ImportError:
        return _flat_front(text), None
    try:
        loaded = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return _flat_front(text), str(exc).splitlines()[0]
    if not isinstance(loaded, dict):
        return _flat_front(text), "front matter is not a mapping"
    return loaded, None


def read_page(path: Path) -> Page:
    text = path.read_text(encoding="utf-8")
    if text.startswith("---\n"):
        end = text.find("\n---", 4)
        if end != -1:
            front, error = _parse_front(text[4:end])
            body_start = text.find("\n", end + 1) + 1
            front_lines = text[:body_start].count("\n")
            return Page(path, text, front, text[body_start:], front_lines + 1, error)
    return Page(path, text, None, text, 1)


def _prose(body: str) -> str:
    """The body with fenced code and HTML comments blanked out; offsets into it are offsets into the body."""

    def blank(match: re.Match) -> str:
        return re.sub(r"[^\n]", " ", match.group(0))

    return COMMENT_RE.sub(blank, FENCE_RE.sub(blank, body))


def _line_of(page: Page, offset: int) -> int:
    return page.body_line + page.body[:offset].count("\n")


def _sections(prose: str) -> dict[str, tuple[int, str]]:
    """Each H2 section's lowercased title -> (offset of its text, its text)."""
    heads = list(H2_RE.finditer(prose))
    out = {}
    for i, head in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(prose)
        out[head.group(1).strip().lower()] = (head.end(), prose[head.end() : end])
    return out


def _blocks(prose: str) -> Iterable[tuple[int, str]]:
    """Paragraphs, list items and table rows, with their offsets."""
    start, lines, offset = 0, [], 0
    for line in prose.splitlines(keepends=True):
        if not line.strip() or BLOCK_START_RE.match(line):
            if lines:
                yield start, "".join(lines)
            start, lines = offset, ([line] if line.strip() else [])
        else:
            if not lines:
                start = offset
            lines.append(line)
        offset += len(line)
    if lines:
        yield start, "".join(lines)


def _resolve(page: Page, target: str) -> Path | None:
    """Relative to the page, else to the skill; a path whose first part is a top-level folder of the repository
    and not of the skill (`aklr/`, `aiter/`) is relative to the repository root; a bare file name may also sit one
    folder below the page. A path that leaves the skill (`flydsl/`) is also relative to where
    the page sits in the repository, which a copy of the skill is not in; one that stays in it is the copy's.
    """
    bases = [page.path.parent, SKILL_ROOT]
    if HOME_ROOT != SKILL_ROOT and page.path.is_relative_to(SKILL_ROOT):
        home = HOME_ROOT / page.path.parent.relative_to(SKILL_ROOT)
        if not (home / target).resolve().is_relative_to(HOME_ROOT.resolve()):
            bases.append(home)
    first = target.split("/", 1)[0]
    if "/" in target and (REPO_ROOT / first).is_dir() and not (SKILL_ROOT / first).exists():
        bases.append(REPO_ROOT)
    if "/" not in target:
        bases += [p for p in sorted(page.path.parent.iterdir()) if p.is_dir()]
    for base in bases:
        if (base / target).exists():
            return base / target
    return None


def _skill_local(target: str) -> bool:
    """A `code` path meant as a page of this skill; other `.md` paths in code spans name files in other repositories."""
    first = target.split("/", 1)[0]
    if "/" not in target:
        # A bare name is a page of this skill; name another repository's file by its path (`docs/x.md`).
        return True
    return (SKILL_ROOT / first).is_dir()


def _links(page: Page) -> Iterable[tuple[re.Match, str]]:
    """The links of a page's text, outside fenced code: Markdown links, and paths alone in a code span that name a
    page of this skill. Each with its target."""
    prose = _prose(page.body)
    for regex in (MD_LINK_RE, CODE_PATH_RE):
        for match in regex.finditer(prose):
            target = match.group(1)
            if "<" in target or "*" in target or target.startswith(("http://", "https://", "mailto:")):
                continue
            if regex is CODE_PATH_RE and not _skill_local(target):
                continue
            yield match, target


def check_links(page: Page, level: str) -> Iterable[Issue]:
    prose = _prose(page.body)
    seen = set()
    for match, target in _links(page):
        if target in seen:
            continue
        seen.add(target)
        path = _resolve(page, target)
        if path is None:
            yield Issue(
                level,
                page.rel,
                _line_of(page, match.start()),
                f"link does not resolve: {target}",
            )
        elif CHECK_HOST_REPOSITORY and not path.resolve().is_relative_to(SKILL_ROOT.resolve()):
            yield Issue(
                "error",
                page.rel,
                _line_of(page, match.start()),
                f"link leaves the book: {target}; the book cites nothing of the repository it is kept in "
                "(CONTRIBUTING.md § What not to write)",
            )
    for match in SPAN_SECTION_RE.finditer(prose):
        yield Issue(
            level,
            page.rel,
            _line_of(page, match.start()),
            f"`{match.group(1)} §…` in one code span is not checked: close the span after the path",
        )
    for match in SECTION_REF_RE.finditer(prose):
        target = match.group(1) or match.group(2)
        path = _resolve(page, target)
        if path is None:
            continue
        numbers = set(NUMBERED_HEADING_RE.findall(_prose(read_page(path).body)))
        for cited in re.findall(r"\d+", match.group(3)):
            if cited not in numbers:
                yield Issue(
                    level,
                    page.rel,
                    _line_of(page, match.start()),
                    f"{target} has no section {cited}",
                )


# A page says when it applies by mechanism and shape, never by training or inference phase: the same kernels run in
# both. Titles, file names and `regimes` must not carry a phase word.
PHASE_WORDS = (
    "training",
    "inference",
    "forward",
    "backward",
    "fwd",
    "bwd",
    "dgrad",
    "wgrad",
    "prefill",
    "decode",
)
PHASE_RE = re.compile(r"(?<![a-z0-9])(" + "|".join(PHASE_WORDS) + r")(?![a-z0-9])", re.IGNORECASE)


def check_phase(page: Page) -> Iterable[Issue]:
    stem = Path(page.rel).stem.replace("_", " ")
    hit = PHASE_RE.search(stem)
    if hit:
        yield Issue(
            "error", page.rel, 1, f"file name scopes the page by phase (`{hit.group(1)}`); name the mechanism"
        )
    front = page.front or {}
    hit = PHASE_RE.search(str(front.get("title") or ""))
    if hit:
        yield Issue(
            "error",
            page.rel,
            1,
            f"title scopes the page by phase (`{hit.group(1)}`); state the mechanism or shape",
        )
    regimes = front.get("regimes") or []
    for regime in regimes if isinstance(regimes, list) else [regimes]:
        hit = PHASE_RE.search(str(regime))
        if hit:
            yield Issue(
                "error",
                page.rel,
                1,
                f"`regimes` entry `{regime}` is a phase; give the shape or mechanism it stands for",
            )


def check_front(page: Page) -> Iterable[Issue]:
    kind, front = page.kind, page.front or {}
    pin = _pin(page)
    for field in REQUIRED_FIELDS[kind]:
        if field == "flydsl":
            field = pin
        if front.get(field) in (None, "", []):
            others = (
                ", or `triton` for a Triton or Gluon kernel, or `hip` for a HIP kernel"
                if kind == "case" and field == "flydsl"
                else ""
            )
            yield Issue("error", page.rel, 1, f"front matter lacks `{field}`{others} (kind {kind})")
    triton = str(front.get("triton") or "")
    if triton and triton != PINNED_TRITON:
        yield Issue(
            "warn",
            page.rel,
            1,
            f"pinned to Triton {triton}, the skill is on {PINNED_TRITON}: re-check",
        )
    basis = str(front.get("basis") or "")
    if basis and not BASIS_RE.match(basis):
        yield Issue(
            "error",
            page.rel,
            1,
            f"basis `{basis}` is not source-semantics, measured N=<k> or single-observation",
        )
    flydsl = str(front.get("flydsl") or "")
    if flydsl and flydsl != PINNED_FLYDSL:
        yield Issue(
            "warn",
            page.rel,
            1,
            f"pinned to FlyDSL {flydsl}, the skill is on {PINNED_FLYDSL}: re-check",
        )
    sources = _sources(page)
    for entry in sources:
        if CASE_SOURCE_RE.match(entry):
            continue  # a case page of the book: check_cases
        if CHECK_HOST_REPOSITORY and not SOURCE_RE.match(entry):
            yield Issue(
                "error",
                page.rel,
                1,
                f"`sources` entry `{entry[:60]}` is not `owner/repo@revision[:path]`, at a commit or a tag, a URL, "
                f"or a case page of the book (`{CASES_FOLDER}/<name>.md`): a kernel with no public copy is written "
                "up as a case page",
            )
    if kind == "technique" and not sources:
        yield Issue(
            "error",
            page.rel,
            1,
            "front matter lacks `sources` (kind technique): the public source the technique was read from, or "
            "the case pages that show its code",
        )
    if kind == "case":
        if front.get("accuracy") not in ("bitwise", "bounded"):
            yield Issue("error", page.rel, 1, "accuracy must be bitwise or bounded")
        for i, entry in enumerate(front.get("measured") or []):
            missing = [k for k in MEASURED_KEYS if not isinstance(entry, dict) or entry.get(k) in (None, "")]
            if missing:
                yield Issue("error", page.rel, 1, f"measured[{i}] lacks {', '.join(missing)}")


def _pin(page: Page) -> str:
    """The field in which the page gives the version it was checked against: `flydsl`; `triton` for a page under
    triton/ or a case of Triton or Gluon kernels alone; `hip` for a case of HIP kernels alone. A case of kernels in
    several languages gives each."""
    front = page.front or {}
    if page.rel.startswith("triton/"):
        return "triton"
    if page.kind == "case" and not front.get("flydsl"):
        return next((field for field in ("triton", "hip") if front.get(field)), "flydsl")
    return "flydsl"


def _sources(page: Page) -> list[str]:
    """The entries of a page's `sources`, as written."""
    sources = (page.front or {}).get("sources")
    return [str(entry) for entry in (sources if isinstance(sources, list) else [sources] if sources else [])]


def _is_case(path: Path) -> bool:
    """A case page of this book: a page of kind `case` in cases/."""
    try:
        return (
            path.suffix == ".md"
            and path.is_file()
            and path.resolve().parent == (SKILL_ROOT / CASES_FOLDER).resolve()
            and read_page(path).kind == "case"
        )
    except OSError:  # a name no file can have
        return False


def linked_cases(page: Page) -> dict[str, int]:
    """The case pages the text links, as paths from the skill's root, each with the line of its first link."""
    found: dict[str, int] = {}
    for match, target in _links(page):
        path = _resolve(page, target)
        if path is not None and _is_case(path):
            found.setdefault(f"{CASES_FOLDER}/{path.name}", _line_of(page, match.start()))
    return found


_CASE_LINKS: tuple[tuple, dict[str, frozenset[Path]]] | None = None


def _case_links() -> dict[str, frozenset[Path]]:
    """Each case page, as a path from the skill's root, with the files its text links. Read again when a file of
    the cases folder changes."""
    global _CASE_LINKS
    folder = SKILL_ROOT / CASES_FOLDER
    files = sorted(folder.glob("*.md")) if folder.is_dir() else []
    state = (str(folder), tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in files))
    if _CASE_LINKS is None or _CASE_LINKS[0] != state:
        links: dict[str, frozenset[Path]] = {}
        for file in files:
            if not _is_case(file):
                continue
            case = read_page(file)
            targets = (_resolve(case, target) for _, target in _links(case))
            links[f"{CASES_FOLDER}/{file.name}"] = frozenset(path.resolve() for path in targets if path)
        _CASE_LINKS = (state, links)
    return _CASE_LINKS[1]


def citing_cases(page: Page) -> set[str]:
    """The case pages whose text links this page, as paths from the skill's root."""
    here = page.path.resolve()
    return {case for case, targets in _case_links().items() if here in targets}


def check_cases(page: Page) -> Iterable[Issue]:
    """The case pages among a page's `sources` are the ones it draws on and the ones that draw on it: exactly those
    its text links and those whose text links it. A case page is a page of kind `case` in cases/, and lists no
    case page."""
    in_folder = page.rel.startswith(f"{CASES_FOLDER}/")
    if (page.kind == "case") != in_folder:
        yield Issue(
            "error",
            page.rel,
            1,
            f"a page of kind `case` goes in `{CASES_FOLDER}/`, which holds no page of another kind",
        )
    if (page.front or {}).get("cases"):
        yield Issue(
            "error", page.rel, 1, "`cases` is not a field: a page lists its case pages under `sources`"
        )
    entries = [entry for entry in _sources(page) if CASE_SOURCE_RE.match(entry)]
    if page.kind == "case":
        if entries:
            yield Issue("error", page.rel, 1, "a case page lists no case page under `sources`")
        return
    listed_cases = set()
    for entry in entries:
        if _is_case(SKILL_ROOT / entry):
            listed_cases.add(entry)
        else:
            yield Issue(
                "error",
                page.rel,
                1,
                f"`sources` entry `{entry}` names no page of kind `case` in `{CASES_FOLDER}/`",
            )
    linked = linked_cases(page)
    wanted = set(linked) | citing_cases(page)
    missing, unused = sorted(wanted - listed_cases), sorted(listed_cases - wanted)
    if missing:
        yield Issue(
            "error",
            page.rel,
            min(linked.get(entry, 1) for entry in missing),
            f"`sources` lacks {', '.join(missing)}: it lists every case page the text links and every case page "
            "that links this page (`python maintenance/book_index.py` writes them)",
        )
    if unused:
        yield Issue(
            "error",
            page.rel,
            1,
            f"`sources` lists {', '.join(unused)}, which the text does not link and which does not link this page",
        )


def check_code_entries(page: Page) -> Iterable[Issue]:
    """A case page's numbered headings are the entries of its `## Code` section, numbered from 1 in page order, each
    with its excerpt in a fenced block: another page cites one as `<case>.md` §2, and the reference is checked like
    any other."""
    prose = _prose(page.body)
    numbered = [(match.start(), match.group(1)) for match in NUMBERED_HEADING_RE.finditer(prose)]
    if not numbered:
        return
    section = CODE_SECTION_RE.search(prose)
    if not section:
        yield Issue(
            "error",
            page.rel,
            _line_of(page, numbered[0][0]),
            "a numbered heading in a case page is an entry of `## Code`, which this page lacks",
        )
        return
    following = H2_RE.search(prose, section.end())
    stop = following.start() if following else len(prose)
    entries = [(start, number) for start, number in numbered if section.end() <= start < stop]
    for start, number in numbered:
        if not section.end() <= start < stop:
            yield Issue(
                "error", page.rel, _line_of(page, start), f"numbered heading {number} is outside `## Code`"
            )
    for index, (start, number) in enumerate(entries):
        line = _line_of(page, start)
        if number != str(index + 1):
            yield Issue(
                "error",
                page.rel,
                line,
                f"entry {number} of `## Code` should be {index + 1}: numbered from 1, no gap",
            )
        end = entries[index + 1][0] if index + 1 < len(entries) else stop
        if not FENCE_RE.search(page.body, start, end):
            yield Issue("error", page.rel, line, f"entry {number} of `## Code` shows no fenced code")


WHOLE_KERNEL_RE = re.compile(r"`(kernel_\w+(?:\.py|/))`")
TABLE_ROW_RE = re.compile(r"^\|([^|\n]*)\|([^|\n]*)\|", re.MULTILINE)


def whole_kernel_rows(text: str) -> dict[str, str]:
    """The whole kernels a case page's tables name in their first column (`kernel_1.py`, or `kernel_2/` for a kernel
    of several files), each with the second column of its first row: what the file is."""
    rows: dict[str, str] = {}
    for first, second in TABLE_ROW_RE.findall(text):
        for name in WHOLE_KERNEL_RE.findall(first):
            rows.setdefault(name.rstrip("/"), second.strip())
    return rows


@functools.cache
def _mapped_kernels(book: Path, stamp: tuple) -> dict[str, tuple[str, ...]]:
    """The mapped pages and their entries; `stamp` makes an edited mapping be read again."""
    found: dict[str, tuple[str, ...]] = {}
    for path in sorted((book / "analysis" / "cases").glob("*.json")):
        try:
            record = json.loads(path.read_text("utf-8"))
            entries = record.get("sources")
        except (ValueError, AttributeError) as error:
            raise SystemExit(f"analysis/cases/{path.name} is not a JSON object: {error}") from None
        if entries is not None:
            found[path.stem] = tuple(sorted(entries))
    return found


def mapped_kernels(book: Path) -> dict[str, tuple[str, ...]]:
    """Per case page, the entries of `cases/sources/<page>/` that `maintenance/book_sources.py` writes from the
    kernel definitions they come from: the `sources` of `analysis/cases/<page>.json`. Those folders are generated:
    git ignores them, and they may not be on disk."""
    files = sorted((book / "analysis" / "cases").glob("*.json"))
    stamp = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files)
    return _mapped_kernels(book, stamp) if stamp else {}


def committed_folders(book: Path) -> frozenset[str]:
    """The folders of `cases/sources/` that are committed, by page: the ones its `.gitignore` excepts (`!/<page>/`).
    Any other folder there was written by `maintenance/book_sources.py` and is no part of the book."""
    ignore = book / CASES_FOLDER / "sources" / ".gitignore"
    lines = ignore.read_text("utf-8").splitlines() if ignore.is_file() else []
    return frozenset(line[2:].strip("/") for line in lines if line.startswith("!/"))


def carried_kernels(page: Path) -> list[str]:
    """The whole kernels a case page carries under `sources/<page>/`, by name (`kernel_1.py`, or `kernel_2` for a
    folder): the entries the page's `analysis/cases/<page>.json` maps under `sources`, and the entries of its
    folder when that folder is a committed one (a page may have both: kernels delivered nowhere, committed, beside
    delivered ones, mapped). A folder left on disk by an earlier mapping counts for nothing."""
    book = page.parent.parent
    mapped = list(mapped_kernels(book).get(page.stem) or ())
    folder = page.parent / "sources" / page.stem
    if not folder.is_dir() or page.stem not in committed_folders(book):
        return mapped
    committed = sorted(p.name for p in folder.iterdir() if not p.name.startswith((".", "__")))
    return mapped + [name for name in committed if name not in mapped]


def check_whole_kernels(page: Page) -> Iterable[Issue]:
    """A case page says of every whole kernel it carries under `cases/sources/<page>/` what it is, in a table: the
    query tool prints those rows for a task of the op, and a run starts from one of the files. What a page carries
    is what `carried_kernels` says: the check needs no generated file on disk."""
    carried = carried_kernels(page.path)
    mapped = page.path.stem in mapped_kernels(page.path.parent.parent)
    where = (
        "mapped for this page in `analysis/cases/<page>.json`"
        if mapped
        else f"under `sources/{page.path.stem}/`"
    )
    rows = whole_kernel_rows(page.body)
    book = page.path.parent.parent
    if mapped and page.path.stem in committed_folders(book):
        ignore = (book / CASES_FOLDER / "sources" / ".gitignore").read_text("utf-8").splitlines()
        for name in mapped_kernels(book)[page.path.stem]:
            if not any(line.strip("/") == f"{page.path.stem}/{name}" for line in ignore):
                yield Issue(
                    "error",
                    page.rel,
                    page.body_line,
                    f"`sources/{page.path.stem}/{name}` is written on demand into a committed folder: name it in "
                    f"`cases/sources/.gitignore` (`/{page.path.stem}/{name}`) so that the written copy is not committed",
                )
    for name in carried:
        if name not in rows:
            yield Issue(
                "error",
                page.rel,
                page.body_line,
                f"`sources/{page.path.stem}/{name}` has no row in a table of this page: name it in the first "
                "column and say in the second what it is (CONTRIBUTING.md § Code)",
            )
    for name, what in rows.items():
        if name in carried and not re.search(r"[A-Za-z]{3}", what):
            yield Issue(
                "error",
                page.rel,
                page.body_line,
                f"the row of `{name}` says `{what}` in its second column: say there what the file is "
                "(CONTRIBUTING.md § Code)",
            )
    for name in rows:
        if name not in carried:
            yield Issue(
                "error",
                page.rel,
                page.body_line,
                f"a table names `{name}`, which is not {where} (CONTRIBUTING.md § Code)",
            )


def read_evidence(page: Page) -> tuple[dict[str, Evidence], list[Issue]]:
    """The page's evidence lines by id, and the lines that are not evidence lines."""
    prose = _prose(page.body)
    start, text = _sections(prose).get("evidence", (0, ""))
    found: dict[str, Evidence] = {}
    issues = []
    offset = start
    for raw in text.splitlines(keepends=True):
        line, line_no = raw.strip(), _line_of(page, offset)
        offset += len(raw)
        if not line.startswith("- "):
            continue
        source = EVIDENCE_S_RE.match(line)
        if source:
            found[source.group(1)] = Evidence(source.group(1), line_no, None, None)
            continue
        measured = EVIDENCE_E_RE.match(line)
        if not measured:
            issues.append(
                Issue(
                    "error",
                    page.rel,
                    line_no,
                    f"not `- E<n> [YYYY-MM, arch, toolchain, N=k, ruler] …` or `- S<n> …`: {line[:60]}",
                )
            )
            continue
        ident, conditions = measured.group(1), measured.group(3)
        n = N_RE.search(conditions)
        toolchain = TOOLCHAIN_RE.search(conditions)
        if not n:
            issues.append(Issue("error", page.rel, line_no, f"{ident} gives no N=<k> or N=?"))
        check = CHECK_RE.search(measured.group(4))
        found[ident] = Evidence(
            ident,
            line_no,
            n.group(1) if n else None,
            toolchain.group(1) if toolchain else None,
            check.group(1) if check else None,
        )
        if check and check.group(1) not in frozen_checks():
            issues.append(
                Issue(
                    "error",
                    page.rel,
                    line_no,
                    f"{ident}: `{check.group(1)}` is not a test case with a frozen result "
                    "(`maintenance/frozen_checks.txt`): it was not run again on a second GPU, or the two disagreed",
                )
            )
    return found, issues


def check_body(page: Page, level: str) -> Iterable[Issue]:
    prose = _prose(page.body)
    for match in FORBIDDEN_HEADING_RE.finditer(prose):
        yield Issue(
            level,
            page.rel,
            _line_of(page, match.start()),
            "a process log section; write the current best practice and move failures to Counter-signals",
        )
    if page.kind not in NEW_KINDS:
        return
    sections = _sections(prose)
    for name in REQUIRED_SECTIONS[page.kind]:
        if name.lower() not in sections:
            yield Issue("error", page.rel, page.body_line, f"missing section `## {name}`")
    evidence, issues = read_evidence(page)
    yield from issues
    unquoted = INLINE_CODE_RE.sub(lambda m: " " * len(m.group(0)), prose)
    marks = list(FIELD_ANY_RE.finditer(unquoted))
    if marks and "evidence" not in sections:
        yield Issue(
            "error",
            page.rel,
            _line_of(page, marks[0].start()),
            "measured numbers without a `## Evidence` section",
        )
    for mark in marks:
        canon = FIELD_CANON_RE.fullmatch(mark.group(0))
        line = _line_of(page, mark.start())
        if not canon:
            yield Issue(
                "error",
                page.rel,
                line,
                f"`{mark.group(0)[:30]}`: mark a measured number *(field, E<n>)*",
            )
            continue
        idents = re.findall(r"E\d+", canon.group(1))
        for ident in idents:
            if ident not in evidence:
                yield Issue("error", page.rel, line, f"{ident} is not in ## Evidence")
        # a statement stands on a test case: at least one evidence line it cites names one
        start, _ = sections.get(UNVERIFIED_HEADING, (None, ""))
        unverified_from = _line_of(page, start) if start is not None else None
        in_unverified = unverified_from is not None and line >= unverified_from
        if not in_unverified and not any(evidence[i].check for i in idents if i in evidence):
            yield Issue(
                "error" if REQUIRE_CHECKS else "warn",
                page.rel,
                line,
                f"{', '.join(idents)}: no test case behind this statement (an evidence line ends `check: "
                "checks/<order>/check_<k>.py`), and it is not under `## Unverified records`",
            )
    weak = {e.ident for e in evidence.values() if e.n in ("1", "?")}
    single = str((page.front or {}).get("basis")) == "single-observation"
    for start, block in _blocks(unquoted):
        absolute = ABSOLUTE_RE.search(block)
        if not absolute:
            continue
        cited = {i for m in FIELD_CANON_RE.finditer(block) for i in re.findall(r"E\d+", m.group(1))}
        if single or cited & weak:
            reason = (
                "on a single-observation page"
                if single
                else f"beside {', '.join(sorted(cited & weak))}, seen once or an unknown number of times"
            )
            yield Issue(
                "error",
                page.rel,
                _line_of(page, start + absolute.start()),
                f"`{absolute.group(1)}` {reason}",
            )


def skill_home() -> Path:
    """Where the skill sits in its repository: its own folder, unless it is a copy outside the repository, whose
    original is `harness/skills/<the name in its SKILL.md>` there."""
    if SKILL_ROOT.is_relative_to(REPO_ROOT):
        return SKILL_ROOT
    entry = SKILL_ROOT / "SKILL.md"
    name = (read_page(entry).front or {}).get("name") if entry.is_file() else None
    return REPO_ROOT / "harness" / "skills" / str(name or SKILL_ROOT.name)


def check_arch(page: Page) -> Iterable[Issue]:
    """`gens` lists known architectures, and every architecture the page names is one of them."""
    gens = (page.front or {}).get("gens")
    if gens is not None and (not isinstance(gens, list) or any(str(g) not in ARCH_NAMES for g in gens)):
        yield Issue("error", page.rel, 1, f"gens {gens}: a list of {', '.join(ARCH_NAMES)}")
        return
    own = [str(g) for g in gens or DEFAULT_GENS]
    covered = ARCH_NAMES if page.kind in ("entry", "guide", "index") else own
    names = frozenset().union(*(ARCH_NAMES[g] for g in covered))
    for match in ARCH_TOKEN_RE.finditer(page.text):
        token = match.group(0).replace(" ", "").rstrip("X")
        if token not in names:
            line = page.text[: match.start()].count("\n") + 1
            yield Issue(
                "error",
                page.rel,
                line,
                f"names {match.group(0)}; the page covers {', '.join(own)}",
            )


def duplicate_levers(paths: Iterable[Path]) -> list[Issue]:
    """A `lever` belongs to one technique page: a second page with it extends the first instead."""
    owners: dict[str, str] = {}
    issues = []
    for path in paths:
        page = read_page(path)
        lever = (page.front or {}).get("lever") if page.kind == "technique" else None
        if not lever:
            continue
        if str(lever) in owners:
            issues.append(
                Issue("error", page.rel, 1, f"lever `{lever}` is already {owners[str(lever)]}; merge into it")
            )
        else:
            owners[str(lever)] = page.rel
    return issues


def unrouted_cases(paths: Iterable[Path]) -> list[Issue]:
    """A reader reaches a case page from an op's index or a language's entry page: a case that none of them links is
    found only by its file name. The generated list of every case, `cases/INDEX.md`, does not count; nor does a
    path in a comment, in fenced code or in a sentence that is no link."""
    pages = [read_page(path) for path in paths]
    linked: set[str] = set()
    for page in pages:
        route = page.rel.endswith(("/INDEX.md", "/SKILL.md"))
        if route and not page.rel.startswith(("cases/", "patterns/", "pitfalls/")):
            linked.update(linked_cases(page))
    return [
        Issue(
            "error",
            page.rel,
            1,
            "no op index (`<op>/INDEX.md`) and no language entry page (`<language>/SKILL.md`) links this case: "
            "add its row to the index of its op",
        )
        for page in pages
        if page.kind == "case" and page.rel not in linked
    ]


CITED_IDS = r"E\d+\b(?:(?:, | and |–)E?\d+\b)*"
CITED_PAGE = r"[\w./-]+\.md"
CITED_RES = (
    re.compile(rf"\bits (?P<ids>{CITED_IDS})"),
    re.compile(rf"\b(?P<ids>{CITED_IDS}) there\b"),
    re.compile(rf"(?P<page>{CITED_PAGE})[`)]*(?:,? §[^,;()]{{0,80}},)?,? (?P<ids>{CITED_IDS})"),
)


def _cited_ids(text: str) -> list[str]:
    """`E1–E3, E8 and E10` as its identifiers."""
    numbers: list[int] = []
    for part in re.split(r", | and ", text):
        found = [int(number) for number in re.findall(r"\d+", part)]
        numbers += range(found[0], found[1] + 1) if "–" in part and len(found) == 2 else found
    return [f"E{number}" for number in numbers]


def dead_citations(paths: Iterable[Path]) -> list[Issue]:
    """An evidence line of another page cited by its number (`card.md` E12; `card.md` §2, its E12; E12 there) has
    to be a line that page has: renumbering a page's evidence leaves the citations of it pointing at nothing, or at
    another measurement. The page meant is the one the citation follows, else the last one named before it in its
    paragraph; a citation that names no page of the book is not checked, nor one in fenced code or a comment."""
    pages = {path.resolve(): read_page(path) for path in paths}
    lines = {
        path: frozenset(re.findall(r"^- (E\d+) \[", page.text, re.MULTILINE)) for path, page in pages.items()
    }

    def named(page: Page, target: str) -> Path | None:
        for base in (page.path.parent, SKILL_ROOT):
            if (base / target).resolve() in lines:
                return (base / target).resolve()
        return None

    issues: dict[tuple[str, int], Issue] = {}  # one per citation, whichever forms of it match
    for page in pages.values():
        prose = _prose(page.body)  # offsets stay those of the body
        for pattern in CITED_RES:
            for match in pattern.finditer(prose):
                if "page" in pattern.groupindex:
                    target = named(page, match.group("page"))
                else:
                    paragraph = prose[max(prose.rfind("\n\n", 0, match.start()), 0) : match.start()]
                    found = (named(page, name) for name in reversed(re.findall(CITED_PAGE, paragraph)))
                    target = next((path for path in found if path), None)
                missing = [
                    ident for ident in _cited_ids(match.group("ids")) if target and ident not in lines[target]
                ]
                if missing:
                    issues.setdefault(
                        (page.rel, match.start("ids")),
                        Issue(
                            "error",
                            page.rel,
                            _line_of(page, match.start("ids")),
                            f"`{match.group(0)}`: {pages[target].rel} has no evidence line {', '.join(missing)}",
                        ),
                    )
    return list(issues.values())


def check_local_traces(page: Page) -> Iterable[Issue]:
    """Every line, front matter and code included, that names a file of one machine."""
    for line_no, line in enumerate(page.text.splitlines(), 1):
        match = LOCAL_TRACE_RE.search(line)
        if match:
            yield Issue(
                "error",
                page.rel,
                line_no,
                f"`{match.group(0)}` names a file of one machine; a public page cites commits, PRs, CI runs, URLs "
                "and repository files",
            )


def _host_citation(line: str, entries: tuple[int, ...] | None = None) -> tuple[str, str] | None:
    """The first citation of the host repository in a line: the text and what it is."""
    for index, (what, pattern) in enumerate(HOST_REPOSITORY):
        if entries is not None and index not in entries:
            continue
        for match in pattern.finditer(line):
            text = match.group(0)
            # A 16-digit word of few distinct digits is a mask or a constant (`ffffffff00000000`), not a hash.
            if index == 1 and len(text) == 16 and len(set(text)) < 6:
                continue
            return text, what
    return None


def host_repository_issues(rel: str, text: str, entries: tuple[int, ...] | None = None) -> Iterable[Issue]:
    """Every line, front matter and code included, that cites the repository the book is kept in; `entries`
    keeps those entries of HOST_REPOSITORY."""
    for line_no, line in enumerate(text.splitlines(), 1):
        found = _host_citation(line, entries)
        if found:
            yield Issue(
                "error",
                rel,
                line_no,
                f"`{found[0]}` {found[1]}; state the op, shapes, dtypes, GPU, technique and measurement, and put "
                "the code the reader needs in the kernel's case page (CONTRIBUTING.md § What not to write, § Code)",
            )


def check_host_repository(page: Page) -> Iterable[Issue]:
    return host_repository_issues(page.rel, page.text) if CHECK_HOST_REPOSITORY else ()


def lint_page(page: Page) -> list[Issue]:
    kind = page.kind
    issues: list[Issue] = (
        list(check_arch(page))
        + list(check_phase(page))
        + list(check_local_traces(page))
        + list(check_host_repository(page))
    )
    if page.front_error:
        level = "error" if kind in NEW_KINDS else "warn"
        issues.append(
            Issue(
                level,
                page.rel,
                1,
                f"front matter is not valid YAML ({page.front_error}); quote the value",
            )
        )
    if kind in ("entry", "guide"):
        lines = page.text.count("\n")
        if kind == "entry" and lines > SKILL_MD_MAX_LINES:
            issues.append(
                Issue(
                    "error",
                    page.rel,
                    1,
                    f"{lines} lines; SKILL.md is inlined every round, keep ≤ {SKILL_MD_MAX_LINES}",
                )
            )
        size = len(page.body.encode("utf-8"))
        if kind == "entry" and size > SKILL_MD_MAX_BYTES:
            issues.append(
                Issue(
                    "error",
                    page.rel,
                    1,
                    f"{size} bytes after the front matter; keep ≤ {SKILL_MD_MAX_BYTES}",
                )
            )
        issues += check_links(page, "error")
        issues += check_body(page, "error")
        return issues
    if kind in NEW_KINDS:
        issues += check_front(page)
        issues += check_body(page, "error")
        issues += check_links(page, "error")
        issues += check_cases(page)
        if kind == "case":
            issues += check_code_entries(page)
            issues += check_whole_kernels(page)
    elif kind in LEGACY_KINDS or kind in ("upstream", "untyped"):
        if kind == "untyped":
            issues.append(
                Issue(
                    "warn",
                    page.rel,
                    1,
                    "no front matter; give it a kind when next edited",
                )
            )
        elif kind not in ("upstream", "index") and not (page.front or {}).get("basis"):
            issues.append(
                Issue(
                    "warn",
                    page.rel,
                    1,
                    f"legacy kind `{kind}`; convert it to a kind of CONTRIBUTING.md",
                )
            )
        prose = _prose(page.body)
        marks = sum(
            1
            for m in FIELD_ANY_RE.finditer(INLINE_CODE_RE.sub(lambda m: " " * len(m.group(0)), prose))
            if not FIELD_CANON_RE.fullmatch(m.group(0))
        )
        if marks and kind != "upstream":
            issues.append(
                Issue(
                    "warn",
                    page.rel,
                    1,
                    f"{marks} measured numbers without an evidence id",
                )
            )
        issues += check_body(page, "warn")
        issues += check_links(page, "warn")
    else:
        issues.append(Issue("error", page.rel, 1, f"unknown kind `{kind}`; see CONTRIBUTING.md"))
    lines = page.body.count("\n")  # the text: `sources` grows with the case pages that cite a page
    if kind == "case" and lines > CASE_MAX_LINES:
        issues.append(
            Issue("error", page.rel, 1, f"{lines} lines of text; a case page keeps ≤ {CASE_MAX_LINES}")
        )
    elif lines > CARD_MAX_LINES and kind != "upstream":
        issues.append(Issue("warn", page.rel, 1, f"{lines} lines of text; split it (> {CARD_MAX_LINES})"))
    return issues


def generated_folders() -> tuple[str, ...]:
    """The folders of whole kernels that `maintenance/book_sources.py` writes or wrote, as paths from the skill's
    root: those of the mapped pages, and any folder on disk that is not a committed one. No part of the committed
    book, so the lint reads none of their files."""
    sources = SKILL_ROOT / CASES_FOLDER / "sources"
    on_disk = {path.name for path in sources.iterdir() if path.is_dir()} if sources.is_dir() else set()
    written = (set(mapped_kernels(SKILL_ROOT)) | on_disk) - committed_folders(SKILL_ROOT)
    return tuple(f"{CASES_FOLDER}/sources/{page}/" for page in sorted(written))


def is_page(path: Path) -> bool:
    """A knowledge page of this skill: a Markdown file outside the scripts, snapshots, review notes and generated
    folders."""
    path = path.resolve()
    if path.suffix != ".md":
        return False
    rel = path.relative_to(SKILL_ROOT).as_posix() if path.is_relative_to(SKILL_ROOT) else path.as_posix()
    skipped = any(part in rel for part in SKIP_PARTS) or rel.endswith(".review.md")
    skipped = skipped or rel.startswith(generated_folders())
    return not skipped and not rel.startswith("checks/")  # the test cases' notes are not pages of the book


def knowledge_pages() -> list[Path]:
    return [path for path in sorted(SKILL_ROOT.rglob("*.md")) if is_page(path)]


TOOL = "maintenance/book_lint.py"  # holds the patterns themselves


def other_files() -> list[Path]:
    """The skill's text files that are not pages: scripts, evidence sidecars, ISA snapshots, review notes, and the
    whole kernels that are committed. Not the files of a generated folder."""
    generated = generated_folders() + tuple(
        f"{CASES_FOLDER}/sources/{page}/{name}"
        for page, names in sorted(mapped_kernels(SKILL_ROOT).items())
        if page in committed_folders(SKILL_ROOT)
        for name in names
    )  # and what is written on demand into a committed folder
    return [
        path
        for path in sorted(SKILL_ROOT.rglob("*"))
        if path.is_file()
        and path.suffix in (".md", ".py", ".tsv")
        and not is_page(path)
        and path.relative_to(SKILL_ROOT).as_posix() != TOOL
        and not path.relative_to(SKILL_ROOT).as_posix().startswith(generated)
    ]


# The data the tools read beside the pages (analysis/**/*.json, *.jsonl) name a kernel the way the pages may not, but
# never by its definition's file name or a hash of it: that name changes whenever the kernel is measured or delivered
# anew, and a mapping that holds it breaks the next time. A case page's kernels are named by their folder and a line
# of their source (`kernel`: `dir`, `anchor`, `at`; maintenance/book_sources.py).
KERNEL_FILE_NAMES = (
    ("names a kernel definition file", re.compile(r"[0-9a-f]{16}\.json\b")),
    (
        "is the hash of a kernel definition file",
        re.compile(r"(?<![\w.@-])(?=[0-9]*[a-f])[0-9a-f]{16}(?![\w-])"),
    ),
    (
        "is the content hash of a delivered kernel",
        re.compile(r"\b(?:flydsl|triton|gluon|hip|tilelang):[a-z][a-z0-9_]*:[0-9a-f]{12}\b"),
    ),
    ("maps a kernel by its definition's file name", re.compile(r'"definition"\s*:')),
)
SOURCE_KEYS = {"kernel", "source", "replace"}
KERNEL_KEYS = {"dir", "anchor", "at"}


def kernel_name_issues() -> list[Issue]:
    """The tools' data files that name a kernel definition by its file name or a hash, and the entries of
    analysis/cases/<page>.json `sources` that do not name their kernel by folder, anchor and size."""
    issues: list[Issue] = []
    analysis = SKILL_ROOT / "analysis"
    for path in sorted([*analysis.rglob("*.json"), *analysis.rglob("*.jsonl")]):
        rel = path.relative_to(SKILL_ROOT).as_posix()
        for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for what, pattern in KERNEL_FILE_NAMES:
                found = pattern.search(line)
                if found:
                    issues.append(
                        Issue(
                            "error",
                            rel,
                            line_no,
                            f"`{found.group(0)}` {what}, a name that changes when the kernel is measured or delivered "
                            "anew: name the kernel by its folder and a line of its source (maintenance/book_sources.py)",
                        )
                    )
                    break
    for path in sorted((analysis / "cases").glob("*.json")):
        rel = path.relative_to(SKILL_ROOT).as_posix()
        try:
            sources = json.loads(path.read_text(encoding="utf-8")).get("sources") or {}
        except (ValueError, AttributeError):
            continue  # book_sources.py --check names a file it cannot read
        for entry, record in sources.items() if isinstance(sources, dict) else ():
            kernel = record.get("kernel") if isinstance(record, dict) else None
            wrong = (
                not isinstance(record, dict)
                or set(record) - SOURCE_KEYS
                or not isinstance(kernel, dict)
                or set(kernel) - KERNEL_KEYS
                or not isinstance(kernel.get("dir"), str)
                or kernel["dir"].endswith(".json")
                or not isinstance(kernel.get("anchor", []), list)
                or not all(isinstance(line, str) and line for line in kernel.get("anchor", []))
                or not isinstance(kernel.get("at", {}), dict)
            )
            if wrong:
                issues.append(
                    Issue(
                        "error",
                        rel,
                        1,
                        f'`sources.{entry}` is not {{"kernel": {{"dir", "anchor", "at"}}, "source", '
                        '"replace"}}: name the kernel by its folder and a line of its source (maintenance/book_sources.py)',
                    )
                )
    return issues


def lint_other_files() -> list[Issue]:
    """Scripts, sidecars and review notes cite nothing of the host repository. An ISA snapshot is checked for its
    name, paths, commits and runs only: its hexadecimal words and `#<n>` are the source's own. The tools' data
    name no kernel definition by its file name or a hash (`kernel_name_issues`)."""
    issues: list[Issue] = []
    for path in other_files():
        rel = path.relative_to(SKILL_ROOT).as_posix()
        if rel.startswith(RUNS_ON_HOST_REPOSITORY):
            continue  # a test case or a tool that runs on the host repository's contracts names them
        snapshot = path.suffix == ".md" and not rel.endswith(".review.md")
        text = path.read_text(encoding="utf-8", errors="replace")
        issues += host_repository_issues(rel, text, HOST_REPOSITORY_ALWAYS if snapshot else None)
    return issues + kernel_name_issues()


def lint_paths(paths: Iterable[Path]) -> list[Issue]:
    issues = []
    for path in paths:
        issues += lint_page(read_page(path.resolve()))
    return issues


def stale(paths: Iterable[Path], version: str) -> list[str]:
    """Pages, and evidence lines, checked against another FlyDSL version."""
    out = []
    for path in paths:
        page = read_page(path.resolve())
        if page.kind in ("upstream", "entry", "guide", "index") or _pin(page) != "flydsl":
            continue  # not pinned to FlyDSL: no knowledge page, or one that pins `triton` or `hip`
        pinned = str((page.front or {}).get("flydsl") or "none")
        if pinned != version:
            out.append(f"{page.rel}: flydsl {pinned}")
        for item in read_evidence(page)[0].values():
            if item.flydsl and item.flydsl != version:
                out.append(f"{page.rel}:{item.line}: {item.ident} measured on FlyDSL {item.flydsl}")
    return out


def main(argv: list[str] | None = None) -> int:
    global CHECK_HOST_REPOSITORY, HOME_ROOT, REPO_ROOT, REQUIRE_CHECKS, SKILL_ROOT
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("paths", nargs="*", type=Path, help="pages to lint (default: the whole skill)")
    parser.add_argument(
        "--stale",
        metavar="VERSION",
        help="list what is not checked against VERSION, then exit",
    )
    parser.add_argument("--errors-only", action="store_true", help="do not print warnings")
    parser.add_argument(
        "--require-checks",
        action="store_true",
        help="a measured statement without a test case behind it is an error, not a warning",
    )
    parser.add_argument(
        "--skill-root",
        type=Path,
        help="lint the skill in this folder instead of the one the tool is in",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        help="the repository the skill belongs to, for a copy of the skill",
    )
    parser.add_argument(
        "--cites-host-repository",
        action="store_true",
        help="the skill is not the book: let it cite the repository it is kept in",
    )
    args = parser.parse_args(argv)
    CHECK_HOST_REPOSITORY = not args.cites_host_repository
    REQUIRE_CHECKS = args.require_checks
    if args.skill_root:
        SKILL_ROOT = args.skill_root.resolve()
        REPO_ROOT = _repository_of(SKILL_ROOT)
    if args.repo_root:
        REPO_ROOT = args.repo_root.resolve()
    HOME_ROOT = skill_home()
    paths = [path for path in args.paths if is_page(path)] if args.paths else knowledge_pages()
    if args.stale:
        print("\n".join(stale(paths, args.stale)))
        return 0
    issues = lint_paths(paths) + duplicate_levers(knowledge_pages())
    if not args.paths:
        issues += unrouted_cases(paths) + dead_citations(paths)
    if not args.paths and CHECK_HOST_REPOSITORY:
        issues += lint_other_files()
    errors = [i for i in issues if i.level == "error"]
    for issue in issues:
        if issue.level == "error" or not args.errors_only:
            print(issue)
    print(f"{len(paths)} pages: {len(errors)} errors, {len(issues) - len(errors)} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
