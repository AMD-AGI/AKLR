#!/usr/bin/env python3
"""Write the whole kernels behind the book's case pages under sources/<page>/ from the kernel definitions they come from.

    python harness/scripts/kernel_book/book_sources.py [page ...]   # the mapped kernels of these pages; of every page when none is named
    python harness/scripts/kernel_book/book_sources.py --check      # write nothing: does every mapped entry resolve?

These are AKLR's own tools: the book (harness/skills/kernel-optimization-book) does not depend on them, and its
pages name none of these files. A delivered kernel is not copied into git. The file `cases/<page>.json` beside this
script says under `sources`, per entry of `sources/<page>/`, which kernel definition the
entry comes from: by the folder it is delivered in, from the checkout's root, and what its source says, never by the
definition's file name (a hash of its content, which changes whenever the kernel is measured or delivered anew):

    {"sources": {"<entry>": {"kernel": {"dir": "<folder>", "anchor": ["<line>", ...], "at": {"<axis>": <value>}},
                             "source": "<path>", "replace": [["old", "new"], ...]}}}

- `dir` is the folder of the kernel's definitions. `anchor` is lines of its source, each as it reads with its
  leading and trailing space dropped and inner runs of space as one: the definition is the one text in `dir` whose
  files hold every line. `at` is a size the definition stores, axis by axis, for a text whose every line another
  text of the folder holds too. Both are left out when the folder holds one text. Several definitions of one text
  are one kernel: the one that stores the most sizes is read.
- An entry `kernel_<n>.py` is the one source file of its definition; of a definition of several files it is the file
  `source` names. An entry `kernel_<n>` is a folder that holds every source file of its definition at its own path.
- The text goes through RULES, which replace what names the checkout the kernel was delivered in, then through the
  entry's `replace` pairs, exact strings applied in order to every file of the entry: the lines a copy changed by
  hand. `source` and `replace` are optional.

A kernel rebuilt without one of its anchor lines stops resolving: its page is read again against the new text
before the anchor moves. Resolving checks the anchor and the size only: an edit to other lines of the kernel, or
another single text in the folder of an entry with no anchor, still resolves (`book_case_kernels.py` reports, as
STALE, a page whose `## Code` excerpts its kernels no longer hold). Writing puts into a page's folder the entries
that resolve and removes what else is there (an earlier copy, a cache); an entry that cannot be written is named,
and the page's other entries are still written.

`--check` exits 1 and names the page and entry when a mapping file cannot be read, no text or more than one in the
entry's folder holds its anchor (and stores its size), the definition holds no source, the text one of the entry's
`replace` pairs changes is gone (the kernel was delivered anew: read the hand change again), or a file it would
write still names the checkout or a kernel definition; otherwise it prints how many entries of how many pages
resolve. `advise.py` calls `write` for every page it lists, each time. Git ignores the folders written
(`sources/.gitignore`). Needs no GPU. A file of the mapping may not name a definition file by its hashed name
(`--check` reports one): the name changes whenever the kernel is measured or delivered anew.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOOK = HERE.parents[1] / "skills" / "kernel-optimization-book"
# The mapping (cases/) and the written kernels (sources/) are kept here, beside the tools, not in the book.
DATA = HERE

# What names the checkout a kernel was delivered in, in a comment, a message or an identifier, and what replaces it:
# applied line by line. A line that imports the checkout is left as it is, for the check to name: such a kernel
# cannot be read without the checkout.
RULES = (
    (re.compile(r"\b([Tt])he (?:AKLR|aklr) entry\b"), r"\1he entry"),
    (re.compile(r"# (?:AKLR|aklr) entry point\b"), "# Entry point"),
    (re.compile(r"\b(?:AKLR|aklr)'s\b"), "the op's"),
    (re.compile(r"# (?:AKLR|aklr) workload-schema"), "# Workload-schema"),
    (re.compile(r"<aklr_"), "<"),
    (re.compile(r"_aklr_"), "_entry_"),
    (re.compile(r"_AKLR_"), "_ENTRY_"),
    (re.compile(r"\b(?:AKLR|aklr)/[\w./-]*\w"), "the host"),  # a path of the checkout
    (re.compile(r"\b([Aa])n (?:AKLR|aklr)\b(?![./_])"), r"\1 host"),
    (re.compile(r"\b([Tt])he (?:AKLR|aklr)\b(?![./_])"), r"\1he host"),
    (re.compile(r"\b(?:AKLR|aklr)\b(?![./_])"), "the host"),
    (re.compile(r'(["\'])(?:gemm|bmm)\w*_n\d+_k\d+ expects'), r"\1this kernel expects"),
)
IMPORTS_HOST = re.compile(r"^\s*(?:from|import)\s+aklr\b", re.IGNORECASE)
# What no file of a copy of the book may hold (the book is also read with no checkout): the checkout's name, and
# the name of a kernel definition. The check names what the rules and an entry's `replace` pairs left.
LEFT = (
    ("still names the checkout", re.compile(r"aklr", re.IGNORECASE)),
    ("names a kernel definition", re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)*_n\d+_k\d+\b")),
)


class Unresolved(Exception):
    """A mapped entry that cannot be written, or that the check refuses: its mapping file cannot be read, no text or
    more than one of its folder holds its anchor, the text a `replace` pair changes is gone, or a file would still
    name the checkout or a kernel definition."""


def checkout() -> Path:
    for folder in BOOK.parents:
        if (folder / "aklr" / "plugins").is_dir():
            return folder
    raise Unresolved("no checkout above the book")


def mapping(data: Path | None = None) -> dict[str, dict[str, dict]]:
    """Per case page, per entry of its folder, the definition the entry comes from: the `sources` of the page's file
    `cases/<page>.json`."""
    data = data or DATA
    found = {}
    for path in sorted((data / "cases").glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            entries = record.get("sources")
        except (ValueError, AttributeError) as error:
            raise Unresolved(f"cases/{path.name} is not a JSON object: {error}") from None
        if entries is not None:
            found[path.stem] = entries
    return found


def neutral(text: str) -> str:
    lines = text.split("\n")
    for number, line in enumerate(lines):
        if IMPORTS_HOST.match(line):
            continue
        for pattern, replacement in RULES:
            line = pattern.sub(replacement, line)
        lines[number] = line
    return "\n".join(lines)


def line_key(line: str) -> str:
    """A source line as an anchor compares it: its leading and trailing space dropped, inner runs of space as one."""
    return " ".join(line.split())


_FOLDERS: dict[tuple, list[tuple[Path, dict]]] = {}


def _definitions(root: Path, folder: str) -> list[tuple[Path, dict]]:
    """The definitions of one folder of the checkout that hold a source, by file name, read again only when a file
    of the folder changed."""
    paths = sorted((root / folder).glob("*.json"))
    key = (
        str(root),
        folder,
        tuple((path.name, path.stat().st_mtime_ns, path.stat().st_size) for path in paths),
    )
    if key not in _FOLDERS:
        found = []
        for path in paths:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(raw, dict) and (raw.get("kernel") or {}).get("sources"):
                found.append((path, raw))
        _FOLDERS[key] = found
    return _FOLDERS[key]


def _text(raw: dict) -> str:
    kernel = raw["kernel"]
    return json.dumps([kernel.get("entry_point"), kernel["sources"]], sort_keys=True)


def _holds(raw: dict, anchor: list[str]) -> bool:
    lines = {
        line_key(line)
        for source in raw["kernel"]["sources"]
        for line in str(source.get("content", "")).splitlines()
    }
    return all(line_key(line) in lines for line in anchor)


def _stores(raw: dict, at: dict) -> bool:
    return any(
        all((size.get("axes") or {}).get(axis) == value for axis, value in at.items())
        for size in raw.get("workloads") or []
        if isinstance(size, dict)
    )


def resolve(root: Path, record: dict) -> Path:
    """The kernel definition a mapped entry names: the one text in its `kernel` folder that holds every `anchor` line
    and stores the size `at`; of several definitions of that text, the one that stores the most sizes (the first by
    file name of those). Unresolved when there is no such text or more than one."""
    kernel = record.get("kernel") if isinstance(record, dict) else None
    folder = kernel.get("dir") if isinstance(kernel, dict) else None
    if not isinstance(folder, str) or not folder:
        raise Unresolved("its mapping names no `kernel` folder (`dir`)")
    anchor, at = kernel.get("anchor", []), kernel.get("at", {})
    if not isinstance(anchor, list) or not all(isinstance(line, str) and line for line in anchor):
        raise Unresolved("its `anchor` is not a list of source lines")
    if not isinstance(at, dict):
        raise Unresolved("its `at` is not a size, axis by axis")
    if not (root / folder).is_dir():
        raise Unresolved(f"{folder} is not a folder of the checkout")
    texts: dict[str, tuple[int, Path]] = {}
    for path, raw in _definitions(root, folder):
        if _holds(raw, anchor) and (not at or _stores(raw, at)):
            stored = -len(raw.get("workloads") or [])
            texts[_text(raw)] = min(texts.get(_text(raw), (stored, path)), (stored, path))
    what = "its anchor" + (f" and stores {at}" if at else "") if anchor or at else "a source"
    if not texts:
        raise Unresolved(
            f"no definition in {folder} holds {what}: the kernel was rebuilt, read its page again"
        )
    if len(texts) > 1:
        raise Unresolved(
            f"{len(texts)} texts in {folder} hold {what}: add a line to `anchor` or a size to `at`"
        )
    return next(iter(texts.values()))[1]


def definition_path(root: Path, record: dict) -> str:
    """The definition a mapped entry names, as a path from the checkout's root; '' when it does not resolve."""
    try:
        return resolve(root, record).relative_to(root).as_posix()
    except (Unresolved, ValueError):
        return ""


def located(root: Path, record: dict) -> Path:
    """`resolve`, or a path that is not there when the entry does not resolve: for the tools that skip such an
    entry as they skip a file they cannot read."""
    try:
        return resolve(root, record)
    except Unresolved:
        return root / "analysis-cases-entry-that-does-not-resolve.json"


def entry_files(root: Path, page: str, entry: str, record: dict, lenient: bool = False) -> dict[str, str]:
    """The files of one mapped entry: their paths under sources/<page>/, each with its text. Strict as the
    check is, unless `lenient`: then a file that still names the checkout or a kernel definition is returned as it
    is."""
    name = f"{page}/{entry}"
    try:
        path = resolve(root, record)
    except Unresolved as error:
        raise Unresolved(f"{name}: {error}") from None
    definition = f"{record['kernel']['dir']}/{path.name}"
    try:
        sources = json.loads(path.read_text(encoding="utf-8"))["kernel"]["sources"]
    except (ValueError, KeyError, TypeError):
        sources = None
    if not sources:
        raise Unresolved(f"{name}: {definition} holds no source")
    if entry.endswith(".py"):
        wanted = record.get("source")
        picked = [source for source in sources if source["path"] == wanted] if wanted else sources
        if len(picked) != 1:
            found = f"no source `{wanted}`" if wanted else f"{len(sources)} sources, and the entry names none"
            raise Unresolved(f"{name}: {definition} holds {found}")
        texts = {entry: picked[0]["content"]}
    else:
        texts = {f"{entry}/{source['path']}": source["content"] for source in sources}
    files = {path: neutral(text) for path, text in texts.items()}
    for old, new in record.get("replace", ()):
        if not any(old in text for text in files.values()):
            raise Unresolved(
                f"{name}: no file of {definition} holds what a `replace` pair changes: {old[:60]!r}"
            )
        files = {path: text.replace(old, new) for path, text in files.items()}
    if not lenient:
        for path, text in files.items():
            for what, pattern in LEFT:
                found = pattern.search(text)
                if found:
                    line = text.count("\n", 0, found.start()) + 1
                    raise Unresolved(
                        f"{name}: {path}:{line} {what} ({found.group(0)}): add a rule or a `replace` pair"
                    )
    return files


def committed_folders(data: Path | None = None) -> frozenset[str]:
    """The folders of sources/ that hold committed kernels, by page: the ones its `.gitignore` excepts
    (`!/<page>/`)."""
    ignore = (data or DATA) / "sources" / ".gitignore"
    lines = ignore.read_text("utf-8").splitlines() if ignore.is_file() else []
    return frozenset(line[2:].strip("/") for line in lines if line.startswith("!/"))


def generated_in_committed(page: str, data: Path | None = None) -> frozenset[str]:
    """The files of a committed folder that are written, not committed: the ones its `.gitignore` names one by one
    (`/<page>/<file>`), as paths under the folder."""
    ignore = (data or DATA) / "sources" / ".gitignore"
    lines = ignore.read_text("utf-8").splitlines() if ignore.is_file() else []
    prefix = f"/{page}/"
    return frozenset(line[len(prefix) :].strip("/") for line in lines if line.startswith(prefix))


def write_atomically(target: Path, data: bytes) -> None:
    """Replace `target` with `data` so that a reader sees the old file or the new one, never a part."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def write(page: str) -> list[Path]:
    """Write the mapped kernels of a case page under sources/<page>/ and return the files written: none for a
    page the mapping does not list, whose folder is left alone. The folder then holds the entries that resolve and
    nothing else: a copy written earlier of an entry that no longer resolves or is no longer mapped is removed, also
    when the page's mapping is now empty. In a committed folder (`committed_folders`) only written files go (the
    ones its `.gitignore` names, `generated_in_committed`): the rest are the page's committed kernels. Each file is
    replaced whole, so a reader never sees a part of one. `Unresolved` is raised after that, naming the entries that
    did not resolve, when there are any."""
    table = mapping()
    if page not in table:
        return []
    entries = table[page]
    root = checkout()
    files: dict[str, str] = {}
    wrong = []
    for entry, record in entries.items():
        try:
            files.update(entry_files(root, page, entry, record, lenient=True))
        except Unresolved as error:
            wrong.append(str(error))
    folder = DATA / "sources" / page
    written = []
    for path, text in files.items():
        target = folder / path
        write_atomically(target, text.encode("utf-8"))  # the definition's own line ends, on any platform
        written.append(target)
    kept = set(written)
    committed = page in committed_folders()
    generated = generated_in_committed(page) if committed else frozenset()
    for path in sorted(folder.rglob("*"), reverse=True) if folder.is_dir() else []:
        relative = path.relative_to(folder).as_posix()
        removable = not committed or any(
            relative == name or relative.startswith(f"{name}/") for name in generated
        )
        if path.is_file() and path not in kept and removable:
            path.unlink()
        elif path.is_dir() and removable and not any(path.iterdir()):
            path.rmdir()
    if wrong:
        raise Unresolved("; ".join(wrong))
    return written


# The mapping and the points beside it never name a kernel by its definition's file name or a hash of it: that name
# changes whenever the kernel is measured or delivered anew, and a mapping that holds it breaks the next time.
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


def kernel_name_issues(data: Path | None = None) -> list[str]:
    """The data files beside these tools (cases/*.json, points.jsonl) that name a kernel definition by its file name
    or a hash, and the entries of cases/<page>.json `sources` that do not name their kernel by folder, anchor and
    size."""
    data = data or DATA
    issues = []
    for path in sorted([*(data / "cases").glob("*.json"), *data.glob("*.jsonl")]):
        rel = path.relative_to(data).as_posix()
        for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for what, pattern in KERNEL_FILE_NAMES:
                found = pattern.search(line)
                if found:
                    issues.append(
                        f"{rel}:{line_no}: `{found.group(0)}` {what}, a name that changes when the kernel is "
                        "measured or delivered anew: name the kernel by its folder and a line of its source"
                    )
                    break
    for path in sorted((data / "cases").glob("*.json")):
        try:
            sources = json.loads(path.read_text(encoding="utf-8")).get("sources") or {}
        except (ValueError, AttributeError):
            continue  # `mapping` names a file it cannot read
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
                    f'cases/{path.name}: `sources.{entry}` is not {{"kernel": {{"dir", "anchor", "at"}}, "source", '
                    '"replace"}: name the kernel by its folder and a line of its source'
                )
    return issues


def unresolved(pages: list[str]) -> list[str]:
    """The mapped entries of these pages that the check refuses, each with why. Writes nothing."""
    try:
        table = mapping()
        root = checkout()
    except Unresolved as error:
        return [str(error)]
    wrong = []
    for page in pages:
        for entry, record in table.get(page, {}).items():
            try:
                entry_files(root, page, entry, record)
            except Unresolved as error:
                wrong.append(str(error))
    return wrong


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "pages", nargs="*", help="case pages, by file name without .md (default: every mapped page)"
    )
    parser.add_argument(
        "--check", action="store_true", help="write nothing; exit 1 when an entry does not resolve"
    )
    args = parser.parse_args(argv)
    try:
        table = mapping()
    except Unresolved as error:
        print(f"UNRESOLVED {error}")
        return 1
    pages = args.pages or sorted(table)
    wrong = [f"{page}: no `sources` in cases/{page}.json" for page in pages if page not in table]
    files = 0
    if args.check:
        wrong += kernel_name_issues() + unresolved(pages)
    else:
        for page in pages:
            try:
                files += len(write(page))
            except Unresolved as error:
                wrong += [str(error)] if str(error) not in wrong else []
    for line in wrong:
        print(f"UNRESOLVED {line}")
    if wrong:
        return 1
    entries = sum(len(table[page]) for page in pages)
    done = "resolve" if args.check else f"written under {DATA / 'sources'} in {files} files"
    print(f"{entries} entries of {len(pages)} pages {done}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
