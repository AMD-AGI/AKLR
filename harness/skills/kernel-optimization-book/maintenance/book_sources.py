#!/usr/bin/env python3
"""Write the whole kernels of the case pages under cases/sources/<page>/ from the kernel definitions they come from.

    python maintenance/book_sources.py [page ...]   # the mapped kernels of these pages; of every page when none is named
    python maintenance/book_sources.py --check      # write nothing: does every mapped entry resolve?

A kernel delivered in the checkout this book is kept in is not copied into git. A case page's file
`analysis/cases/<page>.json` says under `sources`, per entry of `cases/sources/<page>/`, which kernel definition the
entry comes from, as a path from the checkout's root:

    {"sources": {"<entry>": {"definition": "<path>.json", "source": "<path>", "replace": [["old", "new"], ...]}}}

- An entry `kernel_<n>.py` is the one source file of its definition; of a definition of several files it is the file
  `source` names. An entry `kernel_<n>` is a folder that holds every source file of its definition at its own path.
- The text goes through RULES, which replace what names the checkout the kernel was delivered in, then through the
  entry's `replace` pairs, exact strings applied in order to every file of the entry: the lines a copy changed by
  hand. `source` and `replace` are optional.

Writing is lenient, checking strict. Writing puts into a page's folder the entries that resolve and removes what
else is there (an earlier copy, a cache): an entry whose definition is gone is written from the one definition its
folder holds now, when no other entry maps that one (the kernel was delivered anew under another file name), with a
note on stderr; an entry that cannot be written is named, and the page's other entries are still written.

`--check` exits 1 and names the page and entry when a mapping file cannot be read, a mapped definition is missing or
holds no source, the text one of the entry's `replace` pairs changes is gone (the kernel was delivered anew: read
the hand change again), or a file it would write still names the checkout or a kernel definition; otherwise it
prints how many entries of how many pages resolve. `analysis/advise.py` calls `write` for every page it lists, each
time. Git ignores the folders written (`cases/sources/.gitignore`). Needs no GPU.

For a copy of the book that is read with no checkout above it, run the script with no page first: it writes every
mapped kernel, and the copy then takes `cases/sources/` along with the pages.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

BOOK = Path(__file__).resolve().parent.parent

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
    """A mapped entry that cannot be written, or that the check refuses: its mapping file cannot be read, its
    definition is missing or holds no source, the text a `replace` pair changes is gone, or a file would still
    name the checkout or a kernel definition."""


def checkout() -> Path:
    for folder in BOOK.parents:
        if (folder / "aklr" / "plugins").is_dir():
            return folder
    raise Unresolved("no checkout above the book")


def mapping(book: Path | None = None) -> dict[str, dict[str, dict]]:
    """Per case page, per entry of its folder, the definition the entry comes from: the `sources` of the page's file
    `analysis/cases/<page>.json`."""
    book = book or BOOK
    found = {}
    for path in sorted((book / "analysis" / "cases").glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            entries = record.get("sources")
        except (ValueError, AttributeError) as error:
            raise Unresolved(f"analysis/cases/{path.name} is not a JSON object: {error}") from None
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


def successor(root: Path, definition: str, taken: frozenset[str]) -> Path | None:
    """The definition that took a missing one's place: the only one its folder holds now, when no entry maps that
    one already and no other entry maps into that folder (`taken`: the definitions the book's entries map). A kernel
    delivered anew keeps its folder and gets another file name; a folder that held several kernels may hold one the
    book never mapped, which is not it."""
    folder = (root / definition).parent
    others = sorted(folder.glob("*.json")) if folder.is_dir() else []
    if len(others) != 1 or others[0].relative_to(root).as_posix() in taken:
        return None
    mapped_here = [name for name in taken if (root / name).parent == folder]
    if mapped_here != [definition]:
        return None
    return others[0]


def entry_files(
    root: Path,
    page: str,
    entry: str,
    record: dict,
    taken: frozenset[str] = frozenset(),
    lenient: bool = False,
) -> dict[str, str]:
    """The files of one mapped entry: their paths under cases/sources/<page>/, each with its text. `taken` is the
    definitions the book's entries map (`successor`). Strict as the check is, unless `lenient`: then an entry whose
    definition is gone is read from the one that took its place, with a note on stderr, and a file that still names
    the checkout or a kernel definition is returned as it is."""
    name, definition = f"{page}/{entry}", record.get("definition") if isinstance(record, dict) else None
    if not definition:
        raise Unresolved(f"{name}: its mapping names no `definition`")
    path = root / definition
    if not path.is_file():
        after = successor(root, definition, taken)
        if after is None:
            raise Unresolved(f"{name}: {definition} is missing")
        if not lenient:
            raise Unresolved(
                f"{name}: {definition} is missing; its folder now holds {after.name}: map the entry to it"
            )
        print(f"{name}: written from {after.name}, which took the place of {definition}", file=sys.stderr)
        path = after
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


def taken_definitions(table: dict[str, dict[str, dict]]) -> frozenset[str]:
    """The definitions the book's entries map."""
    return frozenset(
        record["definition"]
        for mapped in table.values()
        for record in mapped.values()
        if isinstance(record, dict) and record.get("definition")
    )


def committed_folders(book: Path | None = None) -> frozenset[str]:
    """The folders of cases/sources/ that hold committed kernels, by page: the ones its `.gitignore` excepts
    (`!/<page>/`)."""
    ignore = (book or BOOK) / "cases" / "sources" / ".gitignore"
    lines = ignore.read_text("utf-8").splitlines() if ignore.is_file() else []
    return frozenset(line[2:].strip("/") for line in lines if line.startswith("!/"))


def generated_in_committed(page: str, book: Path | None = None) -> frozenset[str]:
    """The files of a committed folder that are written, not committed: the ones its `.gitignore` names one by one
    (`/<page>/<file>`), as paths under the folder."""
    ignore = (book or BOOK) / "cases" / "sources" / ".gitignore"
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
    """Write the mapped kernels of a case page under cases/sources/<page>/ and return the files written: none for a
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
    taken = taken_definitions(table)
    files: dict[str, str] = {}
    wrong = []
    for entry, record in entries.items():
        try:
            files.update(entry_files(root, page, entry, record, taken, lenient=True))
        except Unresolved as error:
            wrong.append(str(error))
    folder = BOOK / "cases" / "sources" / page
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


def unresolved(pages: list[str]) -> list[str]:
    """The mapped entries of these pages that the check refuses, each with why. Writes nothing."""
    try:
        table = mapping()
        root = checkout()
    except Unresolved as error:
        return [str(error)]
    wrong = []
    taken = taken_definitions(table)
    for page in pages:
        for entry, record in table.get(page, {}).items():
            try:
                entry_files(root, page, entry, record, taken)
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
    wrong = [f"{page}: no `sources` in analysis/cases/{page}.json" for page in pages if page not in table]
    files = 0
    if args.check:
        wrong += unresolved(pages)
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
    done = "resolve" if args.check else f"written under cases/sources/ in {files} files"
    print(f"{entries} entries of {len(pages)} pages {done}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
