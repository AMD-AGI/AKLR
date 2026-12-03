#!/usr/bin/env python3
"""Does analysis/case_kernels.json still describe the case pages and the kernels of the checkout at hand?

    python maintenance/book_case_kernels.py            # the checkout this book is kept in
    python maintenance/book_case_kernels.py /path/to   # another checkout

The table says, per case page, which contracts the page is written for and patterns over the names of the kernel
definitions it covers (`analysis/advise.py` prints from it whether a page is written for a task's op and shape).
Exit 1 when an entry names a page that is not there, a contract with no kernel definition in the checkout, or a
pattern that matches none; a case page of an op other than GEMM that the table does not list is reported and does
not fail (the tool then falls back on the digits in its title). Needs no GPU.
"""

from __future__ import annotations

import fnmatch
import json
import sys
from pathlib import Path

BOOK = Path(__file__).resolve().parent.parent


def checkout(argument: str | None) -> Path:
    if argument:
        return Path(argument)
    for folder in BOOK.parents:
        if (folder / "aklr" / "plugins").is_dir():
            return folder
    raise SystemExit("no checkout above the book: pass one")


def main() -> int:
    root = checkout(sys.argv[1] if len(sys.argv) > 1 else None)
    table = {
        page: entry
        for page, entry in json.loads((BOOK / "analysis" / "case_kernels.json").read_text()).items()
        if not page.startswith("_")
    }
    names: dict[str, set[str]] = {}
    for path in root.glob("aklr/**/impls/**/*.json"):
        try:
            raw = json.loads(path.read_text())
        except ValueError:
            continue
        if raw.get("contract_id") and raw.get("name"):
            names.setdefault(raw["contract_id"].split("@")[0], set()).add(raw["name"])
    every = set().union(*names.values()) if names else set()
    wrong = []
    for page, entry in sorted(table.items()):
        if not (BOOK / "cases" / f"{page}.md").is_file():
            wrong.append(f"{page}: no such case page")
        for contract in entry.get("contracts", []):
            if contract not in names:
                wrong.append(f"{page}: contract {contract} has no kernel definition in {root}")
        for pattern in entry.get("kernels", []):
            if not fnmatch.filter(every, pattern):
                wrong.append(f"{page}: pattern {pattern} matches no kernel definition")
    unlisted = []
    for path in sorted((BOOK / "cases").glob("*.md")):
        front = path.read_text().split("\n---", 1)[0]
        if "\nkind: case" in front and "\nops: [gemm]" not in front and path.stem not in table:
            unlisted.append(path.stem)
    for line in wrong:
        print(f"WRONG {line}")
    for page in unlisted:
        print(f"UNLISTED cases/{page}.md (not a GEMM page): add its contracts and kernels")
    print(
        f"{len(table)} case pages listed, {len(wrong)} wrong entries, {len(unlisted)} pages not listed, against {root}"
    )
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
