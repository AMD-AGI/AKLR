#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check the skills under harness/skills: run from the repository root.

Each directory has a ``SKILL.md`` whose frontmatter names it and describes it, and every relative link in a
skill's Markdown files leads to a file. The kernel optimization book's pages have a lint of their own
(``book_lint``): of the book, only ``SKILL.md`` files are checked here."""

import re
import sys
from pathlib import Path

SKILLS = Path("harness/skills")
BOOK = SKILLS / "kernel-optimization-book"
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)


def link_errors(path: Path) -> list[str]:
    errors, fenced = [], False
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if fenced:
            continue
        for target in LINK.findall(line):
            file = target.split("#")[0]
            if (
                file
                and "://" not in file
                and not file.startswith("mailto:")
                and not (path.parent / file).exists()
            ):
                errors.append(f"{path}:{number}: {file}: no such file")
    return errors


def main() -> int:
    errors = []
    for directory in sorted(path for path in SKILLS.iterdir() if path.is_dir()):
        skill = directory / "SKILL.md"
        if not skill.is_file():
            errors.append(f"{directory}: no SKILL.md")
            continue
        matched = FRONTMATTER.match(skill.read_text())
        lines = matched[1].splitlines() if matched else []
        fields = dict(line.split(":", 1) for line in lines if ":" in line)
        if not fields.get("name", "").strip() or not fields.get("description", "").strip():
            errors.append(f"{skill}: no frontmatter with a name and a description")
        elif fields["name"].strip() != directory.name:
            errors.append(f"{skill}: name: {fields['name'].strip()} is not its directory, {directory.name}")
        pages = directory.rglob("SKILL.md") if directory == BOOK else directory.rglob("*.md")
        for page in sorted(pages):
            errors += link_errors(page)
    print("\n".join(errors), file=sys.stderr, end="\n" if errors else "")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
