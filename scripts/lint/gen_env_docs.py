#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Generate ``docs/env.md`` from ``aklr/core/platform/env.py``.

Usage::

    python scripts/lint/gen_env_docs.py           # rewrite docs/env.md
    python scripts/lint/gen_env_docs.py --check   # exit 1 if docs/env.md is out of date

``env.py`` is parsed, not imported, so this runs without torch or a GPU. Each variable's type and
default come from its declaration in the ``TYPE_CHECKING`` block, and its description from the
comment block above its entry in ``environment_variables``:

* ``# ===== Title =====`` starts a section.
* A comment block followed by a bare ``#`` line is a note for the variables that follow it.
* The comment lines directly above an entry describe it. An entry with no comment lines directly
  above it shares the previous entry's description, which needs the same type and default.

A declared variable without a description, or a ``TYPE_CHECKING`` declaration and an entry that
disagree, is an error, so ``--check`` also keeps every new variable documented.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / "aklr" / "core" / "platform" / "env.py"
DOC_FILE = REPO_ROOT / "docs" / "env.md"

SECTION_RE = re.compile(r"^#\s*=+\s*(?P<title>.+?)\s*=+\s*$")


@dataclass
class Variable:
    names: list[str]
    type: str
    default: str
    description: str


@dataclass
class Section:
    title: str
    # notes and variables in source order: a str is a note, a list of Variable is a table
    blocks: list[str | list[Variable]] = field(default_factory=list)


def _table_cell(text: str) -> str:
    """``text`` safe inside a Markdown table cell: ``|`` escaped everywhere (GitHub honours ``\\|``
    inside code spans too), ``<`` and ``>`` outside code spans."""
    parts = text.replace("|", "\\|").split("`")
    for i in range(0, len(parts), 2):
        parts[i] = parts[i].replace("<", "&lt;").replace(">", "&gt;")
    return "`".join(parts)


def _comment_text(lines: list[str]) -> str:
    return " ".join(line.lstrip("#").strip() for line in lines).strip().replace("``", "`")


def _find_declarations(tree: ast.Module) -> dict[str, tuple[str, ast.expr]]:
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            return {
                stmt.target.id: (ast.unparse(stmt.annotation), stmt.value)
                for stmt in node.body
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value
            }
    raise ValueError("no `if TYPE_CHECKING:` block of declarations")


def _find_registry(tree: ast.Module) -> ast.Dict:
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        if isinstance(target, ast.Name) and target.id == "environment_variables":
            if isinstance(node.value, ast.Dict):
                return node.value
    raise ValueError("no `environment_variables = {...}` dict")


def _find_constants(tree: ast.Module) -> dict[str, ast.expr]:
    """The module's ``NAME = <literal>`` assignments, which a declaration may take its default from."""
    constants: dict[str, ast.expr] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                ast.literal_eval(node.value)
            except ValueError:
                continue
            constants[node.targets[0].id] = node.value
    return constants


def _format_default(value: ast.expr, constants: dict[str, ast.expr]) -> str:
    """``None`` and ``""`` read as unset, a bool as the ``1`` / ``0`` that sets it, ``Path("p")`` as the path, a
    module constant as its value, a literal as itself."""
    if isinstance(value, ast.Name) and value.id in constants:
        value = constants[value.id]
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "Path"
        and len(value.args) == 1
        and isinstance(value.args[0], ast.Constant)
    ):
        return f"`{value.args[0].value}`"
    try:
        literal = ast.literal_eval(value)
    except ValueError:
        return f"`{ast.unparse(value)}`"
    if literal is None or literal == "":
        return "unset"
    if isinstance(literal, bool):
        return "`1`" if literal else "`0`"
    return f"`{literal}`"


def parse_env(source: str) -> list[Section]:
    tree = ast.parse(source)
    declarations = _find_declarations(tree)
    constants = _find_constants(tree)
    registry = _find_registry(tree)

    key_lines: dict[int, str] = {}
    for key in registry.keys:
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
            raise ValueError(f"line {key.lineno}: environment_variables keys must be string literals")
        key_lines[key.lineno] = key.value

    names = set(key_lines.values())
    missing = sorted(set(declarations) - names)
    undeclared = sorted(names - set(declarations))
    if missing:
        raise ValueError(f"declared under TYPE_CHECKING but not in environment_variables: {missing}")
    if undeclared:
        raise ValueError(f"in environment_variables but not declared under TYPE_CHECKING: {undeclared}")

    sections: list[Section] = []
    pending: list[str] = []
    table: list[Variable] | None = None
    previous: Variable | None = None

    lines = source.splitlines()
    for lineno in range(registry.lineno, registry.end_lineno + 1):
        stripped = lines[lineno - 1].strip()
        if stripped.startswith("#"):
            match = SECTION_RE.match(stripped)
            if match:
                sections.append(Section(match.group("title")))
                pending, table, previous = [], None, None
            elif stripped == "#":
                if not sections:
                    raise ValueError(f"line {lineno}: a note before the first section")
                sections[-1].blocks.append(_comment_text(pending))
                pending, table, previous = [], None, None
            else:
                pending.append(stripped)
            continue

        name = key_lines.get(lineno)
        if name is None:
            continue
        if not sections:
            raise ValueError(f"line {lineno}: {name} comes before the first section")
        var_type, value = declarations[name]
        default = _format_default(value, constants)
        if pending:
            previous = Variable([name], var_type, default, _comment_text(pending))
            if table is None:
                table = []
                sections[-1].blocks.append(table)
            table.append(previous)
        elif previous is not None and (var_type, default) == (previous.type, previous.default):
            previous.names.append(name)
        else:
            raise ValueError(f"line {lineno}: {name} has no description (a comment block above its entry)")
        pending = []

    return sections


def render(sections: list[Section]) -> str:
    out = [
        "<!-- Generated by scripts/lint/gen_env_docs.py from aklr/core/platform/env.py. Do not edit by hand:",
        "     change the comments in env.py, then run `python scripts/lint/gen_env_docs.py`. -->",
        "",
        "# Environment variables",
        "",
        "AKLR reads the variables below through `aklr.core.platform.env`.",
        "",
        "- Each value is parsed the first time it is read, and that value is kept for the rest of the "
        "process. Set variables before the process starts AKLR; setting one later has no effect.",
        "- Unset and empty read as the default. A value outside the documented ones raises `ValueError` "
        "naming the variable, at its first read: a plugin that reads it at startup ends the process.",
        "- Code that must change a variable at run time calls `env.set_env(name, value)`, which also "
        "drops the cached value.",
        "- To see the value AKLR uses, read `aklr.core.platform.env.<NAME>`.",
        "",
        "Variables owned by other projects (SGLang's, vLLM's and aiter's switches, the vendored "
        "monokernels' `SGLANG_AMD_MONO_*`), and those `benchmarks/` and `harness/` read for "
        "themselves, are not listed here.",
        "",
    ]
    for section in sections:
        out += [f"## {section.title}", ""]
        for block in section.blocks:
            if isinstance(block, str):
                out += [_table_cell(block), ""]
                continue
            out += ["| Variable | Type | Default | Description |", "|---|---|---|---|"]
            for var in block:
                names = "<br>".join(f"`{n}`" for n in var.names)
                cells = (f"`{var.type}`", var.default, var.description)
                out.append(f"| {names} | " + " | ".join(_table_cell(c) for c in cells) + " |")
            out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if docs/env.md is out of date")
    args = parser.parse_args(argv)

    try:
        content = render(parse_env(ENV_FILE.read_text(encoding="utf-8")))
    except ValueError as e:
        print(f"{ENV_FILE.relative_to(REPO_ROOT)}: {e}", file=sys.stderr)
        return 1

    if args.check:
        current = DOC_FILE.read_text(encoding="utf-8") if DOC_FILE.exists() else None
        if current != content:
            print(
                f"{DOC_FILE.relative_to(REPO_ROOT)} is out of date; run `python scripts/lint/gen_env_docs.py`.",
                file=sys.stderr,
            )
            return 1
        return 0

    DOC_FILE.write_text(content, encoding="utf-8")
    print(f"wrote {DOC_FILE.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
