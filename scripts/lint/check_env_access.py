#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check that aklr/ reads every ``AKLR_*`` variable through ``aklr.core.platform.env``, and that every
one it names is declared there: run from the repository root.

An ``AKLR_*`` name in ``aklr/`` is an error when ``environment_variables`` in ``env.py`` has no entry of
it, or when ``os.environ`` / ``os.getenv`` reads it: as a string there, a keyword argument included, or
through a name the file binds to that string. A name built at run time is not seen. ``env.AKLR_*`` of an
undeclared name is an error in ``tests/``, ``benchmarks/`` and ``harness/`` too, whose other variables
are their own. ``env.py`` is parsed, not imported."""

import ast
import re
import sys
from pathlib import Path

ENV_FILE = Path("aklr/core/platform/env.py")
NAME = re.compile(r"AKLR_[A-Z0-9_]+")
ENVIRON = re.compile(r"(^|\.)(environ(\.\w+)?|getenv)$")
ATTRIBUTES_ONLY = ("tests", "benchmarks", "harness")


def declared() -> set[str]:
    for node in ast.walk(ast.parse(ENV_FILE.read_text(), str(ENV_FILE))):
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
        if any(isinstance(t, ast.Name) and t.id == "environment_variables" for t in targets):
            return {key.value for key in node.value.keys if isinstance(key, ast.Constant)}
    raise SystemExit(f"{ENV_FILE}: no environment_variables")


def environment_keys(node: ast.AST) -> list[ast.expr]:
    """The expressions ``node`` takes to ``os.environ`` or ``os.getenv`` as a variable's name."""
    if isinstance(node, ast.Call) and ENVIRON.search(ast.unparse(node.func)):
        return [*node.args, *(keyword.value for keyword in node.keywords)]
    if isinstance(node, ast.Subscript) and ENVIRON.search(ast.unparse(node.value)):
        return [node.slice]
    if isinstance(node, ast.Compare) and any(ENVIRON.search(ast.unparse(c)) for c in node.comparators):
        return [node.left]
    return []


def bound_names(tree: ast.AST) -> dict[str, str]:
    """The names the file binds to an ``AKLR_*`` string, with that string."""
    bound = {}
    for node in ast.walk(tree):
        value = getattr(node, "value", None)
        if not isinstance(node, ast.Assign | ast.AnnAssign) or not isinstance(value, ast.Constant):
            continue
        if isinstance(value.value, str) and NAME.fullmatch(value.value):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            bound.update({target.id: value.value for target in targets if isinstance(target, ast.Name)})
    return bound


def file_errors(path: Path, names: set[str], strings: bool) -> list[str]:
    errors = []
    tree = ast.parse(path.read_text(), str(path))
    bound = bound_names(tree) if strings else {}
    undeclared = (
        f"not declared in {ENV_FILE}: add its TYPE_CHECKING declaration and environment_variables entry"
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and NAME.fullmatch(node.attr) and ast.unparse(node.value) == "env":
            if node.attr not in names:
                errors.append(f"{path}:{node.lineno}: {node.attr}: {undeclared}")
        elif not strings:
            continue
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and NAME.fullmatch(node.value):
            if node.value not in names:
                errors.append(f"{path}:{node.lineno}: {node.value}: {undeclared}")
        for key in environment_keys(node):
            name = key.value if isinstance(key, ast.Constant) else bound.get(ast.unparse(key))
            if isinstance(name, str) and name in names:
                errors.append(
                    f"{path}:{key.lineno}: {name}: read it as env.{name} "
                    "(from aklr.core.platform import env), not through os.environ or os.getenv"
                )
    return errors


def main() -> int:
    names = declared()
    errors = []
    for root in ("aklr", *ATTRIBUTES_ONLY):
        for path in sorted(Path(root).rglob("*.py")):
            if path != ENV_FILE:
                errors += file_errors(path, names, strings=root == "aklr")
    print("\n".join(errors), file=sys.stderr, end="\n" if errors else "")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
