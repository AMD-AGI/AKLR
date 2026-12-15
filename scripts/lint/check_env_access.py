#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check that aklr/ reads every ``AKLR_*`` variable through ``aklr.core.platform.env``, and that every
one it names is declared there: run from the repository root.

An ``AKLR_*`` name in ``aklr/`` is an error when ``environment_variables`` in ``env.py`` has no entry of
it, or when ``os.environ`` / ``os.getenv`` reads it. ``env.AKLR_*`` of an undeclared name is an error in
``tests/`` too. ``env.py`` is parsed, not imported."""

import ast
import re
import sys
from pathlib import Path

ENV_FILE = Path("aklr/core/platform/env.py")
NAME = re.compile(r"AKLR_[A-Z0-9_]+")
ENVIRON = re.compile(r"(^|\.)(environ(\.\w+)?|getenv)$")


def declared() -> set[str]:
    for node in ast.walk(ast.parse(ENV_FILE.read_text(), str(ENV_FILE))):
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
        if any(isinstance(t, ast.Name) and t.id == "environment_variables" for t in targets):
            return {key.value for key in node.value.keys if isinstance(key, ast.Constant)}
    raise SystemExit(f"{ENV_FILE}: no environment_variables")


def reads_environment(node: ast.AST) -> bool:
    """Whether ``node``, the parent of a name, takes it to ``os.environ`` or ``os.getenv``."""
    if isinstance(node, ast.Call):
        return bool(ENVIRON.search(ast.unparse(node.func)))
    if isinstance(node, ast.Subscript):
        return bool(ENVIRON.search(ast.unparse(node.value)))
    if isinstance(node, ast.Compare):
        return any(ENVIRON.search(ast.unparse(comparator)) for comparator in node.comparators)
    return False


def file_errors(path: Path, names: set[str], strings: bool) -> list[str]:
    errors = []
    tree = ast.parse(path.read_text(), str(path))
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    undeclared = (
        f"not declared in {ENV_FILE}: add its TYPE_CHECKING declaration and environment_variables entry"
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and NAME.fullmatch(node.attr) and ast.unparse(node.value) == "env":
            if node.attr not in names:
                errors.append(f"{path}:{node.lineno}: {node.attr}: {undeclared}")
        elif strings and isinstance(node, ast.Constant) and isinstance(node.value, str):
            if not NAME.fullmatch(node.value):
                continue
            if node.value not in names:
                errors.append(f"{path}:{node.lineno}: {node.value}: {undeclared}")
            elif reads_environment(parents[node]):
                errors.append(
                    f"{path}:{node.lineno}: {node.value}: read it as env.{node.value} "
                    "(from aklr.core.platform import env), not through os.environ or os.getenv"
                )
    return errors


def main() -> int:
    names = declared()
    errors = []
    for root in ("aklr", "tests"):
        for path in sorted(Path(root).rglob("*.py")):
            if path != ENV_FILE:
                errors += file_errors(path, names, strings=root == "aklr")
    print("\n".join(errors), file=sys.stderr, end="\n" if errors else "")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
