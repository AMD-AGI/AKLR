#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check the layout of tests/, which ruff cannot: run from the repository root.

Every directory has an ``__init__.py``; ``tests/<path>/test_<what>.py`` tests code in ``aklr/<path>/``
(``tests/benchmarks/`` tests ``benchmarks/`` at the repository root); no module imports a ``test_*.py`` or
a ``conftest.py``; a fixture is in a ``conftest.py`` or a test module, and a ``conftest.py`` holds fixtures
and hooks only; no ``unittest`` test case (``TestCase``, ``IsolatedAsyncioTestCase``, or one imported
under another name)."""

import ast
import sys
from pathlib import Path


def unittest_cases(tree: ast.AST) -> set[str]:
    """The names a module gives to unittest's test case classes with ``from unittest import ... as``."""
    return {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "unittest"
        for alias in node.names
        if alias.name.endswith("TestCase")
    }


def main() -> int:
    errors = []
    paths = sorted(Path("tests").rglob("*.py"))
    for directory in sorted({parent for path in paths for parent in path.parents if parent.parts}):
        if not (directory / "__init__.py").is_file():
            errors.append(f"{directory}/: no __init__.py")
    for path in paths:
        is_test = path.name.startswith("test_")
        # tests/benchmarks/ tests benchmarks/ at the repository root, outside aklr/
        mirrored = "benchmarks" if path.parts[1] == "benchmarks" else "aklr"
        package = Path(*path.parts[1:-1]) if mirrored == "benchmarks" else Path("aklr", *path.parts[1:-1])
        if is_test and not package.is_dir():
            errors.append(f"{path}: no {package}/ to test; a test's directory mirrors {mirrored}/")
        tree = ast.parse(path.read_text(), str(path))
        cases = unittest_cases(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import | ast.ImportFrom):
                # only import statements are seen: importlib.import_module("...") is not
                module = getattr(node, "module", None) or ""
                modules = [module] if module else []
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    # `from pkg import name`: name is a module only if pkg/name.py exists
                    parts = module.split(".") if module else []
                    # shortcut: looks under the repository root and beside the file only, a module on
                    # another sys.path entry is not seen; upgrade if tests start importing that way
                    roots = [Path(), path.parent]
                    if node.level:  # a level above the repository resolves nowhere
                        roots = [path.parents[node.level - 1]] if node.level <= len(path.parents) else []
                    modules += [
                        f"{module}.{alias.name}"
                        for alias in node.names
                        if any(root.joinpath(*parts, f"{alias.name}.py").is_file() for root in roots)
                    ]
                for name in modules:
                    last = name.rpartition(".")[2]
                    if last.startswith("test_") or last == "conftest":
                        errors.append(
                            f"{path}:{node.lineno}: imports {name}; shared code goes in a helper module, "
                            "shared fixtures in conftest.py"
                        )
            elif isinstance(node, ast.FunctionDef) and not is_test and path.name != "conftest.py":
                for decorator in node.decorator_list:
                    if "fixture" in ast.unparse(decorator):
                        errors.append(
                            f"{path}:{node.lineno}: fixture {node.name} outside conftest.py and test_*.py"
                        )
            elif isinstance(node, ast.ClassDef):
                bases = [ast.unparse(base) for base in node.bases]
                if any(base in cases or base.rpartition(".")[2].endswith("TestCase") for base in bases):
                    errors.append(
                        f"{path}:{node.lineno}: {node.name}: a unittest.TestCase; write plain "
                        "`def test_<behaviour>` functions with bare assert"
                    )
        if path.name == "conftest.py":
            for node in ast.parse(path.read_text(), str(path)).body:
                if not isinstance(node, ast.FunctionDef) or node.name.startswith("pytest_"):
                    continue
                if not any("fixture" in ast.unparse(decorator) for decorator in node.decorator_list):
                    errors.append(
                        f"{path}:{node.lineno}: {node.name}: a conftest.py holds fixtures and hooks only; "
                        "shared code goes in a plain module beside the tests"
                    )
    print("\n".join(errors), file=sys.stderr, end="\n" if errors else "")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
