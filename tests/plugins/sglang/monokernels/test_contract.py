# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The SGLang names the vendored monokernels read, against the installed SGLang: static (AST), on any host.

sgl-amd-mono's modules list what they read of SGLang in ``SGLANG_READS`` (file under sglang/ -> names; a
parameter as ``f(p)`` or ``C.f(p)``, a string literal as ``"x"``; ``new.py|old.py`` for a file that moved),
written against the SGLang its main branch follows. The specs here run on the SGLang releases
``monokernels.SPECS`` names: a name the release lacks fails here, naming the file, not at a server's start."""

import ast
import importlib.metadata
import importlib.util
import warnings
from functools import cache
from pathlib import Path

import pytest

from aklr.plugins.sglang import hook, monokernels

PACKAGE = Path(monokernels.__file__).resolve().parent


def _declared(path: Path) -> dict:
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SGLANG_READS" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    return {}


def _sglang_imports(path: Path) -> set:
    return {
        alias.asname or alias.name
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("sglang.")
        for alias in node.names
    }


READERS = [
    path
    for directory in ("common", "deepseek_v41")
    for path in sorted((PACKAGE / directory).rglob("*.py"))
    if _declared(path) or _sglang_imports(path)
]


def _id(path: Path) -> str:
    return str(path.relative_to(PACKAGE))


@pytest.fixture(scope="module")
def sglang_root() -> Path:
    try:
        installed = hook.sglang_version()
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("sglang is not installed")
    if not any(
        hook.sglang_version_matches(installed, versions) for _, versions in monokernels.SPECS.values()
    ):
        pytest.skip("no spec was tested on the installed sglang")
    # the source, without importing SGLang
    return Path(importlib.util.find_spec("sglang").origin).resolve().parent


@cache
def _provided(path: Path) -> frozenset:
    """What a source file provides: definitions, assignment targets, imported names, parameters and string
    literals, as ``SGLANG_READS`` names them."""
    names = set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # SGLang's own, of an escape in a string
        tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            names.add(node.name)
            params = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            names.update(f"{node.name}({p.arg})" for p in params)
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
            for f in node.body:
                if isinstance(f, ast.FunctionDef | ast.AsyncFunctionDef):
                    params = f.args.posonlyargs + f.args.args + f.args.kwonlyargs
                    names.update(f"{node.name}.{f.name}({p.arg})" for p in params)
        elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                for t in ast.walk(target):
                    if isinstance(t, ast.Name):
                        names.add(t.id)
                    elif isinstance(t, ast.Attribute):
                        names.add(t.attr)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            names.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.add(f'"{node.value}"')
    return frozenset(names)


def test_some_module_reads_sglang():
    assert READERS


@pytest.mark.parametrize("path", READERS, ids=_id)
def test_every_sglang_import_is_declared(path):
    declared = {name for names in _declared(path).values() for name in names}
    undeclared = _sglang_imports(path) - declared
    assert not undeclared, f"{_id(path)}: declare {sorted(undeclared)} in SGLANG_READS"


@pytest.mark.parametrize("path", READERS, ids=_id)
def test_the_installed_sglang_provides_what_a_module_reads(path, sglang_root):
    missing = []
    for pattern, names in _declared(path).items():
        files = next((found for a in pattern.split("|") if (found := sorted(sglang_root.glob(a)))), [])
        assert files, f"{_id(path)}: no file of the installed sglang matches {pattern}"
        provided = frozenset().union(*map(_provided, files))
        missing += [f"{pattern}: {name}" for name in names if name not in provided]
    assert not missing, f"the installed sglang does not provide what {_id(path)} reads:\n  " + "\n  ".join(
        missing
    )
