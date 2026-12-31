# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The mechanical half of the delivery rules, over what a change adds to its Python files.

Only what the change owns is judged: a comment block that touches a line it added, a docstring that is new or differs
from the base, and the lines it added. Debt the base already carried is left to whoever owns it.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from kernelforge.utils.timing import run_git

MAX_BLOCK_LINES = 3
MAX_COMMENT_SHARE = 0.04
_NUMBERS = re.compile(r"\d+\.\d+|\d+x\d+|\bdB\b|TFLOP|\b\d{3,}\b")
_DEBUG = re.compile(r"\bdebug\b|\btmp\b|\bprint\(|\bbreakpoint\(|\bTODO\b|\bFIXME\b|\bXXX\b", re.IGNORECASE)
_CJK = re.compile("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_HUNK = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def _added_lines(workspace: Path, base: str, path: str) -> set[int]:
    lines: set[int] = set()
    for match in _HUNK.finditer(run_git(workspace, "diff", "-U0", base, "--", path).stdout):
        start, count = int(match.group(1)), int(match.group(2) or 1)
        lines.update(range(start, start + count))
    return lines


def _license_header(lines: list[str]) -> int:
    """How many leading comment lines are the license header, which no rule counts."""
    end = 0
    while end < len(lines) and lines[end].lstrip().startswith("#"):
        end += 1
    return end if any("SPDX" in line or "Copyright" in line for line in lines[:end]) else 0


def _docstrings(source: str) -> dict[str, tuple[str, int]]:
    """Every docstring by the dotted name of what it documents, with its line; none when the source does not parse."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    found, pending = {}, [(tree, "<module>")]
    while pending:
        node, name = pending.pop()
        doc = ast.get_docstring(node, clean=False)
        if doc is not None:
            found[name] = (doc, node.body[0].lineno)
        pending += [
            (child, child.name if node is tree else f"{name}.{child.name}")
            for child in ast.iter_child_nodes(node)
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
    return found


def _docstring_findings(path: str, source: str, base_source: str) -> list[str]:
    base_docs = _docstrings(base_source)
    findings = []
    for name, (doc, line) in _docstrings(source).items():
        if base_docs.get(name, (None,))[0] == doc:
            continue
        length = doc.strip("\n").count("\n") + 1
        if length > MAX_BLOCK_LINES:
            findings.append(f"{path}:{line}: [block] the docstring of {name} has {length} lines")
        findings += [
            f"{path}:{line}: [number] the docstring of {name} quotes {hit!r}"
            for hit in sorted(set(_NUMBERS.findall(doc)))
        ]
    return findings


def _comment_findings(path: str, lines: list[str], added: set[int], header: int) -> list[str]:
    findings, start = [], header
    while start < len(lines):
        end = start
        while end < len(lines) and lines[end].lstrip().startswith("#"):
            end += 1
        if end == start:
            start += 1
            continue
        if set(range(start + 1, end + 1)) & added:
            if end - start > MAX_BLOCK_LINES:
                findings.append(f"{path}:{start + 1}: [block] a comment block of {end - start} lines")
            findings += [
                f"{path}:{index + 1}: [number] a comment quotes {hit!r}"
                for index in range(start, end)
                for hit in _NUMBERS.findall(lines[index])
            ]
        start = end
    return findings


def _line_findings(path: str, lines: list[str], scope: list[int]) -> list[str]:
    findings = []
    comments = sum(lines[number - 1].lstrip().startswith("#") for number in scope)
    if scope and comments > MAX_COMMENT_SHARE * len(scope):
        findings.append(
            f"{path}:{scope[0]}: [density] {comments} of the {len(scope)} added lines are comments, "
            f"over {MAX_COMMENT_SHARE:.0%}"
        )
    for number in scope:
        text = lines[number - 1].strip()
        if _DEBUG.search(text):
            findings.append(f"{path}:{number}: [debug] {text[:100]}")
        if _CJK.search(text):
            findings.append(f"{path}:{number}: [language] {text[:100]}")
    return findings


def style_findings(workspace: Path, base: str, paths: tuple[str, ...]) -> list[str]:
    """What the working tree adds since ``base`` that breaks the rules, over the Python files among ``paths``."""
    findings: list[str] = []
    for path in paths:
        file = workspace / path
        if not path.endswith(".py") or not file.is_file():
            continue
        source = file.read_text(encoding="utf-8")
        lines = source.splitlines()
        shown = run_git(workspace, "show", f"{base}:{path}")
        added = (
            _added_lines(workspace, base, path) if shown.returncode == 0 else set(range(1, len(lines) + 1))
        )
        header = _license_header(lines)
        added -= set(range(1, header + 1))
        findings += _docstring_findings(path, source, shown.stdout if shown.returncode == 0 else "")
        findings += _comment_findings(path, lines, added, header)
        findings += _line_findings(path, lines, sorted(number for number in added if number <= len(lines)))
    return findings
