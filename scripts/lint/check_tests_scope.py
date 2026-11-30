# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import ast
import re
import sys
from pathlib import Path

PRIVATE = "private name; test the public API it sits behind (tests/AGENTS.md rule 2)"
KERNEL = "kernels are tested by the validation bench, `python -m aklr validate` (tests/AGENTS.md rule 3)"
DECLARED = "a reference or baseline is a declaration people review, not unit-tested (tests/AGENTS.md rule 4)"
GPU = "tests run without a GPU; replace the GPU, the driver and the compiler with a mock (tests/AGENTS.md rule 6)"

NAMING_CALLS = {
    "import_module",
    "__import__",
    "importorskip",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "patch",
    "object",
    "attrgetter",
    "methodcaller",
}
DOTTED = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*")
DECLARATION_MODULES = {"reference", "baseline"}
FILE_WORDS = {"impls": KERNEL, "reference": DECLARED, "baseline": DECLARED}
MARKERS = {"gpu": GPU, "gfx950": GPU}


def is_private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def name_errors(name: str) -> list[str]:
    parts = name.split(".")
    errors = [f"{name}: {PRIVATE}"] if any(is_private(part) for part in parts) else []
    if parts[:2] == ["aklr", "plugins"]:
        if "impls" in parts:
            errors.append(f"{name}: {KERNEL}")
        if DECLARATION_MODULES & set(parts):
            errors.append(f"{name}: {DECLARED}")
    return errors


def node_errors(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [error for alias in node.names for error in name_errors(alias.name)]
    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        names = [f"{module}.{alias.name}" if module else alias.name for alias in node.names]
        return [error for name in names for error in name_errors(name)]
    if isinstance(node, ast.Attribute):
        receiver = ast.unparse(node.value)
        if node.attr in MARKERS and receiver.endswith("mark"):
            return [f"{receiver}.{node.attr}: {MARKERS[node.attr]}"]
        if is_private(node.attr) and receiver not in ("self", "cls"):
            return [f"{receiver}.{node.attr}: {PRIVATE}"]
    if isinstance(node, ast.Call):
        function = node.func
        called = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
        if called in NAMING_CALLS:
            values = [*node.args, *(keyword.value for keyword in node.keywords)]
            strings = [v.value for v in values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
            return [error for s in strings if DOTTED.fullmatch(s) for error in name_errors(s)]
    return []


def main() -> int:
    errors = []
    for path in sorted(Path("tests").rglob("*.py")):
        if path.parts[1] == "plugins" and path.name.startswith("test_"):
            for word, why in FILE_WORDS.items():
                if word in path.stem.split("_")[1:]:
                    errors.append(f"{path}: a test file named *{word}*: {why}")
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            errors += [f"{path}:{node.lineno}: {error}" for error in node_errors(node)]
    print("\n".join(errors), file=sys.stderr, end="\n" if errors else "")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
