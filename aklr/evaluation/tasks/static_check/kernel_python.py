# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The rules for a kernel's Python sources."""

import ast
import functools
from collections.abc import Iterator

from aklr.core.kernel import Kernel
from aklr.core.operator import Operator
from aklr.evaluation.tasks.static_check.base import KernelCheck

# AKLR's own code, and the engines: a kernel calling the function it replaces would be asked for again
NOT_IMPORTED = ("aklr", "aiter", "sglang", "vllm")
# calls whose effect is the whole process's: torch's settings and random state, files, the terminal, exiting;
# and those that run code or import a module this check does not see
PROCESS_WIDE = (  # each a prefix of what is called
    *("torch.set_", "torch.cuda.set_", "torch.use_deterministic_algorithms", "torch.cuda.stream"),
    *("torch.manual_seed", "torch.seed", "torch.cuda.manual_seed", "torch.cuda.seed"),
    *("torch.save", "torch.load", "importlib."),
)
PROCESS_WIDE_BUILTINS = (
    *("open", "print", "input", "breakpoint", "exit", "quit"),
    *("eval", "exec", "compile", "__import__", "globals", "vars"),
)
# what an engine replaces in another library when it is imported, as sglang does
REPLACED = ("triton.next_power_of_2",)


class SourcesParse(KernelCheck):
    """The sources parse."""

    def check(self, kernel: Kernel, operator: type[Operator]) -> Iterator[str]:
        for path, source in kernel.sources.items():
            parsed = _parse(source) if path.endswith(".py") else None
            if isinstance(parsed, SyntaxError):
                yield f"{path}:{parsed.lineno}: does not parse: {parsed.msg}"


class EntryTakesTheInputs(KernelCheck):
    """The entry is a function taking the operator's inputs, by name and in order, and an asm kernel's launch
    after them, keyword-only.
    """

    def check(self, kernel: Kernel, operator: type[Operator]) -> Iterator[str]:
        file, _, name = kernel.entry.partition("::")
        tree = _trees(kernel).get(file)
        if tree is None:  # a hip kernel's entry, or one that does not parse
            return
        function = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
        if function is None:
            yield f"{file}:1: no function {name} at its top level"
            return
        takes_launch = kernel.language == "asm"
        args = function.args
        taken = [arg.arg for arg in (*args.args, *args.kwonlyargs)]
        inputs = list(operator.definition.inputs)
        expected = [*inputs, "launch"] if takes_launch else inputs
        at = f"{file}:{function.lineno}: {name} must take"
        if taken != expected or args.posonlyargs or args.vararg or args.kwarg:
            then = ", then launch" if takes_launch else ""
            yield f"{at} the operator's inputs{then}, by name and in order: {', '.join(expected)}"
        elif takes_launch and not args.kwonlyargs:
            yield f"{at} launch keyword-only: def {name}(..., *, launch)"


class ImportsNoEngine(KernelCheck):
    """The sources import neither AKLR nor an engine."""

    def check(self, kernel: Kernel, operator: type[Operator]) -> Iterator[str]:
        for path, tree in _trees(kernel).items():
            yield from (f"{path}:{line}: {what}" for line, what in sorted(set(_imports(tree))))


class LeavesTheProcessAsItWas(KernelCheck):
    """The sources leave the process as it was: they have no global or nonlocal statement, change no setting
    or random state of torch, and reach no file, terminal or code this check does not see. PROCESS_WIDE and
    PROCESS_WIDE_BUILTINS have the calls.
    """

    def check(self, kernel: Kernel, operator: type[Operator]) -> Iterator[str]:
        for path, tree in _trees(kernel).items():
            yield from (f"{path}:{line}: {what}" for line, what in sorted(set(_process_wide(tree))))


class NamesNothingReplaced(KernelCheck):
    """The sources name nothing of REPLACED, and define such a function themselves: the kernel compiled
    ahead is another than the one compiled where the engine is imported.
    """

    def check(self, kernel: Kernel, operator: type[Operator]) -> Iterator[str]:
        for path, tree in _trees(kernel).items():
            imported = _imported(tree)
            named = {
                (node.lineno, name)
                for node in ast.walk(tree)
                if isinstance(node, ast.Attribute | ast.Name)
                and (name := _dotted(node, imported)) in REPLACED
            }
            yield from (f"{path}:{line}: names {name}" for line, name in sorted(named))


@functools.lru_cache(maxsize=64)  # every rule asks for the same few
def _parse(source: str) -> ast.Module | SyntaxError:
    try:
        return ast.parse(source)
    except SyntaxError as e:
        return e


def _trees(kernel: Kernel) -> dict[str, ast.Module]:
    """The kernel's Python sources that parse, by their paths."""
    parsed = {path: _parse(source) for path, source in kernel.sources.items() if path.endswith(".py")}
    return {path: tree for path, tree in parsed.items() if isinstance(tree, ast.Module)}


def _imports(tree: ast.Module) -> Iterator[tuple[int, str]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            modules = [node.module]
        else:
            continue
        for module in modules:
            if module.partition(".")[0] in NOT_IMPORTED:
                yield node.lineno, f"imports {module}"


def _process_wide(tree: ast.Module) -> Iterator[tuple[int, str]]:
    imported = _imported(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Global | ast.Nonlocal):
            yield node.lineno, f"a {type(node).__name__.lower()} statement"
        elif isinstance(node, ast.Call):
            called = _dotted(node.func, imported)
            if called is None:
                continue
            is_builtin = called.removeprefix("builtins.") in PROCESS_WIDE_BUILTINS
            if is_builtin or called.startswith(PROCESS_WIDE):
                yield node.lineno, f"calls {called}"


def _imported(tree: ast.Module) -> dict[str, str]:
    """A name an import gives another thing -> the thing, such as t -> torch."""
    imported: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.asname: alias.name for alias in node.names if alias.asname}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            imported |= {alias.asname or alias.name: f"{node.module}.{alias.name}" for alias in node.names}
    return imported


def _dotted(node: ast.expr, imported: dict[str, str]) -> str | None:
    """What an expression such as t.cuda.manual_seed names, t standing for what it was imported as."""
    attributes = []
    while isinstance(node, ast.Attribute):
        attributes.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([imported.get(node.id, node.id), *reversed(attributes)])
