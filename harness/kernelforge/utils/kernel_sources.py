# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A kernel's Python sources, parsed, and the functions that its entry reaches in them.

Everything is static: no source is imported. A name is followed through the files' relative imports, and a kernel that
runs on the GPU (``@triton.jit`` and its like) is not entered.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPES = (*_FUNCTIONS, ast.Lambda, ast.ClassDef)
_NAMED = (*_FUNCTIONS, ast.ClassDef, ast.ExceptHandler)
_DEVICE_DECORATORS = (
    *("flydsl.compiler.kernel", "flydsl.compiler.jit"),
    *("triton.jit", "triton.experimental.gluon.jit"),
)
_CACHE_DECORATORS = ("functools.cache", "functools.lru_cache")

Definition = tuple[str, ast.FunctionDef]


def _bound_name(alias: ast.alias) -> str:
    return alias.asname or alias.name.partition(".")[0]


def _own_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    """The nodes of ``scope`` outside the functions and classes defined in it, those themselves included."""
    for child in ast.iter_child_nodes(scope):
        yield child
        if not isinstance(child, _SCOPES):
            yield from _own_nodes(child)


def _own_and_class_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    for node in _own_nodes(scope):
        yield node
        if isinstance(node, ast.ClassDef):
            yield from _own_and_class_nodes(node)


def _bindings(nodes: Iterable[ast.AST]) -> frozenset[str]:
    """The names that ``nodes`` bind."""
    names = set()
    for node in nodes:
        if isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            names.add(node.id)
        elif isinstance(node, (*_NAMED, ast.MatchAs, ast.MatchStar)):
            names.add(node.name)
        elif isinstance(node, ast.MatchMapping):
            names.add(node.rest)
        elif isinstance(node, ast.alias):
            names.add(_bound_name(node))
    names.discard(None)
    return frozenset(names)


class KernelSources:
    """The files of one kernel by name. A file that does not parse is in ``parse_errors`` and in nothing else."""

    def __init__(self, sources: dict[str, str], entry_file: str, entry_symbol: str) -> None:
        self.trees: dict[str, ast.Module] = {}
        self.parse_errors: dict[str, str] = {}
        for path, text in sources.items():
            try:
                self.trees[path] = ast.parse(text, filename=path)
            except (SyntaxError, ValueError, MemoryError) as error:
                self.parse_errors[path] = str(error)
        self.top_level_names = {path: _bindings(_own_nodes(tree)) for path, tree in self.trees.items()}
        self.defs = {
            path: {node.name: node for node in tree.body if isinstance(node, _FUNCTIONS)}
            for path, tree in self.trees.items()
        }
        self.parsed_sources = {path: ParsedSource(self, tree) for path, tree in self.trees.items()}
        self.entry_path = entry_file
        self.entry = self.defs.get(entry_file, {}).get(entry_symbol)
        self.compile_functions: list[Definition] = [
            (path, function)
            for path, source in self.parsed_sources.items()
            for function in self.defs[path].values()
            if function is not self.entry and source.is_compile_function(function)
        ]

    def resolve(self, node: ast.ImportFrom, name: str) -> tuple[str, str | None] | None:
        """The file that ``name`` of a relative import comes from, and its name there; None for the file itself."""
        if node.level != 1:
            return None
        if node.module is None:
            path = f"{name}.py"
            return (path, None) if path in self.top_level_names else None
        path = f"{node.module}.py"
        return (path, name) if name in self.top_level_names.get(path, ()) else None

    def definition(
        self, path: str, name: str, seen: frozenset[tuple[str, str]] = frozenset()
    ) -> Definition | None:
        """The top-level function that ``name`` is in ``path``, through any chain of relative imports."""
        if path not in self.parsed_sources or (path, name) in seen:
            return None
        if name in self.defs[path]:
            return path, self.defs[path][name]
        imported = self.parsed_sources[path].relative_imports.get(name)
        if imported is None or imported[1] is None:
            return None
        return self.definition(*imported, seen | {(path, name)})

    def function(self, path: str, node: ast.expr) -> Definition | None:
        """The function that the expression ``name`` or ``module.name`` names in ``path``."""
        if isinstance(node, ast.Name):
            return self.definition(path, node.id)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            module = self.parsed_sources[path].relative_imports.get(node.value.id)
            if module is not None and module[1] is None:
                return self.definition(module[0], node.attr)
        return None

    def _named_functions(self, path: str, nodes: Iterable[ast.AST]) -> list[Definition]:
        """The functions that ``nodes`` name without calling them, such as one kept in a table."""
        callee_ids = self.parsed_sources[path].callee_ids
        return [
            definition
            for node in nodes
            if isinstance(node, (ast.Name, ast.Attribute))
            and isinstance(node.ctx, ast.Load)
            and id(node) not in callee_ids
            and (definition := self.function(path, node)) is not None
        ]

    def _roots(self) -> list[tuple[str, ast.AST]]:
        """The entry, and what may run without the entry naming it: the functions inside a cached builder, the
        methods of classes, and the functions that a module names at its top level."""
        roots: list[tuple[str, ast.AST]] = [] if self.entry is None else [(self.entry_path, self.entry)]
        for path, builder in self.compile_functions:
            roots += [
                (path, node)
                for node in _own_and_class_nodes(builder)
                if isinstance(node, (*_FUNCTIONS, ast.Lambda))
            ]
            roots += self._named_functions(path, self.parsed_sources[path].walk(builder))
        for path, tree in self.trees.items():
            module_nodes = list(_own_and_class_nodes(tree))
            roots += [
                (path, node)
                for owner in module_nodes
                if isinstance(owner, ast.ClassDef)
                for node in _own_and_class_nodes(owner)
                if isinstance(node, (*_FUNCTIONS, ast.Lambda))
            ]
            roots += self._named_functions(path, module_nodes)
        return roots

    def reach(self) -> list[tuple[str, ast.AST]]:
        """The host functions that a call of the entry can run, each with its file."""
        if self.entry_path not in self.parsed_sources:
            return []
        todo = self._roots()
        reached: list[tuple[str, ast.AST]] = []
        enclosed: set[int] = set()
        while todo:
            path, function = todo.pop()
            source = self.parsed_sources[path]
            if (
                (path, function) in reached
                or source.is_device(function)
                or (path, function) in self.compile_functions
                or id(function) in enclosed
            ):
                continue
            reached.append((path, function))
            for node in source.walk(function):
                if isinstance(node, _FUNCTIONS) and node is not function:
                    enclosed.add(id(node))
                elif (
                    isinstance(node, (ast.Name, ast.Attribute))
                    and isinstance(node.ctx, ast.Load)
                    and (definition := self.function(path, node)) is not None
                ):
                    todo.append(definition)
        return reached


class ParsedSource:
    """One file: what its imports bind, and what a name in it stands for."""

    def __init__(self, kernel_sources: KernelSources, tree: ast.Module) -> None:
        self.imports: dict[str, str] = {}
        self.relative_imports: dict[str, tuple[str, str | None]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.imports[_bound_name(alias)] = alias.name if alias.asname else _bound_name(alias)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for alias in node.names:
                    self.imports[alias.asname or alias.name] = f"{node.module}.{alias.name}"
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if (imported := kernel_sources.resolve(node, alias.name)) is not None:
                        self.relative_imports[alias.asname or alias.name] = imported
        self.callee_ids = {
            id(node.func)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute))
        }

    def qualname(self, node: ast.AST) -> str | None:
        """The dotted name of an expression, its first part replaced by what it was imported from."""
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        return ".".join([self.imports.get(node.id, node.id), *reversed(parts)])

    def _decorator(self, function: ast.AST) -> str | None:
        if not isinstance(function, _FUNCTIONS) or len(function.decorator_list) != 1:
            return None
        (decorator,) = function.decorator_list
        return self.qualname(decorator.func if isinstance(decorator, ast.Call) else decorator)

    def is_device(self, function: ast.AST) -> bool:
        return self._decorator(function) in _DEVICE_DECORATORS

    def is_compile_function(self, function: ast.AST) -> bool:
        return self._decorator(function) in _CACHE_DECORATORS

    def walk(self, function: ast.AST) -> Iterator[ast.AST]:
        """Every node of ``function`` but the bodies of the kernels defined in it."""
        todo = [function]
        while todo:
            node = todo.pop()
            yield node
            body = node.body if self.is_device(node) else ()
            todo += [child for child in ast.iter_child_nodes(node) if child not in body]
