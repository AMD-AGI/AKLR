"""A framework's own kernels carried into one AKLR kernel file: the starting kernel of a new op.

`bundle` copies the definitions a `run` entry reaches (functions, classes, constants, kernels), across the
framework's modules, into one module: imports of the framework become the definitions themselves, imports of
anything else (torch, triton, the standard library) stay, a framework module that re-exports a package
(`from vllm.triton_utils import triton`) gives the package's own import. What the copy changes is listed, so the
file says where it came from and what was done to it (whole_layer.md: carry, do not rewrite).

AKLR's kernel rules (docs/ops_tutorial.md, step 3) forbid state kept between calls. Two kinds are taken out:

- a global set lazily (`global K; if K is None: K = build()`): set once at import instead;
- a function that keeps a tensor it allocated in a module-level container (vLLM's split-K counters, one zeroed
  buffer a stream): it allocates the tensor each call instead, scratch as the rules want it (a fill launch more
  where the allocation zeroes it).

Any other state (a module container written elsewhere, a `global` of another shape, a `nonlocal`) is left as it is
and reported: the audit rejects it, and the report says where it is, never silently; so is a definition that reads
a name the audit rejects wherever it is read (`print`, `open`: SA3).

Another package whose source is held with the framework's (`Source(..., extra=...)`, a kernel library) is carried
the same way: its definitions copied, its state taken out. A module of it used whole (`arch_info.get_arch()`) stays
an import of that package, which the kernel then requires; a definition that reads `__file__` (a path beside the
file it was carried from) is reported.
"""

from __future__ import annotations

import ast
import builtins
import copy
from dataclasses import dataclass

from .entry import Source, _kernel_kind, _walk_imports

_BUILTINS = set(dir(builtins))
_MUTATORS = {
    "append",
    "extend",
    "insert",
    "update",
    "setdefault",
    "pop",
    "clear",
    "add",
    "remove",
    "popitem",
    "discard",
    "__setitem__",
}
_CONTAINERS = {
    "dict",
    "set",
    "list",
    "defaultdict",
    "OrderedDict",
    "WeakKeyDictionary",
    "WeakValueDictionary",
}
_ALLOCATORS = {"empty", "zeros", "ones", "full", "empty_like", "zeros_like", "empty_strided"}
_SIDE_EFFECTS = {"logger", "logging", "print", "os", "envs"}
_LOGGER_FACTORIES = {"init_logger"}  # a framework's `logger = init_logger(__name__)`, in its `logger` module
# names AKLR's audit rejects wherever a kernel's source reads them, device functions included (SA3)
_REJECTED = {"input", "open", "print", "breakpoint", "exit", "quit"}


@dataclass
class Item:
    module: str
    name: str
    node: ast.stmt
    order: tuple  # (module rank, line)
    text: str = ""  # the source as written, when the copy changed nothing


@dataclass
class Carried:
    text: str
    modules: list[str]  # the framework modules copied from, first needed first
    changes: list[str]  # what the copy changed: rewrites, state taken out
    unresolved: list[str]  # state left in: the audit rejects it
    notes: list[str]
    copied: list[str] = None  # the modules definitions were copied from, first needed first


class Bundle:
    def __init__(self, source: Source):
        self.source = source
        self.items: dict[tuple[str, str], Item] = {}
        self.local: dict[tuple[str, str], str] = {}  # (module, name) -> its name in the bundle
        self.taken: dict[str, tuple[str, str]] = {}  # bundle name -> (module, name)
        self.imports: list[str] = []
        self.module_rank: dict[str, int] = {}
        self.changes: list[str] = []
        self.unresolved: list[str] = []
        self.notes: list[str] = []
        self._resolving: set[tuple[str, str]] = set()
        self._lazy: dict[
            tuple[str, str], tuple[ast.If, ast.expr]
        ] = {}  # globals set on first call -> the call

    # -- names
    def _claim(self, module: str, name: str) -> str:
        if (module, name) in self.local:
            return self.local[(module, name)]
        local = name
        if local in self.taken and self.taken[local] != (module, name):
            local = f"{name}_{module.rsplit('.', 1)[-1]}"
        self.local[(module, name)] = local
        self.taken[local] = (module, name)
        return local

    def _external(self, line: str, name: str) -> str:
        if line not in self.imports:
            self.imports.append(line)
        self.taken.setdefault(name, ("", name))
        return name

    def need(self, module: str, name: str) -> str | None:
        """The bundle's name for `name` of `module`, copying its definition (and what it needs) on first use."""
        if (module, name) in self.local:
            return self.local[(module, name)]
        if (module, name) in self._resolving:  # imports that lead back to themselves
            return None
        self._resolving.add((module, name))
        try:
            return self._need(module, name)
        finally:
            self._resolving.discard((module, name))

    def _need(self, module: str, name: str) -> str | None:
        found = self.source.module_tree(module)
        if not found:
            return None
        path, tree = found
        if module.rsplit(".", 1)[-1] == "logger" and name in _LOGGER_FACTORIES:
            # the framework's logger factory: the standard library's, as its own wraps it (vLLM's patched logger
            # reaches the parallel state and from it the whole config: 130K lines carried for one log line)
            self.changes.append(
                f"{module}.{name}: the standard library's logging.getLogger (the framework's *_once methods are "
                "not on it)"
            )
            return self._external(f"from logging import getLogger as {name}", name)
        self.module_rank.setdefault(module, len(self.module_rank))
        # an import of it first: a framework module that re-exports a package gives that package's import
        for node in _walk_imports(tree.body):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                if bound != name:
                    continue
                if isinstance(node, ast.Import):
                    if self.source.is_framework(alias.name):
                        self.notes.append(f"{module}: `import {alias.name}` used whole: not carried")
                        return None
                    line = f"import {alias.name}" + (f" as {alias.asname}" if alias.asname else "")
                    return self._external(line, name)
                origin = self.source.imported(module, [node], name)
                if origin is None:
                    continue
                base, original = origin
                if not self.source.known(base):
                    line = f"from {node.module} import {alias.name}" + (
                        f" as {alias.asname}" if alias.asname else ""
                    )
                    return self._external(line, name)
                if not original:
                    if not self.source.is_framework(base):  # another package's module: imported, as it is
                        parent, _, last = base.rpartition(".")
                        line = f"from {parent} import {last}" + (f" as {name}" if name != last else "")
                        self.notes.append(
                            f"{module}: {base} used whole as {name}: imported from {base.split('.', 1)[0]}"
                        )
                        return self._external(line, name)
                    self.notes.append(f"{module}: module {base} used whole as {name}: not carried")
                    return None
                local = self.need(base, original)
                if local is not None:
                    self.local[(module, name)] = local
                elif not self.source.is_framework(base):  # not found to copy (a star import): imported
                    self.notes.append(f"{module}: {base}.{original} not found to carry: imported")
                    line = f"from {base} import {original}" + (f" as {name}" if name != original else "")
                    return self._external(line, name)
                return local
        nodes = [n for n in tree.body if _binds(n, name)]
        if not nodes:
            return None
        local = self._claim(module, name)
        for node in nodes:
            if (
                isinstance(node, _COMPOUND) or (isinstance(node, ast.Assign) and len(_assigned(node)) > 1)
            ) and any(i.module == module and i.order[1] == node.lineno for i in self.items.values()):
                continue  # a block or an assignment binding several names (`try: ...`, `A, B = ...`): copied once
            self._copy(module, name, node)
        return local

    # -- copying
    def _copy(self, module: str, name: str, node: ast.stmt) -> None:
        original = node
        node = copy.deepcopy(node)
        removed: list[ast.stmt] = []  # statements taken out (their lines go from the source as written)
        replaced = [False]  # a part rewritten: the statement is printed from its tree
        imported: set[str] = set()  # names the function's own imports bind, carried at module level
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node = self._stateless(module, node, removed, replaced)
            node = self._local_imports(module, node, removed, replaced, imported)
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and (module, name) in self._lazy:
            node.value = copy.deepcopy(self._lazy[(module, name)][1])
            replaced[0] = True
        key = f"{module}:{name}:{getattr(node, 'lineno', 0)}"
        item = Item(module, name, node, (self.module_rank[module], getattr(node, "lineno", 0)))
        self.items[key] = item
        renames = {}
        scope = self.source.module_tree(module)[1].body
        wholes = {  # framework modules imported whole and read as `m.name`: their names carried below, not `m`
            base
            for base, _ in _module_attributes(node)
            if (o := self.source.imported(module, scope, base))
            and self.source.is_framework(o[0])
            and not o[1]
        }
        for free in sorted(_free_names(node) - imported - wholes):
            if free in _REJECTED and free not in _module_names(self.source, module):
                self.unresolved.append(f"{module}.{name} reads `{free}`, a name AKLR's audit rejects (SA3)")
                continue
            if free in _BUILTINS and free not in _module_names(self.source, module):
                continue
            if self.taken.get(free, (None,))[0] == "":  # a package's import the bundle has
                continue
            local = self.need(module, free)
            if local is None:
                if free == "__file__":
                    self.unresolved.append(
                        f"{module}.{name} reads `__file__`: a path beside the file it was carried from"
                    )
                elif free in _SIDE_EFFECTS:
                    self.unresolved.append(
                        f"{module}.{name} reads `{free}` (a side effect or the environment)"
                    )
                elif free not in _BUILTINS:
                    self.notes.append(f"{module}.{name}: `{free}` is not carried (no definition found)")
                continue
            if local != free:
                renames[free] = local
        for base, attr in _module_attributes(node):  # m.name where m is a framework module imported whole
            origin = self.source.imported(module, scope, base)
            if origin and self.source.is_framework(origin[0]) and not origin[1]:
                local = self.need(origin[0], attr)
                if local is not None:
                    renames[f"{base}.{attr}"] = local
        own = self.local[(module, name)]
        if own != name:
            renames[name] = own
        if renames:
            item.node = _Rename(renames).visit(item.node)
            if isinstance(item.node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                item.node.name = own
            return
        if replaced[0]:
            return
        text = _segment(self.source.text(self.source.path_of(module)), original, removed)
        try:
            ast.parse(text)
        except SyntaxError:
            return
        item.text = text

    def _local_imports(
        self, module: str, function: ast.FunctionDef, removed: list, replaced: list, imported: set
    ) -> ast.FunctionDef:
        """A function's own imports of the framework: the names they bind carried at module level instead."""
        renames = {}

        class Drop(ast.NodeTransformer):
            def visit_ImportFrom(node_self, node):
                base = node.module or ""
                first = node.names[0]
                resolved = self.source.imported(module, [node], first.asname or first.name)
                if not self.source.known(resolved[0] if resolved else base) and not node.level:
                    for alias in node.names:
                        self._external(
                            f"from {base} import {alias.name}"
                            + (f" as {alias.asname}" if alias.asname else ""),
                            alias.asname or alias.name,
                        )
                    removed.append(node)
                    return None
                origin_module = self.source.imported(
                    module, [node], node.names[0].asname or node.names[0].name
                )
                kept = []
                for alias in node.names:
                    bound = alias.asname or alias.name
                    origin = self.source.imported(module, [node], bound)
                    local = self.need(origin[0], origin[1]) if origin and origin[1] else None
                    if local is not None:
                        imported.add(local)
                    if local is None:
                        kept.append(alias)
                        self.notes.append(
                            f"{module}.{function.name}: local import of {bound} from {origin_module} kept"
                        )
                    elif local != bound:
                        renames[bound] = local
                if kept:
                    replaced[0] = replaced[0] or len(kept) != len(node.names)
                    node.names = kept
                    return node
                removed.append(node)
                return None

            def visit_Import(node_self, node):
                for alias in node.names:
                    if not self.source.is_framework(alias.name):
                        self._external(
                            f"import {alias.name}" + (f" as {alias.asname}" if alias.asname else ""),
                            alias.asname or alias.name.split(".", 1)[0],
                        )
                if all(not self.source.is_framework(a.name) for a in node.names):
                    removed.append(node)
                    return None
                return node

        function = Drop().visit(function)
        _fill_empty_blocks(function)
        if renames:
            replaced[0] = True
            return _Rename(renames).visit(function)
        return function

    def _stateless(
        self, module: str, function: ast.FunctionDef, removed: list, replaced: list
    ) -> ast.FunctionDef:
        """The function without the state AKLR's kernels may not keep, where the kind is known (see the head)."""
        tree = self.source.module_tree(module)[1]
        globals_ = [n for n in ast.walk(function) if isinstance(n, (ast.Global, ast.Nonlocal))]
        for statement in globals_:
            for name in statement.names:
                lazy = _lazy_set(function, name)
                if isinstance(statement, ast.Global) and lazy is not None:
                    self._lazy[(module, name)] = lazy
                    removed.extend([statement, lazy[0]])
                    function = _Remove({id(statement), id(lazy[0])}).visit(function)
                    _fill_empty_blocks(function)
                    self.changes.append(
                        f"{module}.{function.name}: the global {name} it set on first call is set once at import "
                        f"({name} = {ast.unparse(lazy[1])})"
                    )
                else:
                    self.unresolved.append(
                        f"{module}.{function.name}: `{ast.unparse(statement)}`: state kept between calls"
                    )
        containers = _containers(tree)
        for name in sorted(_mutated(function) & containers):
            fresh = _cached_allocation(function, name)
            if fresh is not None:
                doc = (ast.get_docstring(function) or "").split("\n\n", 1)[0].replace("\n", " ")
                doc += f"{' ' if doc else ''}Carried: allocated every call, not kept in {name} (AKLR's kernels keep no state)."
                function.body = [ast.Expr(ast.Constant(doc)), ast.Return(fresh)]
                replaced[0] = True
                self.changes.append(
                    f"{module}.{function.name}: kept the tensor it allocates in {name} for later calls; now "
                    f"allocates it every call ({ast.unparse(fresh)}): scratch, as AKLR's kernel rules want it"
                )
            else:
                self.unresolved.append(
                    f"{module}.{function.name}: writes the module's {name}: state kept between calls"
                )
        return function

    # -- the module
    def text(self, header: str, entry: str) -> str:
        """The bundle as source: `header` (comments and the docstring), imports, definitions in an order where
        each one's import-time reads are defined above it, then `entry`."""
        pending = sorted(self.items.values(), key=lambda i: i.order)
        placed: list[Item] = []
        while pending:
            provided = {_name_of(i, self) for i in pending}
            pick = 0
            for i, item in enumerate(pending):
                if not ((_import_time_names(item.node) - {_name_of(item, self)}) & provided):
                    pick = i
                    break
            placed.append(pending.pop(pick))
        body = "\n\n\n".join(item.text or ast.unparse(item.node) for item in placed)
        imports = "\n".join(sorted(self.imports, key=lambda line: (not line.startswith("import"), line)))
        return f"{header}\n{imports}\n\n\n{body}\n\n\n{entry}\n"


def bundle(source: Source, wanted: list[tuple[str, str]], entry: str, header: str) -> Carried:
    """The module that holds `entry` (a `run` function's source) and the definitions it reads: `wanted` lists
    each name `entry` reads as (the module it is read from, its name there)."""
    b = Bundle(source)
    renames = {}
    for module, name in wanted:
        local = b.need(module, name)
        if local is None:
            b.notes.append(f"{module}.{name}: not found to carry")
        elif local != name:
            renames[name] = local
    if renames:
        entry = ast.unparse(_Rename(renames).visit(ast.parse(entry)))
    copied = sorted({i.module for i in b.items.values()}, key=lambda m: b.module_rank[m])
    return Carried(b.text(header, entry), list(b.module_rank), b.changes, b.unresolved, b.notes, copied)


# -- helpers
def _segment(text: str, node: ast.stmt, removed: list[ast.stmt] = ()) -> str:
    """The statement's source as written, but for the lines of `removed`: its decorators and the comment lines
    right above it included."""
    lines = text.splitlines()
    start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))]) - 1
    while start > 0 and lines[start - 1].lstrip().startswith("#"):
        start -= 1
    gone = {i for r in removed for i in range(r.lineno - 1, r.end_lineno)}
    return "\n".join(line for i, line in enumerate(lines[start : node.end_lineno], start) if i not in gone)


def _name_of(item: Item, b: Bundle) -> str:
    return b.local.get((item.module, item.name), item.name)


_COMPOUND = (ast.Try,)  # a module's `try: <import> ... except ImportError: <fallback>` probe


def _binds(node: ast.stmt, name: str) -> bool:
    if isinstance(node, _COMPOUND):  # a name a module sets in a probe: `try: import x ... except: X = None`
        return any(_binds(s, name) for s in _block_statements(node))
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name == name
    if isinstance(node, ast.Assign):  # `X = ...`, and `A, X = ...` binding several at once
        return name in _assigned(node)
    if isinstance(node, ast.AnnAssign):
        return isinstance(node.target, ast.Name) and node.target.id == name
    return False


def _module_names(source: Source, module: str) -> set[str]:
    tree = source.module_tree(module)
    names = set()
    for node in tree[1].body if tree else ():
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            names |= {
                t.id
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
                if isinstance(t, ast.Name)
            }
            if isinstance(node, ast.Assign):
                names |= _assigned(node)
    return names


def _assigned(node: ast.Assign) -> set[str]:
    """The names an assignment binds, a tuple's or a list's elements among them."""
    return {
        n.id
        for t in node.targets
        for n in ast.walk(t)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


def _bound_in(function: ast.AST) -> set[str]:
    """Names a function (or class, or comprehension) binds for itself: parameters, assignments, nested defs,
    loop and with targets, imports; not those it declares global."""
    bound = set()
    for node in ast.walk(function):
        if isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not function:
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound |= {a.asname or a.name.split(".", 1)[0] for a in node.names}
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    declared = {n for g in ast.walk(function) if isinstance(g, ast.Global) for n in g.names}
    return bound - declared


def _block_statements(node: ast.stmt) -> list[ast.stmt]:
    """A compound statement's statements, its nested blocks' too."""
    out = []
    for block in (getattr(node, "body", []), getattr(node, "orelse", []), getattr(node, "finalbody", [])):
        for s in block:
            out.extend(_block_statements(s) if isinstance(s, _COMPOUND) else [s])
    for handler in getattr(node, "handlers", []):
        for s in handler.body:
            out.extend(_block_statements(s) if isinstance(s, _COMPOUND) else [s])
    return out


def _free_names(node: ast.stmt) -> set[str]:
    loads = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    if isinstance(node, _COMPOUND):
        return loads - _bound_in(node)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        declared = {n for g in ast.walk(node) if isinstance(g, ast.Global) for n in g.names}
        return (loads - _bound_in(node)) | declared
    return loads


def _import_time_names(node: ast.stmt) -> set[str]:
    """What evaluating the statement at import reads: a def's decorators and defaults, a class's bases and body, an
    assignment's value."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        parts = [*node.decorator_list, *node.args.defaults, *(d for d in node.args.kw_defaults if d)]
        parts += [a.annotation for a in (*node.args.args, *node.args.kwonlyargs) if a.annotation]
        parts += [node.returns] if node.returns else []
    elif isinstance(node, ast.ClassDef):
        parts = [
            *node.decorator_list,
            *node.bases,
            *(s for s in node.body if not isinstance(s, ast.FunctionDef)),
        ]
    else:
        parts = [node]
    return {
        n.id for p in parts for n in ast.walk(p) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def _module_attributes(node: ast.AST) -> set[tuple[str, str]]:
    return {
        (n.value.id, n.attr)
        for n in ast.walk(node)
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def _strip_annotations(function: ast.AST) -> None:
    for node in ast.walk(function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not _kernel_kind(node):
            node.returns = None
            for a in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
                node.args.vararg,
                node.args.kwarg,
            ):
                if a is not None:
                    a.annotation = None


def _fill_empty_blocks(node: ast.AST) -> None:
    for child in ast.walk(node):
        for name in ("body", "orelse", "finalbody"):
            block = getattr(child, name, None)
            if isinstance(block, list) and name == "body" and not block:
                block.append(ast.Pass())


def _lazy_set(function: ast.FunctionDef, name: str) -> tuple[ast.If, ast.expr] | None:
    """`if <name> is None: <name> = <call>` in the function: the If and the call."""
    for node in ast.walk(function):
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == name
            and isinstance(node.test.ops[0], ast.Is)
            and isinstance(node.test.comparators[0], ast.Constant)
            and node.test.comparators[0].value is None
            and len(node.body) == 1
            and isinstance(node.body[0], ast.Assign)
            and isinstance(node.body[0].value, ast.Call)
            and not node.orelse
        ):
            return node, node.body[0].value
    return None


def _containers(tree: ast.Module) -> set[str]:
    found = set()
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            value = node.value
            mutable = isinstance(value, (ast.Dict, ast.Set, ast.List)) or (
                isinstance(value, ast.Call)
                and getattr(value.func, "id", getattr(value.func, "attr", "")) in _CONTAINERS
            )
            if mutable:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                found |= {t.id for t in targets if isinstance(t, ast.Name)}
    return found


def _mutated(function: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if isinstance(node.value, ast.Name):
                names.add(node.value.id)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _MUTATORS
        ):
            if isinstance(node.func.value, ast.Name):
                names.add(node.func.value.id)
    return names


def _cached_allocation(function: ast.FunctionDef, container: str) -> ast.expr | None:
    """The allocation a function stores in `container` (`v = torch.zeros(...)`, then `container[key] = v`), when
    it reads only the function's parameters and module names: what the function returns instead."""
    params = {a.arg for a in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs)}
    allocations = {}
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            func = node.value.func
            if isinstance(func, ast.Attribute) and func.attr in _ALLOCATORS:
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        allocations[t.id] = node.value
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Subscript) and getattr(t.value, "id", None) == container
                for t in node.targets
            )
            and isinstance(node.value, ast.Name)
            and node.value.id in allocations
        ):
            fresh = allocations[node.value.id]
            assigned = {
                n.id for n in ast.walk(function) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
            }
            reads = {n.id for n in ast.walk(fresh) if isinstance(n, ast.Name)}
            if reads & (assigned - params):
                return None
            return copy.deepcopy(fresh)
    return None


class _Rename(ast.NodeTransformer):
    def __init__(self, renames: dict[str, str]):
        self.renames = renames

    def visit_Name(self, node):
        if node.id in self.renames:
            node.id = self.renames[node.id]
        return node

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and f"{node.value.id}.{node.attr}" in self.renames:
            return ast.copy_location(ast.Name(self.renames[f"{node.value.id}.{node.attr}"], node.ctx), node)
        self.generic_visit(node)
        return node


class _Remove(ast.NodeTransformer):
    def __init__(self, ids: set[int]):
        self.ids = ids

    def generic_visit(self, node):
        for name in ("body", "orelse", "finalbody"):
            block = getattr(node, name, None)
            if isinstance(block, list):
                setattr(node, name, [s for s in block if id(s) not in self.ids])
        return super().generic_visit(node)
