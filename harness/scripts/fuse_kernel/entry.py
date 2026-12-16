"""Where a kernel enters from the framework's Python, read from its source tree with `ast` (nothing is imported).

From a kernel's name in a trace (`_gemm_tiled_kernel`) to what a route needs:

- the kernel's definition: a Triton `@triton.jit` / Gluon `@gluon.jit` def, a FlyDSL `@flyc.kernel` def (launched
  under its name with `_<n>` after it, or under the decorator's `name=`), nested in a factory function too;
- its launcher: the function that launches it (`kernel[grid](...)`, `kernel(...).launch(...)`), through the names a
  factory's kernel is kept under (`_KERNEL = _factory()`, a lazily set global);
- the entry: up the callers of the launcher to a function the framework runs eagerly, the impl of an opaque custom op
  (`direct_register_custom_op(op_name=..., op_func=impl)`, `@torch.library.custom_op`): that impl is the route's
  caller and the function it calls on the way down is the callee a route replaces;
- the prologue: the calls the caller makes before the callee whose results the callee takes and which launch kernels
  themselves (a quantizer before a GEMM), each followed down to the function that launches its kernel;
- the statements of the caller the stretch needs (its backward slice: shapes, the config the launcher takes) and the
  branch it sits on, for the baseline and the starting kernel.

What cannot be read statically is said, not guessed: a kernel no Python launches (a HIP kernel behind a torch op), a
kernel launched under a name computed at run time, more than one caller with nothing in the trace to choose.

A kernel of another package the framework calls (a library's Triton or Gluon kernel) is followed in that package's
source, given with the framework's (`Source(..., extra={package: root})`): up its callers there to the framework
function that calls into the package, whose call is the entry (the caller a route names, the library function the
callee, looked up as the caller looks it up). A kernel the library routes through its own plugin interface (a
`route(op=...)` of its `plugin` module) is a provider's op, not a route's, and is said so; a kernel defined nowhere
the source holds names the framework's imports that may lead to it, and the package's source to give.
"""

from __future__ import annotations

import ast
import builtins
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

_BUILTINS = set(dir(builtins))
_LAUNCH_ATTRS = {"run", "launch", "warmup"}
_ALLOCATORS = {
    "empty",
    "zeros",
    "ones",
    "full",
    "empty_like",
    "zeros_like",
    "new_empty",
    "new_zeros",
    "empty_strided",
}


_FOREIGN_DEPTH = 8  # callers followed up another package's own functions, besides the framework's `depth`
_COMMON = ("torch", "triton", "typing", "collections", "functools", "dataclasses", "numpy", "__future__")
_LICENCES = (("MIT License", "MIT"), ("Apache License", "Apache-2.0"), ("BSD", "BSD"))


class EntryError(ValueError):
    pass


def _package_root(directory: Path, package: str) -> Path | None:
    """The directory holding `package`, from it or from the package's own directory."""
    if directory.name == package and (directory / "__init__.py").is_file():
        directory = directory.parent
    return directory if (directory / package / "__init__.py").is_file() else None


def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        return ""


@dataclass(eq=False)
class Def:
    """A function (or class) in the source tree: `qualname` is `outer.inner` for a nested one."""

    module: str
    qualname: str
    path: Path
    node: ast.AST
    parents: tuple = ()  # enclosing function nodes, outermost first

    @property
    def name(self) -> str:
        return self.qualname.rsplit(".", 1)[-1]

    @property
    def dotted(self) -> str:
        return f"{self.module}.{self.qualname}"

    def __repr__(self) -> str:
        return f"<{self.dotted}>"


@dataclass
class Kernel:
    label: str  # the name the trace shows
    kind: str  # triton, gluon, flydsl
    definition: Def


@dataclass
class Hop:
    """A call on the way down: `caller` calls `callee` at `call`, on the branch `conditions` say."""

    caller: Def
    callee: Def
    call: ast.Call
    conditions: list[str] = field(default_factory=list)


@dataclass
class Entry:
    caller: Def  # the opaque op's impl (or the eager function) a route names as its caller
    op: str  # the opaque op's name, or "" for an eager function
    callee: Def  # what the caller calls on the way to the kernel: the route's target
    binding: str  # the dotted name the caller looks the callee up by
    call: ast.Call  # the caller's call of it
    down: list[Hop]  # from the callee to the launcher
    kernel: Kernel
    package: str = ""  # the other package the callee is of, where the framework calls into one
    provider: str = ""  # the op that package's plugin interface routes the call as, if any


@dataclass
class Prologue:
    statement: ast.stmt  # `x_q, x_scale = quantize(x)` in the caller
    function: Def  # what the caller calls (quantize)
    binding: str  # the name it is looked up by in the caller's module
    results: list[str]  # the names it assigns
    kernels: list[
        tuple[str, list[Hop]]
    ]  # each kernel it launches, by label, with the hops down to its launcher


class Source:
    """A framework's source tree: `root` holds its top package (or is the package itself). `extra` maps other
    packages the framework calls (a kernel library) to their source trees, each held the same way: their
    definitions are followed and carried like the framework's, their calls are never a route's caller."""

    def __init__(self, root: Path, package: str, extra: dict[str, Path] | None = None):
        given = Path(root)
        root = _package_root(given, package)
        if root is None:
            raise EntryError(f"no package {package} under {given}")
        self.root, self.package = root, package
        self.roots: dict[str, Path] = {package: root}
        for name, directory in (extra or {}).items():
            found = _package_root(Path(directory), name)
            if found is None or name == package:
                raise EntryError(
                    f"--source-extra {name}={directory}: no package {name} there (the directory holding it, or it)"
                )
            self.roots[name] = found
        self._text: dict[Path, str] = {}
        self._tree: dict[Path, ast.Module] = {}
        self._files: list[Path] | None = None

    @property
    def extra(self) -> list[str]:
        """The other packages whose source is held."""
        return [p for p in self.roots if p != self.package]

    # -- files and modules
    def files(self) -> list[Path]:
        if self._files is None:
            self._files = [
                p for name, root in self.roots.items() for p in sorted((root / name).rglob("*.py"))
            ]
        return self._files

    def text(self, path: Path) -> str:
        if path not in self._text:
            try:
                self._text[path] = path.read_text(errors="replace")
            except OSError:
                self._text[path] = ""
        return self._text[path]

    def tree(self, path: Path) -> ast.Module:
        if path not in self._tree:
            try:
                self._tree[path] = ast.parse(self.text(path))
            except SyntaxError:
                self._tree[path] = ast.Module(body=[], type_ignores=[])
        return self._tree[path]

    def grep(self, word: str) -> list[Path]:
        return [p for p in self.files() if word in self.text(p)]

    def module_of(self, path: Path) -> str:
        for name, root in self.roots.items():
            if root / name in path.parents or path == root / name:
                parts = list(path.relative_to(root).with_suffix("").parts)
                if parts[-1] == "__init__":
                    parts.pop()
                return ".".join(parts)
        raise EntryError(f"{path} is in no package of the source")

    def path_of(self, module: str) -> Path | None:
        root = self.roots.get(module.split(".", 1)[0])
        if root is None:
            return None
        base = root.joinpath(*module.split("."))
        for path in (base.with_suffix(".py"), base / "__init__.py"):
            if path.is_file():
                return path
        return None

    def is_framework(self, module: str) -> bool:
        return module.split(".", 1)[0] == self.package

    def known(self, module: str) -> bool:
        """Whether the module is of a package whose source is held: the framework's or an extra one."""
        return module.split(".", 1)[0] in self.roots

    def version(self, package: str = "") -> str | None:
        """The release the tree is: its `_version.py` (a built package), else its git tag (another package's:
        the nearest, as `git describe` gives it)."""
        package = package or self.package
        root = self.roots[package]
        version_file = root / package / "_version.py"
        if version_file.is_file():
            m = re.search(r"^(?:__version__ = )?version = ['\"]([^'\"]+)", self.text(version_file), re.M)
            if m:
                return m[1].split("+", 1)[0]
        exact = ["--exact-match"] if package == self.package else []
        return _git(root, "describe", "--tags", *exact).removeprefix("v") or None

    def commit(self, package: str = "") -> str | None:
        package = package or self.package
        root = self.roots[package]
        version_file = root / package / "_version.py"
        if version_file.is_file():
            m = re.search(r"commit_id = ['\"]([0-9a-fg]+)", self.text(version_file))
            if m:
                return m[1].removeprefix("g")
        return _git(root, "rev-parse", "HEAD") or None

    def origin(self, package: str) -> dict:
        """Where a package's tree comes from, for a carried file's head: its release, commit, repository (an
        https remote) and licence (the tree's LICENSE file, as an SPDX name where it is one AKLR knows)."""
        root = self.roots[package]
        url = _git(root, "remote", "get-url", "origin")
        licence = ""
        for name in ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING"):
            path = root / name
            if path.is_file():
                head = self.text(path)[:2000]
                licence = next((spdx for words, spdx in _LICENCES if words in head), "")
                break
        return {
            "package": package,
            "version": self.version(package) or "",
            "commit": self.commit(package) or "",
            "repository": url.removesuffix(".git") if url.startswith("https://") else "",
            "license": licence,
        }

    # -- names in a module's scope
    def module_tree(self, module: str) -> tuple[Path, ast.Module] | None:
        path = self.path_of(module)
        return (path, self.tree(path)) if path else None

    def definition(self, module: str, name: str) -> Def | None:
        found = self.module_tree(module)
        if not found:
            return None
        path, tree = found
        # the last definition of the name is the one the module holds: `@overload` stubs come before it
        last = None
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                last = node
        return Def(module, name, path, last) if last is not None else None

    def imported(self, module: str, scope: list[ast.stmt], name: str) -> tuple[str, str] | None:
        """(module, name) that `name` is imported from in `scope` (a module's or a function's statements), relative
        imports resolved; a module imported whole is (that module, "")."""
        for node in _walk_imports(scope):
            if isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parent = module.split(".")
                    is_package = (self.path_of(module) or Path()).name == "__init__.py"
                    parent = parent[: len(parent) - node.level + (1 if is_package else 0)]
                    base = ".".join([*parent, base] if base else parent)
                elif not self.known(base) and self.known(module):
                    # a module beside this one, imported by a path its package puts on sys.path
                    sibling = f"{module.rpartition('.')[0]}.{base}"
                    if self.path_of(sibling) is not None:
                        base = sibling
                for alias in node.names:
                    if (alias.asname or alias.name) == name:
                        if self.path_of(f"{base}.{alias.name}") and not self.definition(base, alias.name):
                            return f"{base}.{alias.name}", ""
                        return base, alias.name
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname == name:
                        return alias.name, ""
                    if alias.asname is None and alias.name.split(".", 1)[0] == name:
                        return name, ""
        return None

    def resolve(
        self, module: str, name: str, scope: list[ast.stmt] | None = None, depth: int = 0
    ) -> Def | None:
        """The framework definition `name` stands for in `module` (or in a function's `scope` first)."""
        if depth > 8:
            return None
        if scope is not None:
            origin = self.imported(module, scope, name)
            if origin and self.known(origin[0]):
                return self.resolve(origin[0], origin[1], depth=depth + 1) if origin[1] else None
        found = self.definition(module, name)
        if found:
            return found
        tree = self.module_tree(module)
        if not tree:
            return None
        origin = self.imported(module, tree[1].body, name)
        if origin and self.known(origin[0]) and origin[1]:
            return self.resolve(origin[0], origin[1], depth=depth + 1)
        for node in _walk_imports(
            tree[1].body
        ):  # `from .ops.gemm_op_a8w8 import *` (aiter's package exports)
            if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
                base = node.module or ""
                if node.level:
                    parent = module.split(".")
                    is_package = tree[0].name == "__init__.py"
                    parent = parent[: len(parent) - node.level + (1 if is_package else 0)]
                    base = ".".join([*parent, base] if base else parent)
                if self.known(base) and (found := self.resolve(base, name, depth=depth + 1)) is not None:
                    return found
        return None

    def resolve_call(self, owner: Def, func: ast.expr) -> tuple[Def | None, str]:
        """The definition a call's function names inside `owner`, and the dotted name it is looked up by: a name
        the function imports itself is looked up in the module it imports it from, at every call."""
        scope = owner.node.body if isinstance(owner.node, (ast.FunctionDef, ast.AsyncFunctionDef)) else []
        if isinstance(func, ast.Name):
            local = _local_defs(owner).get(func.id)
            if local is not None:
                return local, f"{owner.dotted}.{func.id}"
            found = self.resolve(owner.module, func.id, scope)
            origin = self.imported(owner.module, scope, func.id) if scope else None
            if origin and origin[1] and self.known(origin[0]):
                return found, f"{origin[0]}.{origin[1]}"
            return found, f"{owner.module}.{func.id}"
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            tree = self.module_tree(owner.module)
            origin = self.imported(owner.module, [*scope, *(tree[1].body if tree else [])], func.value.id)
            if origin is None and self.definition(owner.module, func.value.id) is not None:
                origin = (owner.module, func.value.id)  # a class of the owner's own module
            if origin and self.known(origin[0]):
                holder = self.definition(*origin) if origin[1] else None
                if holder is not None and isinstance(holder.node, ast.ClassDef):  # Class.method(...)
                    method = next(
                        (
                            n
                            for n in holder.node.body
                            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func.attr
                        ),
                        None,
                    )
                    if method is None:
                        return None, ""
                    qualname = f"{holder.qualname}.{func.attr}"
                    return Def(holder.module, qualname, holder.path, method), f"{holder.dotted}.{func.attr}"
                module = f"{origin[0]}.{origin[1]}" if origin[1] else origin[0]
                return self.resolve(module, func.attr), f"{module}.{func.attr}"
        return None, ""

    # -- kernels
    def kernels(self, label: str) -> list[Kernel]:
        """Definitions of the kernel a trace names `label`."""
        bases = {label, re.sub(r"_\d+$", "", label)}
        found, prefixed = [], []
        for path in self.files():
            text = self.text(path)
            named_kernels = ".kernel(name=" in text  # FlyDSL launches under the decorator's name
            if (
                not any(f"def {b}(" in text for b in bases)
                and f'name="{label}' not in text
                and not named_kernels
                and "repr=" not in text
            ):
                continue
            module = self.module_of(path)
            tree = self.tree(path)
            for node, parents, qual in _functions(tree):
                kind = _kernel_kind(node)
                if not kind:
                    continue
                named = _decorator_name(node, parents[-1] if parents else None)
                # a Triton or Gluon `jit(repr=...)` names its launches `<base>_<KEY>_<value>...`
                base = _repr_name(node, tree) if not named else None
                definition = Def(module, qual, path, node, tuple(parents))
                if (node.name in bases and not named and not base) or (
                    named and len(named) >= 4 and label.startswith(named)
                ):
                    found.append(Kernel(label, kind, definition))
                elif base and len(base) >= 4 and (label == base or label.startswith(base + "_")):
                    prefixed.append((len(base), Kernel(label, kind, definition)))
        if prefixed:  # the longest base the label starts with: `_attn_fp8_...` is not `_attn`'s
            longest = max(n for n, _ in prefixed)
            found += [k for n, k in prefixed if n == longest]
        return found

    def aliases(self, kernel: Def) -> set[str]:
        """The names in the kernel's module a launch can call it by: its own (a module-level def), or those a
        factory's result is kept under (a nested def its enclosing function returns)."""
        if not kernel.parents:
            return {kernel.name}
        factory = kernel.parents[0]
        names = {kernel.name}  # a launch in the builder itself (a FlyDSL jit beside its kernel)
        tree = self.tree(kernel.path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and _calls_name(node.value, factory.name):
                names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        return names | {f"{factory.name}()"}

    def launches(self, kernel: Def) -> list[tuple[Def, ast.Call]]:
        """The functions that launch `kernel`, and the launch."""
        names = self.aliases(kernel)
        modules = {kernel.module: names}
        if not kernel.parents:  # imported elsewhere by name
            for path in self.grep(kernel.name):
                module = self.module_of(path)
                for alias in _import_aliases(self.tree(path), kernel.name):
                    modules.setdefault(module, set()).add(alias)
        found = []
        for module, local in modules.items():
            path = self.path_of(module)
            if not path:
                continue
            for node, parents, qual in _functions(self.tree(path)):
                if node is kernel.node or _kernel_kind(node):
                    continue
                jit = _is_flydsl_jit(node)
                for call in _own_calls(node):
                    if _launch_name(call) in local or (jit and _call_name(call) in local):
                        found.append((Def(module, qual, path, node, tuple(parents)), call))
        return found

    def callers(self, target: Def) -> list[tuple[Def, ast.Call, str]]:
        """Functions that call `target`, the call, and the dotted name each looks it up by."""
        if target.parents:  # a nested function: called in its enclosing one only
            outer = target.parents[-1]
            owner = Def(
                target.module, target.qualname.rsplit(".", 1)[0], target.path, outer, target.parents[:-1]
            )
            return [(owner, c, target.dotted) for c in _own_calls(outer) if _call_name(c) == target.name]
        found = []
        for path in self.grep(target.name):
            module = self.module_of(path)
            tree = self.tree(path)
            held = self.held_as(module, tree, target, self.text(path))
            for node, parents, qual in self.functions(path):
                owner = Def(module, qual, path, node, tuple(parents))
                for call in _own_calls(node):
                    name = _call_name(call)
                    if name in held and isinstance(call.func, ast.Name):
                        found.append((owner, call, f"{module}.{name}"))
                        continue
                    if name != target.name:
                        continue
                    resolved, binding = self.resolve_call(owner, call.func)
                    if resolved is not None and resolved.dotted == target.dotted:
                        found.append((owner, call, binding))
        return found

    def functions(self, path: Path) -> list:
        """`_functions` of the file's tree, walked once a file: `callers` reads every file that names its target, a
        method's name (`forward`) hundreds of them a call."""
        cache = self.__dict__.setdefault("_functions_of", {})
        if path not in cache:
            cache[path] = list(_functions(self.tree(path)))
        return cache[path]

    def held_as(self, module: str, tree: ast.Module, target: Def, text: str | None = None) -> set[str]:
        """The module's globals bound to `target` by an assignment of its name: aiter's lazy imports
        (`global _compile_f` in a function, then `from .kernels.k import compile_f` and `_compile_f = compile_f`) call
        a build's factory through the global only. A file whose text (`text`) assigns no name its target's is read no
        further."""
        if text is not None and not re.search(r"=\s*" + re.escape(target.name) + r"\s*(\n|$|#)", text):
            return set()
        scopes = [(None, [n for n in tree.body if isinstance(n, ast.Assign)])]
        for node, _, _ in _functions(tree):
            declared = {n for g in ast.walk(node) if isinstance(g, ast.Global) for n in g.names}
            if declared:
                scopes.append((node, [a for a in ast.walk(node) if isinstance(a, ast.Assign)], declared))
        held = set()
        for scope in scopes:
            function, assigns = scope[0], scope[1]
            for assign in assigns:
                if not (isinstance(assign.value, ast.Name) and assign.value.id == target.name):
                    continue
                names = {t.id for t in assign.targets if isinstance(t, ast.Name)}
                if function is not None:
                    names &= scope[2]  # a local alias is not the module's
                found = self.resolve(module, target.name, function.body if function is not None else None)
                if names and found is not None and found.dotted == target.dotted:
                    held |= names
        return held

    def opaque_op(self, function: Def) -> str | None:
        """The custom op `function` is the impl of, or None."""
        if function.parents:
            return None
        for decorator in getattr(function.node, "decorator_list", []):
            if isinstance(decorator, ast.Call) and _dotted(decorator.func).endswith("custom_op"):
                first = decorator.args[0] if decorator.args else None
                return first.value if isinstance(first, ast.Constant) else function.name
        if "." in function.qualname:  # a method: registered by its class's name, not its own
            return None
        for node in ast.walk(self.tree(function.path)):
            if not (isinstance(node, ast.Call) and _dotted(node.func).endswith("register_custom_op")):
                continue
            keywords = {k.arg: k.value for k in node.keywords}
            func = keywords.get("op_func", node.args[1] if len(node.args) > 1 else None)
            if isinstance(func, ast.Name) and func.id == function.name:
                op = keywords.get("op_name", node.args[0] if node.args else None)
                return op.value if isinstance(op, ast.Constant) else function.name
        return None

    def op_impl(self, name: str) -> Def | None:
        """The framework function a custom op `name` (`torch.ops.<namespace>.<name>`) is registered with as its impl:
        `direct_register_custom_op(op_name=name, op_func=f)`, or `@custom_op("<namespace>::<name>")`; None for an
        op source does not register (a C++ one)."""
        for path in self.grep(name):
            module = self.module_of(path)
            tree = self.tree(path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and _dotted(node.func).endswith("register_custom_op"):
                    keywords = {k.arg: k.value for k in node.keywords}
                    op = keywords.get("op_name", node.args[0] if node.args else None)
                    func = keywords.get("op_func", node.args[1] if len(node.args) > 1 else None)
                    if isinstance(op, ast.Constant) and op.value == name and isinstance(func, ast.Name):
                        found = self.resolve(module, func.id)
                        if found is not None:
                            return found
            for node, parents, qual in _functions(tree):
                if not parents and self.opaque_op(Def(module, qual, path, node)) in (name, f"vllm::{name}"):
                    return Def(module, qual, path, node)
        return None

    # -- down a function: the kernels it launches
    def launched(self, function: Def, depth: int = 5, seen: set | None = None) -> list[tuple[str, list[Hop]]]:
        """The kernels `function` launches, directly or through the framework functions it calls (`depth` deep):
        each by its label with the hops from `function` down to its launcher (the last hop's callee)."""
        seen = set() if seen is None else seen
        if function.dotted in seen or depth < 0:
            return []
        seen.add(function.dotted)
        out = []
        for call in _own_calls(function.node):
            target = self._launched_kernel(function, call)
            if target is not None:
                out.append((target, []))
                continue
            callee, _ = self.resolve_call(function, call.func)
            if callee is None or not isinstance(callee.node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if _kernel_kind(callee.node):
                continue
            hop = Hop(function, callee, call, conditions(function.node, call))
            for label, hops in self.launched(callee, depth - 1, seen):
                out.append((label, [hop, *hops]))
        return out

    def _launched_kernel(self, owner: Def, call: ast.Call) -> str | None:
        """The label of the kernel `call` launches, if it is a launch."""
        name = _launch_name(call)
        if not name:
            return None
        if name.endswith("()"):  # factory()[grid](...)
            factory = self.resolve(owner.module, name[:-2])
            return _factory_kernel(factory) if factory else None
        defined = _local_defs(owner).get(name)
        if defined is not None and _kernel_kind(defined.node):
            return _label_of(defined.node)
        found = self.resolve(owner.module, name, owner.node.body)
        if found is not None and _kernel_kind(found.node):
            return _label_of(found.node)
        # a name a factory's kernel is kept under
        path = self.path_of(owner.module)
        for node in ast.walk(self.tree(path)) if path else ():
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets
            ):
                if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
                    factory = self.resolve(owner.module, node.value.func.id)
                    if factory is not None and (label := _factory_kernel(factory)):
                        return label
        return None


# -- the entry, from a kernel's label
def entries(
    source: Source, label: str, depth: int = 4, provided: bool = False
) -> tuple[list[Entry], list[str]]:
    """Every way into the kernel `label` from an opaque op's impl (or the framework's eager code), and notes on
    what was not followed. A kernel of another package (`source.extra`) is followed up its callers there to each
    framework function that calls into the package: that call is the entry (`package` set), opaque op or not. A
    kernel that package routes through its plugin interface has only entries a provider's op serves (`provider`
    set): an error, unless `provided` asks for them."""
    notes: list[str] = []
    kernels = source.kernels(label)
    if not kernels:
        raise EntryError(undefined(source, label))
    out: list[Entry] = []
    routed_entries: list[Entry] = []  # entries through the other package's plugin interface: a provider's
    levels = depth + (_FOREIGN_DEPTH if source.extra else 0)
    for kernel in kernels:
        launches = list(
            {
                launcher.dotted: (launcher, call) for launcher, call in source.launches(kernel.definition)
            }.values()
        )
        if not launches:
            notes.append(f"{kernel.definition.dotted}: defined, launched by no Python function found")
        for launcher, _ in launches:
            # a launcher its factory returns (a FlyDSL `compile_...` building `launch`) is called through the value
            # the factory gives, held by a cache of builds: up from the factory, whose callers obtain and run it
            start = launcher
            while (
                start.parents and not source.callers(start) and _returns_name(start.parents[-1], start.name)
            ):
                start = Def(
                    start.module,
                    start.qualname.rsplit(".", 1)[0],
                    start.path,
                    start.parents[-1],
                    start.parents[:-1],
                )
            frontier = [(start, [], plugin_op(source, start))]
            seen = {launcher.dotted, start.dotted}
            dead: list[
                tuple[Def, list[Hop]]
            ] = []  # framework functions nothing calls by a name source follows
            for _ in range(levels):
                after = []
                for function, down, routed in frontier:
                    ups = source.callers(function)
                    if not ups and down and source.is_framework(function.module):
                        dead.append((function, down))
                    for caller, call, binding in ups:
                        hop = Hop(caller, function, call, conditions(caller.node, call))
                        if not source.is_framework(caller.module):  # the other package's own: up its callers
                            if caller.dotted not in seen:
                                seen.add(caller.dotted)
                                after.append((caller, [hop, *down], routed or plugin_op(source, caller)))
                            continue
                        if not source.is_framework(function.module):  # the framework calls into the package
                            found = Entry(
                                caller,
                                source.opaque_op(caller) or "",
                                function,
                                binding,
                                call,
                                down,
                                kernel,
                                package=function.module.split(".", 1)[0],
                                provider=routed or "",
                            )
                            (routed_entries if routed else out).append(found)
                            continue
                        op = source.opaque_op(caller)
                        if op:
                            out.append(Entry(caller, op, function, binding, call, down, kernel))
                        elif (caller.dotted, function.dotted) not in seen:
                            # by the edge, not the caller: one caller reaching the kernel through two functions (a
                            # decode and a prefill host over one builder) keeps both ways in
                            seen.add((caller.dotted, function.dotted))
                            after.append((caller, [hop, *down], routed))
                frontier = after
                if not frontier:
                    break
            for function, *_ in frontier:
                notes.append(
                    f"{function.dotted}: no opaque op within {levels} callers above {launcher.dotted}"
                )
            if dead and not any(e.kernel is kernel for e in out):
                # called through an attribute (`self.impl.forward_decode(...)`): each such function is an entry with
                # no opaque op above it, its route served where it runs eagerly (an eager break, a custom op's impl
                # calling it through its object), which `served` shows
                for function, down in dead:
                    hop = down[0]
                    out.append(Entry(function, "", hop.callee, hop.callee.dotted, hop.call, down[1:], kernel))
                    notes.append(
                        f"{function.dotted}: nothing calls it by a name source follows (a method through an "
                        "attribute): an entry with no opaque op above it"
                    )
                continue
            if not frontier and not any(e.kernel is kernel for e in out):
                held = launcher.parents and _returns_name(launcher.parents[-1], launcher.name)
                notes.append(
                    f"{launcher.dotted} launches it and nothing calls {launcher.name} by name"
                    + (
                        f": {launcher.qualname.rsplit('.', 1)[0]} returns it, and the framework calls it through a "
                        "value it holds at run time (a cache of builds), which source alone cannot follow"
                        if held
                        else ""
                    )
                )
    if routed_entries and not out:
        if provided:
            return routed_entries, notes
        e = routed_entries[0]
        raise EntryError(
            f"{label}: {e.package} routes {e.callee.dotted}'s call through its plugin interface (op "
            f"{e.provider!r}): its op is an AKLR provider's, not a route's (scaffold --provider writes it)"
        )
    for e in routed_entries:
        notes.append(
            f"{e.caller.dotted} -> {e.callee.dotted}: through {e.package}'s plugin op {e.provider!r}, a provider's"
        )
    return out, notes


def plugin_op(source: Source, function: Def) -> str | None:
    """The op a package's own plugin interface routes `function` as (a decorator `route(op=...)` imported from a
    `plugin` module of it: a provider serves the call before the package's own kernel), else None."""
    tree = source.module_tree(function.module)
    for decorator in getattr(function.node, "decorator_list", []):
        if not isinstance(decorator, ast.Call):
            continue
        op = next((k.value for k in decorator.keywords if k.arg == "op"), None)
        if not (isinstance(op, ast.Constant) and isinstance(op.value, str)):
            continue
        head = _dotted(decorator.func).split(".", 1)[0]
        origin = source.imported(function.module, tree[1].body if tree else [], head)
        if origin and origin[0].rsplit(".", 1)[-1] == "plugin":
            return op.value
    return None


def undefined(source: Source, label: str) -> str:
    """Why `label` has no definition in the source, and what to give: another package's source, where the
    framework imports something of that package the kernel's name leads to."""
    where = ", ".join(str(root / name) for name, root in source.roots.items())
    text = f"no definition of {label!r} under {where} (a Triton, Gluon or FlyDSL kernel defined in Python)"
    found = foreign_imports(source, label)
    packages = list(dict.fromkeys(dotted.split(".", 1)[0] for _, dotted in found))
    if packages and not set(packages) & set(source.extra):
        shown = "; ".join(f"{owner} imports {dotted}" for owner, dotted in found[:3])
        more = f" and {len(found) - 3} more" if len(found) > 3 else ""
        return (
            f"{text}: the framework calls into {', '.join(packages)} where the name leads ({shown}{more}). Give "
            f"--source-extra {packages[0]}=<dir> (its source tree, at the commit the served image has) and the "
            f"kernel is followed there to the framework function that calls it, the route's caller; a kernel "
            f"{packages[0]} routes through its own plugin interface stays an AKLR provider's op"
        )
    return (
        f"{text}: a HIP or assembly kernel is launched from C++ behind a torch op; another package's is followed "
        "with its source (--source-extra PKG=DIR), and one that package routes through its plugin interface "
        "(aiter's) is an AKLR provider's op, not a route's"
    )


def foreign_imports(source: Source, label: str) -> list[tuple[str, str]]:
    """The framework's imports of other packages' modules or names the kernel's name leads to (its longest
    leading words found in them: `_attn_fwd_kernel_BLOCK_64` -> `attn_fwd`): (the function importing it, or the
    module, and the dotted name imported)."""
    words = [w for w in label.lower().split("_") if w]
    for n in range(len(words), 0, -1):
        stem = "_".join(words[:n])
        if len(stem) < 4:
            break
        found = []
        for path in source.grep(stem):
            if not source.is_framework(source.module_of(path)):
                continue
            module = source.module_of(path)
            tree = source.tree(path)
            owners = [(f"{module}.{qual}", node.body) for node, _, qual in _functions(tree)]
            for owner, scope in [(module, tree.body), *owners]:
                for node in _walk_imports(scope):
                    if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
                        continue
                    if node.module.split(".", 1)[0] in (source.package, *_COMMON):
                        continue
                    for alias in node.names:
                        dotted = f"{node.module}.{alias.name}"
                        if stem in dotted.lower():
                            found.append((owner, dotted))
        if found:
            return list(dict.fromkeys(found))
    return []


def prologues(source: Source, entry: Entry) -> tuple[list[Prologue], list[str]]:
    """The calls in the caller before the callee whose results the callee takes and which launch kernels."""
    notes = []
    statements = before(entry.caller.node, entry.call)
    used = _names(entry.call)
    found = []
    for statement in statements:
        if not (isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Call)):
            continue
        targets = _assigned(statement)
        if not targets & used:
            continue
        function, binding = source.resolve_call(entry.caller, statement.value.func)
        if function is None or not isinstance(function.node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        kernels = source.launched(function)
        if not kernels:
            continue  # host work: part of the slice
        later = [
            s
            for s in after(entry.caller.node, statement)
            if s is not _statement_of(entry.caller.node, entry.call)
        ]
        elsewhere = [ast.unparse(s).splitlines()[0] for s in later if _names(s) & targets]
        if elsewhere:
            notes.append(
                f"{binding}: its results are read by more than the callee ({'; '.join(elsewhere[:2])}): it cannot "
                "be deferred to the op"
            )
            continue
        names = [t.id for t in _targets(statement)]
        found.append(Prologue(statement, function, binding, names, kernels))
    return found, notes


# -- statements and branches
def _statement_of(function: ast.AST, node: ast.AST) -> ast.stmt | None:
    """The statement of `function`'s own blocks that holds `node`."""
    for parent, block in _blocks(function):
        for statement in block:
            if any(n is node for n in ast.walk(statement)):
                inner = _statement_of(statement, node) if _has_blocks(statement) else None
                return inner or statement
    return None


def _blocks(node: ast.AST):
    for name in ("body", "orelse", "finalbody"):
        block = getattr(node, name, None)
        if isinstance(block, list) and block and isinstance(block[0], ast.stmt):
            yield node, block
    for handler in getattr(node, "handlers", []):
        yield handler, handler.body


def _has_blocks(statement: ast.stmt) -> bool:
    return isinstance(statement, (ast.If, ast.For, ast.While, ast.With, ast.Try, ast.AsyncFor, ast.AsyncWith))


def _path(function: ast.AST, node: ast.AST) -> list[tuple[ast.AST, str, list[ast.stmt], int]]:
    """The blocks from `function` down to the statement holding `node`: (owner, block name, block, index)."""
    path = []
    current = function
    while True:
        step = None
        for name in ("body", "orelse", "finalbody"):
            block = getattr(current, name, None)
            if not (isinstance(block, list) and block and isinstance(block[0], ast.stmt)):
                continue
            for i, statement in enumerate(block):
                if any(n is node for n in ast.walk(statement)):
                    step = (current, name, block, i)
                    break
            if step:
                break
        if step is None:
            return path
        path.append(step)
        statement = step[2][step[3]]
        if statement is node or not _has_blocks(statement) or isinstance(statement, (ast.FunctionDef,)):
            return path
        current = statement


def conditions(function: ast.AST, node: ast.AST) -> list[str]:
    """The tests that hold where `node` runs in `function`: each enclosing `if` (negated in its else) and each
    earlier `if` of the same blocks whose body always returns or raises (negated)."""
    out = []
    for owner, name, block, i in _path(function, node):
        for earlier in block[:i]:
            if isinstance(earlier, ast.If) and _always_leaves(earlier.body) and not earlier.orelse:
                out.append(f"not ({ast.unparse(earlier.test)})")
        if isinstance(owner, ast.If):
            test = ast.unparse(owner.test)
            out.append(test if name == "body" else f"not ({test})")
    return out


def before(function: ast.AST, node: ast.AST) -> list[ast.stmt]:
    """The statements that run before the one holding `node`, along its path, in order (an earlier compound
    statement whole)."""
    out = []
    for owner, name, block, i in _path(function, node):
        out.extend(block[:i])
    return out


def after(function: ast.AST, statement: ast.stmt) -> list[ast.stmt]:
    """The statements that can run after `statement`: the rest of its block, then of each enclosing one."""
    out = []
    for owner, name, block, i in reversed(_path(function, statement)):
        out.extend(block[i + 1 :])
    return out


def _always_leaves(block: list[ast.stmt]) -> bool:
    return bool(block) and isinstance(block[-1], (ast.Return, ast.Raise))


def slice_for(function: ast.FunctionDef, node: ast.AST, given: set[str]) -> tuple[list[ast.stmt], set[str]]:
    """The statements of `function` before `node` that compute what `node` reads, `given` names aside, in order,
    and the names left unbound (the function's other parameters, module names)."""
    statements = before(function, node)
    params = {a.arg for a in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs)}
    needed = set(_names(node)) - given
    kept = []
    for statement in reversed(statements):
        if (
            isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign))
            and _assigned(statement) & needed
        ):
            kept.append(statement)
            needed = (needed - _assigned(statement)) | (set(_names(statement)) - given - _assigned(statement))
    kept.reverse()
    return kept, {n for n in needed if n in params or n not in _BUILTINS}


def outputs(function: ast.FunctionDef, call: ast.Call) -> dict[str, ast.stmt]:
    """The call's arguments the function allocates (torch.empty and kin) and returns: the stretch's outputs."""
    returned = {
        n.id
        for r in ast.walk(function)
        if isinstance(r, ast.Return) and r.value
        for n in ast.walk(r.value)
        if isinstance(n, ast.Name)
    }
    found = {}
    args = [a.id for a in (*call.args, *(k.value for k in call.keywords)) if isinstance(a, ast.Name)]
    for statement in before(function, call):
        if not isinstance(statement, ast.Assign) or not isinstance(statement.value, ast.Call):
            continue
        func = statement.value.func
        allocator = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        for target in _targets(statement):
            if target.id in args and target.id in returned and allocator in _ALLOCATORS:
                found[target.id] = statement
    return found


def substitute(expression: ast.expr, binding: dict[str, ast.expr]) -> ast.expr | None:
    """`expression` with each name in `binding` replaced; None when it reads a name `binding` lacks (a local)."""

    class Swap(ast.NodeTransformer):
        missing = False

        def visit_Name(self, node):
            if node.id in binding:
                return ast.copy_location(binding[node.id], node)
            if node.id not in _BUILTINS:
                Swap.missing = True
            return node

    swapped = Swap().visit(ast.parse(ast.unparse(expression), mode="eval").body)
    return None if Swap.missing else swapped


def bind(function: ast.FunctionDef, call: ast.Call) -> dict[str, ast.expr] | None:
    """`function`'s parameters bound to `call`'s arguments, defaults filled; None for a *args / **kwargs call."""
    args = function.args
    names = [a.arg for a in (*args.posonlyargs, *args.args)]
    defaults = dict(zip(names[len(names) - len(args.defaults) :], args.defaults))
    defaults.update({a.arg: d for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None})
    if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
        return None
    bound = dict(zip(names, call.args))
    bound.update({k.arg: k.value for k in call.keywords})
    for name in [*names, *(a.arg for a in args.kwonlyargs)]:
        if name not in bound:
            if name not in defaults:
                return None
            bound[name] = defaults[name]
    return bound


def deepest(prologue: Prologue, label: str) -> tuple[Def, ast.expr, list[str]] | None:
    """The function down the prologue that launches `label`, the call of it in the caller's names (each hop's
    arguments substituted), and the branch conditions met on the way; None where a hop passes a local."""
    for kernel, hops in prologue.kernels:
        if kernel != label:
            continue
        call = prologue.statement.value
        function = prologue.function
        conds: list[str] = []
        for hop in hops:
            binding = bind(function.node, call)
            if binding is None:
                return None
            args = [substitute(a, binding) for a in hop.call.args]
            keywords = [(k.arg, substitute(k.value, binding)) for k in hop.call.keywords]
            if any(a is None for a in args) or any(v is None for _, v in keywords):
                return None
            for c in hop.conditions:
                swapped = substitute(ast.parse(c, mode="eval").body, binding)
                conds.append(ast.unparse(swapped) if swapped is not None else c)
            call = ast.Call(
                func=ast.Name(hop.callee.name, ast.Load()),
                args=args,
                keywords=[ast.keyword(arg=k, value=v) for k, v in keywords],
            )
            function = hop.callee
        return function, call, conds
    return None


# -- ast helpers
def _functions(tree: ast.AST, parents: tuple = (), names: tuple = ()):
    """Each function of the tree: its node, the functions enclosing it, and its qualified name (classes in it)."""
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node, list(parents), ".".join([*names, node.name])
            yield from _functions(node, (*parents, node), (*names, node.name))
        elif isinstance(node, ast.ClassDef):
            yield from _functions(node, parents, (*names, node.name))
        elif not isinstance(node, ast.Lambda):
            yield from _functions(node, parents, names)


def _own_calls(function: ast.AST):
    """The calls in `function`'s body, not in the functions nested in it; a lambda's are its own (aiter hands a cache
    of builds `lambda: compile_...(**kwargs)`, the build called when the cache misses)."""
    stack = list(ast.iter_child_nodes(function))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Call):
            yield node
        stack.extend(ast.iter_child_nodes(node))


def _local_defs(owner: Def) -> dict[str, Def]:
    if not isinstance(owner.node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return {}
    return {
        n.name: Def(owner.module, f"{owner.qualname}.{n.name}", owner.path, n, (*owner.parents, owner.node))
        for n in owner.node.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Call):
        return _dotted(node.func)
    return ""


def _kernel_kind(node: ast.AST) -> str:
    for decorator in getattr(node, "decorator_list", []):
        text = _dotted(decorator)
        if text.startswith("flyc.") or "flydsl" in text:
            return "flydsl" if text.rsplit(".", 1)[-1] == "kernel" else ""
        if text.endswith(".jit") or text == "jit":
            return "gluon" if "gluon" in text else "triton"
    return ""


def _decorator_name(node: ast.AST, scope: ast.AST | None = None) -> str | None:
    """The name (or the literal start of it) a kernel's decorator launches it under: `name="..."`, an f-string's
    first part, or a name `scope` (its enclosing function) assigns one of those or a call whose first argument is a
    string (`name = kernel_symbol("prefix", ...)`)."""
    for decorator in getattr(node, "decorator_list", []):
        if isinstance(decorator, ast.Call):
            for k in decorator.keywords:
                if k.arg == "name":
                    value = k.value
                    if isinstance(value, ast.Name) and scope is not None:
                        assigned = [
                            n.value
                            for n in ast.walk(scope)
                            if isinstance(n, ast.Assign)
                            and any(isinstance(t, ast.Name) and t.id == value.id for t in n.targets)
                        ]
                        value = assigned[-1] if assigned else value
                    return _literal_start(value)
    return None


def _repr_name(node: ast.AST, tree: ast.Module) -> str | None:
    """The base name a `jit(repr=R)` kernel launches under: R a module-level `R = make_repr("<base>", keys)`
    (the launch is `<base>_<KEY>_<value>...`), or a literal."""
    for decorator in getattr(node, "decorator_list", []):
        if not isinstance(decorator, ast.Call):
            continue
        value = next((k.value for k in decorator.keywords if k.arg == "repr"), None)
        if isinstance(value, ast.Name):
            assigned = [
                n.value
                for n in tree.body
                if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == value.id for t in n.targets)
            ]
            value = assigned[-1] if assigned else None
        if value is not None:
            return _literal_start(value)
    return None


def _literal_start(value: ast.AST) -> str | None:
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
        # a name built in parts, `f"base_k{K}" + (f"_x{X}" if X else "")`: its first part's start
        return _literal_start(value.left)
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return value.value
    if isinstance(value, ast.JoinedStr) and value.values and isinstance(value.values[0], ast.Constant):
        return str(value.values[0].value)
    if isinstance(value, ast.Call) and value.args:
        return _literal_start(value.args[0])
    return None


def _is_flydsl_jit(node: ast.AST) -> bool:
    return any(
        _dotted(d).startswith("flyc.") and _dotted(d).endswith(".jit")
        for d in getattr(node, "decorator_list", [])
    )


def _returns_name(function: ast.AST, name: str) -> bool:
    return any(
        isinstance(n, ast.Return)
        and n.value is not None
        and name in {x.id for x in ast.walk(n.value) if isinstance(x, ast.Name)}
        for n in ast.walk(function)
    )


def _label_of(node: ast.AST) -> str:
    return _decorator_name(node) or node.name


def _factory_kernel(factory: Def) -> str | None:
    """The label of the kernel a factory function defines and returns."""
    nested = {n.name: n for n in factory.node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for node in ast.walk(factory.node):
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Name) and node.value.id in nested:
            if _kernel_kind(nested[node.value.id]):
                return _label_of(nested[node.value.id])
    return None


def _calls_name(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name


def _launch_name(call: ast.Call) -> str:
    """The name a launch calls its kernel by: `k[grid](...)`, `k.run(...)`, `k(...).launch(...)`, `f()[grid](...)`."""
    func = call.func
    if isinstance(func, ast.Subscript):
        value = func.value
        if isinstance(value, ast.Name):
            return value.id
        if isinstance(value, ast.Attribute):
            return value.attr
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            return f"{value.func.id}()"
    if isinstance(func, ast.Attribute) and func.attr in _LAUNCH_ATTRS:
        value = func.value
        if isinstance(value, ast.Name) and func.attr != "launch":
            return value.id
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and func.attr == "launch":
            return value.func.id
    return ""


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def _import_aliases(tree: ast.Module, name: str) -> set[str]:
    return {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name == name
    }


def _walk_imports(scope: list[ast.stmt]):
    """The imports of a block, inside its ifs and trys too (not inside nested functions)."""
    stack = list(scope)
    while stack:
        node = stack.pop(0)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif isinstance(node, (ast.If, ast.Try, ast.With)):
            stack[:0] = [*node.body, *getattr(node, "orelse", []), *getattr(node, "finalbody", [])]
            for handler in getattr(node, "handlers", []):
                stack[:0] = handler.body


def _targets(statement: ast.stmt) -> list[ast.Name]:
    targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
    out = []
    for target in targets:
        out.extend(n for n in ast.walk(target) if isinstance(n, ast.Name))
    return out


def _assigned(statement: ast.stmt) -> set[str]:
    return (
        {n.id for n in _targets(statement)}
        if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign))
        else set()
    )


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
