"""`carry --audit DIR`: a directory of kernel sources against AKLR's kernel rules, before any schema holds it.

What `python -m aklr validate --validators audit` would reject, file and line, from AKLR's own audit
(`check_kernel`, the rules SA0-SA5, aklr/plugins/aiter/README.md, the kernel section) on the directory's `.py` files
as a schema's sources, and its source format (`SourceFile`). A directory without its entry file yet (a carried
package before its `kernel.py` is written) is audited as if the entry launched nothing of it: what is launch code
whatever the entry does (a class's methods, a function a module-level name holds) is checked.

Then what the rules say and the audit does not check, or checks only once the entry reaches it (`pre`):

- environment reads (`os.environ`, `os.getenv`): the rules allow none;
- `torch.tensor`, `torch.as_tensor`, `torch.rand*` and the waits on the GPU (`.item()`, `.cpu()`, `.tolist()`,
  `synchronize`) in a function no `functools.cache` function and no device function reaches: launch code as soon as
  the entry calls it outside a compile function;
- a module-level container a function writes outside a compile function: state kept between calls;
- an import of the framework (vllm, sglang): the kernel runs without it;
- aiter's `IPCBufferPool` or torch's `_get_default_store`: the pool exchanges its IPC handles through the default
  store and asks for a TCPStore, which a framework's server has and AKLR's multi-rank bench (a FileStore) has not:
  every workload of validate raises, read as "accuracy 0/N, none timed". Allocate the buffers (aiter's `IPCBuffer`),
  gather their handles on the group's own gloo group (`all_gather_object`) and open them (`hipIpcOpenMemHandle`),
  as AKLR's multi-rank kernels do.
"""

from __future__ import annotations

import ast
import re
import types
from pathlib import Path

_FRAMEWORKS = {"vllm", "sglang"}
_STORE_BOUND = {"IPCBufferPool", "_get_default_store"}  # a handle exchange that asks for the default store
_FACTORIES = {"tensor", "as_tensor", "rand", "randn", "randint", "randperm", "rand_like", "randn_like"}
_WAITS = {"item", "cpu", "tolist", "numpy", "synchronize"}
_CONTAINER_CALLS = {
    "dict",
    "set",
    "list",
    "defaultdict",
    "OrderedDict",
    "WeakKeyDictionary",
    "WeakValueDictionary",
}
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
_SA = re.compile(r"SA(\d+) (\S+?):(\d+) (.*)", re.S)
_SYNTHETIC = "the entry is not written yet"


def _qualname(imports: dict[str, str], node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ""
    return ".".join([imports.get(node.id, node.id), *reversed(parts)])


def _imports(tree: ast.Module) -> dict[str, str]:
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                found[a.asname or a.name.split(".", 1)[0]] = a.name if a.asname else a.name.split(".", 1)[0]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                found[a.asname or a.name] = f"{node.module}.{a.name}"
    return found


def _decorator(imports: dict[str, str], fn: ast.AST) -> str:
    if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or len(fn.decorator_list) != 1:
        return ""
    (d,) = fn.decorator_list
    return _qualname(imports, d.func if isinstance(d, ast.Call) else d)


def _is_cache(imports, fn) -> bool:
    return _decorator(imports, fn) in ("functools.cache", "functools.lru_cache")


def _is_device(imports, fn) -> bool:
    return _decorator(imports, fn) in (
        "flydsl.compiler.kernel",
        "flydsl.compiler.jit",
        "triton.jit",
        "triton.experimental.gluon.jit",
    )


class _Sources:
    """The directory's modules: their functions and the names their relative imports bind."""

    def __init__(self, files: dict[str, str]):
        self.trees: dict[str, ast.Module] = {}
        for path, text in files.items():
            try:
                self.trees[path] = ast.parse(text)
            except SyntaxError:
                continue
        self.imports = {p: _imports(t) for p, t in self.trees.items()}
        self.defs = {
            p: {n.name: n for n in t.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
            for p, t in self.trees.items()
        }
        self.relative: dict[str, dict[str, tuple[str, str | None]]] = {}
        for p, t in self.trees.items():
            bound = {}
            for node in ast.walk(t):
                if isinstance(node, ast.ImportFrom) and node.level == 1:
                    for a in node.names:
                        if node.module is None and f"{a.name}.py" in self.trees:
                            bound[a.asname or a.name] = (f"{a.name}.py", None)
                        elif node.module and f"{node.module}.py" in self.trees:
                            bound[a.asname or a.name] = (f"{node.module}.py", a.name)
            self.relative[p] = bound

    def definition(self, path: str, name: str, depth: int = 0):
        if depth > 8 or path not in self.trees:
            return None
        if name in self.defs[path]:
            return path, self.defs[path][name]
        found = self.relative[path].get(name)
        if found is None or found[1] is None:
            return None
        return self.definition(found[0], found[1], depth + 1)

    def resolve(self, path: str, node: ast.AST):
        if isinstance(node, ast.Name):
            return self.definition(path, node.id)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            module = self.relative[path].get(node.value.id)
            if module is not None and module[1] is None:
                return self.definition(module[0], node.attr)
        return None

    def functions(self):
        """Every module-level function and every method: (path, node)."""
        for path, tree in self.trees.items():
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield path, node
                elif isinstance(node, ast.ClassDef):
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            yield path, item

    def compile_time(self) -> set[int]:
        """The functions run while a launch is built: reached from a `functools.cache` function's body or a
        device function's (whose helpers are traced), by id."""
        todo = [
            (p, fn)
            for p, fn in self.functions()
            if _is_cache(self.imports[p], fn) or _is_device(self.imports[p], fn)
        ]
        seen: set[int] = set()
        while todo:
            path, fn = todo.pop()
            if id(fn) in seen:
                continue
            seen.add(id(fn))
            for node in ast.walk(fn):
                if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
                    found = self.resolve(path, node)
                    if found is not None:
                        todo.append(found)
        return seen


def _pre(files: dict[str, str]) -> list[tuple[str, int, str, str]]:
    """The checks the rules state and AKLR's audit leaves to the entry (see the module's docstring)."""
    sources = _Sources(files)
    found = []
    built = sources.compile_time()
    for path, tree in sorted(sources.trees.items()):
        imports = sources.imports[path]
        for node in ast.walk(tree):
            q = _qualname(imports, node) if isinstance(node, (ast.Attribute, ast.Name)) else ""
            if q in ("os.environ", "os.getenv", "os.environb", "os.putenv") and not (
                isinstance(node, ast.Attribute) and isinstance(getattr(node, "ctx", None), ast.Store)
            ):
                found.append(
                    (path, node.lineno, "pre", f"reads the environment ({q}): AKLR's kernels read none")
                )
            bound = (
                [a.name for a in node.names if a.name in _STORE_BOUND]
                if isinstance(node, ast.ImportFrom)
                else []
            ) + ([node.attr] if isinstance(node, ast.Attribute) and node.attr in _STORE_BOUND else [])
            for name in bound:
                found.append(
                    (
                        path,
                        node.lineno,
                        "pre",
                        f"uses {name}: its IPC handles go through the default store, a TCPStore in vLLM and a FileStore "
                        "in AKLR's bench (every workload raises there); gather them on the group's own gloo group",
                    )
                )
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = (
                    ([a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""])
                    if not getattr(node, "level", 0)
                    else []
                )
                for name in names:
                    if name.split(".", 1)[0] in _FRAMEWORKS:
                        found.append(
                            (
                                path,
                                node.lineno,
                                "pre",
                                f"imports the framework ({name}): the kernel runs without it",
                            )
                        )
        containers = set()
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                value = node.value
                if isinstance(value, (ast.Dict, ast.Set, ast.List)) or (
                    isinstance(value, ast.Call)
                    and getattr(value.func, "id", getattr(value.func, "attr", "")) in _CONTAINER_CALLS
                ):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    containers |= {t.id for t in targets if isinstance(t, ast.Name)}
        for p, fn in sources.functions():
            if p != path or _is_device(imports, fn):
                continue
            cached = _is_cache(imports, fn)
            for node in ast.walk(fn):
                written = None
                if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
                    written = getattr(node.value, "id", None)
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr in _MUTATORS:
                        written = getattr(node.func.value, "id", None)
                if written in containers and not cached and written not in _local_names(fn):
                    found.append(
                        (
                            path,
                            node.lineno,
                            "pre",
                            f"{fn.name} writes the module's {written}: state kept between calls",
                        )
                    )
                if id(fn) in built or cached:
                    continue
                if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                    q = _qualname(imports, node)
                    if q.startswith("torch.") and node.attr in _FACTORIES:
                        found.append(
                            (
                                path,
                                node.lineno,
                                "pre",
                                f"{q} in {fn.name}, which no functools.cache function calls: "
                                "launch code once the entry reaches it",
                            )
                        )
                    elif node.attr in _WAITS and q.split(".", 1)[0] not in ("os", "sys"):
                        found.append(
                            (
                                path,
                                node.lineno,
                                "pre",
                                f".{node.attr} in {fn.name}, which no functools.cache "
                                "function calls: a wait on the GPU once the entry reaches it",
                            )
                        )
    return found


def _local_names(fn: ast.AST) -> set[str]:
    names = {a.arg for a in ast.walk(fn) if isinstance(a, ast.arg)}
    names |= {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    names -= {n for g in ast.walk(fn) if isinstance(g, ast.Global) for n in g.names}
    return names


def _entry_keys(text: str, symbol: str) -> tuple[str, ...]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return ()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == symbol:
            return tuple(a.arg for a in (*node.args.args, *node.args.kwonlyargs))
    return ()


def third_party(files: dict[str, str]) -> list[str]:
    """The top-level modules the sources import beside the standard library and torch: `requires` names them."""
    import sys

    found = set()
    for text in files.values():
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found |= {a.name.split(".", 1)[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                found.add(node.module.split(".", 1)[0])
    return sorted(m for m in found if m not in sys.stdlib_module_names and m not in ("torch", "__future__"))


def _importable_aklr() -> None:
    """The checkout these tools are in on the path, where `aklr` is not importable yet (run from elsewhere)."""
    import importlib.util
    import sys

    found = importlib.util.find_spec("aklr")
    if found is None or found.origin is None:  # none, or a directory named aklr in the working directory
        checkout = Path(__file__).resolve().parents[3]
        if (checkout / "aklr" / "__init__.py").is_file():
            sys.path.insert(0, str(checkout))
            sys.modules.pop("aklr", None)


def audit(directory: Path, entry_point: str = "kernel.py::run", contract_id: str = "", schema: str = ""):
    """(findings as (path, line, rule, what), notes). `schema`, a schema file of the scenario the kernel is for (a
    kernel-less regime will do): its own call keys, which leave out an optional attr it does not set and the inputs
    that attr governs (fused_moe's num_local_tokens), where the contract's list has every key."""
    directory = Path(directory)
    files = {p.name: p.read_text(errors="replace") for p in sorted(directory.glob("*.py"))}
    entry_file, _, symbol = entry_point.partition("::")
    symbol = symbol or "run"
    notes = []
    findings: list[tuple[str, int, str, str]] = []
    if not files:
        return [(str(directory), 0, "format", "no .py file")], notes
    try:
        _importable_aklr()
        from aklr.core.contract.spec import SourceFile
        from aklr.core.validation.validators.audit._validator import check_kernel
    except ImportError as e:
        notes.append(f"AKLR is not importable here ({e}): its rules SA0-SA5 not checked, the pre-checks only")
        check_kernel = SourceFile = None
    if SourceFile is not None:
        for path, text in files.items():
            try:
                SourceFile(path=path, content=text)
            except ValueError as e:
                lines = [str(d.get("msg", d)) for d in getattr(e, "errors", lambda: [])()] or [str(e)]
                for line in lines:
                    m = re.search(r":(\d+):", line)
                    findings.append((path, int(m[1]) if m else 0, "format", line.splitlines()[0]))
    if check_kernel is not None:
        sources = dict(files)
        if entry_file not in sources:
            sources[entry_file] = f'"""{_SYNTHETIC}."""\n\n\ndef {symbol}():\n    pass\n'
            notes.append(
                f"no {entry_file} yet: audited as if {symbol} launched nothing of the directory (class methods and "
                "functions held by module-level names are launch code whatever it does)"
            )
        call_keys = _entry_keys(sources[entry_file], symbol)
        tensors: tuple = ()
        mutable: tuple = ()
        if schema:
            from aklr.core.contract.registry import ContractRegistry

            registry = ContractRegistry.default()
            parsed = registry.parse_schema(Path(schema).read_bytes(), str(schema))
            contract = registry.get(parsed.contract_id)
            tensors, mutable = tuple(contract.tensors()), tuple(contract.mutable_tensors)
            call_keys = tuple(parsed.kernel_call_keys)
        elif contract_id:
            from aklr.core.contract.registry import ContractRegistry

            contract = ContractRegistry.default().get(contract_id)
            tensors, mutable = tuple(contract.tensors()), tuple(contract.mutable_tensors)
            call_keys = tuple(contract.kernel_call_keys)
            notes.append(
                f"--contract {contract_id}: every call key of the contract; a scenario that leaves an optional attr "
                "unset takes fewer (give --schema, a file of the scenario)"
            )
        else:
            notes.append(
                "no --contract: writes of the inputs (SA2) are not checked; the entry's own keys are its call"
            )
        kernel = types.SimpleNamespace(
            sources=[types.SimpleNamespace(path=p, content=t) for p, t in sorted(sources.items())],
            entry_file=entry_file,
            entry_symbol=symbol,
        )
        for finding in check_kernel(
            str(directory), kernel, call_keys=call_keys, tensor_names=tensors, mutable_names=mutable
        ):
            m = _SA.match(finding.detail)
            if m is None:
                findings.append((entry_file, 0, "SA", finding.detail))
                continue
            rule, path, line, what = m.groups()
            if path == entry_file and entry_file not in files:
                continue
            findings.append((path, int(line), f"SA{rule}", what))
    seen = {(p, line) for p, line, rule, _ in findings if rule.startswith("SA")}
    findings += [f for f in _pre(files) if (f[0], f[1]) not in seen]
    modules = third_party(files)
    if modules:
        notes.append(f"imports beside torch: {', '.join(modules)}: the schema's requires names each")
    return sorted(set(findings)), notes


def render(directory: Path, findings, notes) -> str:
    lines = [f"audit of {directory}: {len(findings)} findings" + (":" if findings else "")]
    lines += [f"  {path}:{line}  {rule}  {what}" for path, line, rule, what in findings]
    if findings:
        counts: dict[str, int] = {}
        for _, _, rule, _ in findings:
            counts[rule] = counts.get(rule, 0) + 1
        lines.append("  by rule: " + ", ".join(f"{r} {n}" for r, n in sorted(counts.items())))
    lines += [f"(!) {n}" for n in notes]
    return "\n".join(lines)
