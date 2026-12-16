"""A framework's multi-file kernel package flattened into one directory: the sources of an AKLR schema.

`carry --package DIR --entry M ...` takes the modules a whole-layer kernel starts from (its build, a peer-memory
helper) and every module of the package they import, as AKLR's schema sources hold them: one directory, a file a
module (whole_layer.md: carry, do not rewrite).

- Only what the entries reach is kept, through the package's imports, at module level and inside functions; every
  other file is named as dropped, with why (imported by no carried file, or only by a dropped one, or no more after
  the replacements).
- Two modules of one name in different subpackages: the spec's `renames` names them, else each takes its parent
  directory's name in front (`attention/gemv.py` -> `attention_gemv.py`).
- The package's imports, relative or absolute, become imports from the one directory (`from .gemv import x`,
  `from . import moe`); imports of anything else stay as written, and an import of the framework outside the
  package is named (the kernel runs without the framework: a replacement takes it out).
- Every other change is an exact replacement in the spec: the file as the package has it, the text, what it
  becomes and how many times the text occurs there. A count that does not match stops the carry, naming the
  replacement; nothing outside the list is changed. The next release of the framework is one rerun.
- Every file says where it comes from: its own leading comment lines (licence, earlier origins) kept, then the
  repository, the file, the commit and release, the licence and the changes, written from the list.
- A file the package does not have can be added: carried from a framework module (`carry`: the definitions a name
  needs, as `bundle` carries them) or copied from a file beside the spec.

The spec, JSON or YAML (every key optional; `--entry` adds entries):

    entries: [layer.py, common/peer_memory.py]          # paths in the package
    renames: {attention/gemv.py: attn_gemv.py}
    target: aklr/plugins/vllm/models/x/y (the op x_y)   # what the files are carried for
    origin: {project: vLLM, repository: https://github.com/vllm-project/vllm, license: Apache-2.0}
                                                         # commit and release default to the tree's
    add:
      launch.py: {carry: vllm.v1.attention.ops.flydsl_kernels._run_compiled}
      helpers.py: {file: helpers.py}                     # beside the spec, copied as it is
    replacements:
      - file: common/arch.py                             # or an added file's name
        old: "GFX942 = _detect()"
        new: "GFX942 = False"
        count: 1
        why: the architecture fixed: the schema targets one

The result is deterministic: two runs on the same tree and spec write the same bytes. A manifest beside the
directory (`<out>.carry.json`) lists the files, each replacement's count, what was dropped and why; a rerun removes
the files the last one wrote and no longer writes, and nothing else.
"""

from __future__ import annotations

import ast
import datetime
import hashlib
import json
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from .entry import Source

_LICENCES = {
    "Apache-2.0": "the Apache License 2.0 (see LICENSE-APACHE)",
}
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_FROM = re.compile(r"from\s+([.\w]+)\s+import\b")


class CarryError(ValueError):
    pass


@dataclass
class Replacement:
    file: str
    old: str
    new: str
    count: int
    why: str = ""


@dataclass
class Spec:
    entries: list[str] = field(default_factory=list)
    renames: dict[str, str] = field(default_factory=dict)
    replacements: list[Replacement] = field(default_factory=list)
    add: dict[str, dict] = field(default_factory=dict)
    origin: dict = field(default_factory=dict)
    target: str = ""
    base: Path = Path()  # the spec's directory: an added file's `file` is relative to it


@dataclass
class Flat:
    files: dict[str, str]  # flat name -> text
    sources: dict[str, str]  # flat name -> its path in the package, or what it was carried from
    hits: list[dict]  # a replacement each: file, count, found, why
    dropped: dict[str, str]  # path in the package -> why
    framework_imports: list[str]  # imports of the framework left in, file:line `statement`
    notes: list[str]
    origin: dict  # project, repository, license, commit, version, package


def load_spec(path: Path | None, entries: list[str] = (), target: str = "") -> Spec:
    data: dict = {}
    if path is not None:
        text = path.read_text()
        if path.suffix in (".yaml", ".yml"):
            import yaml

            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
        if not isinstance(data, dict):
            raise CarryError(f"{path}: not a mapping")
    unknown = set(data) - {"entries", "renames", "replacements", "add", "origin", "target"}
    if unknown:
        raise CarryError(f"{path}: unknown keys {sorted(unknown)}")
    replacements = []
    for i, r in enumerate(data.get("replacements") or []):
        missing = {"file", "old", "new", "count"} - set(r)
        if missing:
            raise CarryError(f"replacement {i + 1}: no {', '.join(sorted(missing))}")
        if not r["old"]:
            raise CarryError(f"replacement {i + 1} ({r['file']}): an empty old text")
        if r["old"] == r["new"]:
            raise CarryError(f"replacement {i + 1} ({r['file']}): changes nothing")
        if not isinstance(r["count"], int) or isinstance(r["count"], bool) or r["count"] < 1:
            raise CarryError(
                f"replacement {i + 1} ({r['file']}): count {r['count']!r} is not a positive integer"
            )
        replacements.append(Replacement(r["file"], r["old"], r["new"], r["count"], r.get("why", "")))
    return Spec(
        entries=[*(data.get("entries") or []), *entries],
        renames=dict(data.get("renames") or {}),
        replacements=replacements,
        add=dict(data.get("add") or {}),
        origin=dict(data.get("origin") or {}),
        target=target or data.get("target", ""),
        base=path.parent if path is not None else Path(),
    )


# -- the package
def _source_root(package_dir: Path) -> tuple[Path, str]:
    """(the directory holding the top package, the top package's name): up the `__init__.py` files."""
    package_dir = package_dir.resolve()
    if not (package_dir / "__init__.py").is_file():
        raise CarryError(f"{package_dir}: not a package (no __init__.py)")
    top = package_dir
    while (top.parent / "__init__.py").is_file():
        top = top.parent
    return top.parent, top.name


def _module_of(package: str, rel: str) -> str:
    parts = list(PurePosixPath(rel).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join([package, *parts])


def _is_package(rel: str) -> bool:
    return PurePosixPath(rel).name == "__init__.py"


@dataclass
class _Import:
    node: ast.stmt
    modules: list[tuple[str, str]]  # (the name imported, the package file it imports whole)
    base: str | None  # a from-import's module, as a package file, when it imports names of it
    problem: str = ""  # why it stays as written: the framework outside the package, a subpackage whole


class _Tree:
    """The package's files after the replacements, and where their imports lead."""

    def __init__(self, package: str, top: str, files: dict[str, str]):
        self.package, self.top, self.files = package, top, files
        self.by_module = {_module_of(package, rel): rel for rel in files}
        self.trees: dict[str, ast.Module] = {}
        self.errors: list[str] = []
        for rel, text in files.items():
            try:
                self.trees[rel] = ast.parse(text)
            except SyntaxError as e:
                self.errors.append(f"{rel}:{e.lineno}: does not parse: {e.msg}")

    def _absolute(self, rel: str, node: ast.ImportFrom) -> str:
        if not node.level:
            return node.module or ""
        here = _module_of(self.package, rel).split(".")
        parent = here if _is_package(rel) else here[:-1]
        parent = parent[: len(parent) - node.level + 1]
        return ".".join([*parent, node.module] if node.module else parent)

    def imports(self, rel: str) -> list[_Import]:
        found = []
        for node in ast.walk(self.trees.get(rel, ast.Module(body=[], type_ignores=[]))):
            if isinstance(node, ast.ImportFrom):
                base = self._absolute(rel, node)
                if not (base == self.package or base.startswith(self.package + ".")):
                    if base.split(".", 1)[0] == self.top:
                        found.append(_Import(node, [], None, f"the framework's {base}, outside the package"))
                    elif node.level:
                        found.append(
                            _Import(node, [], None, f"a relative import out of the package ({base})")
                        )
                    continue
                modules, names, problem = [], False, ""
                for alias in node.names:
                    whole = self.by_module.get(f"{base}.{alias.name}")
                    if whole is None:
                        names = True
                    elif _is_package(whole):
                        problem = f"the subpackage {base}.{alias.name} imported whole"
                    else:
                        modules.append((alias.name, whole))
                if names and base not in self.by_module:
                    problem = problem or f"no module {base} in the package"
                found.append(_Import(node, modules, self.by_module.get(base) if names else None, problem))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    inside = alias.name == self.package or alias.name.startswith(self.package + ".")
                    if not inside and alias.name.split(".", 1)[0] != self.top:
                        continue
                    whole = self.by_module.get(alias.name)
                    if not inside:
                        problem = f"the framework's {alias.name}, outside the package"
                    elif len(node.names) > 1:
                        problem = "several modules in one statement"
                    elif whole is None or _is_package(whole):
                        problem = f"{alias.name} is no module of the package"
                    elif not alias.asname:
                        problem = "a module imported by its full name (write `from ... import`)"
                    else:
                        found.append(_Import(node, [(alias.name, whole)], None))
                        continue
                    found.append(_Import(node, [], None, problem))
        return found

    def reached(self, entries: list[str]) -> tuple[list[str], dict[str, set[str]]]:
        """The files the entries reach, entries first then in the order found; who imports each file."""
        importers: dict[str, set[str]] = {}
        for rel in self.trees:
            for imp in self.imports(rel):
                for target in [w for _, w in imp.modules] + ([imp.base] if imp.base else []):
                    importers.setdefault(target, set()).add(rel)
        order, todo = [], list(entries)
        while todo:
            rel = todo.pop(0)
            if rel in order:
                continue
            order.append(rel)
            for imp in self.imports(rel):
                todo += [w for _, w in imp.modules] + ([imp.base] if imp.base else [])
        return order, importers


def _flat_names(
    reached: list[str], renames: dict[str, str], added: set[str], package_name: str
) -> dict[str, str]:
    """A flat file name a module: renames first, then the file's own name, then parent directories in front of
    each name two modules share."""
    for rel, name in renames.items():
        if rel not in reached:
            raise CarryError(f"renames: {rel} is not a carried file")
        if (
            not _IDENTIFIER.fullmatch(name.removesuffix(".py"))
            or not name.endswith(".py")
            or name == "__init__.py"
        ):
            raise CarryError(f"renames: {name!r} is not a file name AKLR takes (<identifier>.py)")
    names: dict[str, str] = {}
    for rel in reached:
        if rel in renames:
            names[rel] = renames[rel]
            continue
        parts = PurePosixPath(rel).parts
        if parts[-1] == "__init__.py":
            parts = (package_name, *parts[:-1]) if len(parts) == 1 else parts[:-1]
            parts = (*parts[:-1], parts[-1] + ".py")
        names[rel] = parts[-1]

    def full(rel: str) -> list[str]:
        parts = list(PurePosixPath(rel).with_suffix("").parts)
        return [package_name, *(parts[:-1] if parts[-1] == "__init__" else parts)]

    depth = {rel: 1 for rel in reached if rel not in renames}
    for _ in range(16):
        taken: dict[str, list[str]] = {}
        for rel, name in names.items():
            taken.setdefault(name, []).append(rel)
        clashes = [rels for name, rels in taken.items() if len(rels) > 1 or name in added]
        if not clashes:
            return names
        grew = False
        for rels in clashes:
            for rel in rels:
                if rel in depth and depth[rel] < len(full(rel)):
                    depth[rel] += 1
                    names[rel] = "_".join(full(rel)[-depth[rel] :]) + ".py"
                    grew = True
        if not grew:
            break
    clash = sorted({n for n in names.values() if list(names.values()).count(n) > 1 or n in added})
    raise CarryError(f"two carried files keep one name ({', '.join(clash)}): name them in renames")


def _offsets(text: str) -> list[int]:
    starts, total = [0], 0
    for line in text.splitlines(keepends=True):
        total += len(line)
        starts.append(total)
    return starts


def _char(text: str, starts: list[int], lineno: int, col: int) -> int:
    """The character offset of (line, byte column)."""
    line = text[starts[lineno - 1] : starts[lineno]]
    return starts[lineno - 1] + len(line.encode()[:col].decode(errors="ignore"))


def _rewrite_imports(tree: _Tree, rel: str, names: dict[str, str]) -> tuple[str, bool, list[str]]:
    """The file's text with its package imports from the one directory: (text, whether any changed, imports of
    the framework left, as file:line `statement`)."""
    text = tree.files[rel]
    starts = _offsets(text)
    edits: list[tuple[int, int, str]] = []
    left = []
    for imp in tree.imports(rel):
        node = imp.node
        start = _char(text, starts, node.lineno, node.col_offset)
        end = _char(text, starts, node.end_lineno, node.end_col_offset)
        segment = text[start:end]
        if imp.problem:
            left.append(f"{rel}:{node.lineno} `{ast.unparse(node)}`: {imp.problem}")
            continue
        indent = " " * node.col_offset
        if isinstance(node, ast.Import):
            alias = node.names[0]
            stem = names[imp.modules[0][1]].removesuffix(".py")
            edits.append(
                (
                    start,
                    end,
                    f"from . import {stem}" + ("" if stem == alias.asname else f" as {alias.asname}"),
                )
            )
            continue
        whole = {alias: names[w].removesuffix(".py") for alias, w in imp.modules}
        match = _FROM.match(segment)
        if match is None:  # pragma: no cover - ast and the text disagree
            raise CarryError(f"{rel}:{node.lineno}: cannot read `{segment[:60]}`")
        if imp.base and not imp.modules:
            edits.append(
                (start + match.start(1), start + match.end(1), "." + names[imp.base].removesuffix(".py"))
            )
        elif not imp.base and all(stem == alias for alias, stem in whole.items()):
            edits.append((start + match.start(1), start + match.end(1), "."))
        else:
            parts = []
            modules = [a for a in node.names if a.name in whole]
            if modules:
                parts.append(
                    "from . import "
                    + ", ".join(
                        whole[a.name]
                        + ("" if (a.asname or a.name) == whole[a.name] else f" as {a.asname or a.name}")
                        for a in modules
                    )
                )
            rest = [a for a in node.names if a.name not in whole]
            if rest:
                parts.append(
                    f"from .{names[imp.base].removesuffix('.py')} import "
                    + ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in rest)
                )
            edits.append((start, end, f"\n{indent}".join(parts)))
    for start, end, new in sorted(edits, reverse=True):
        text = text[:start] + new + text[end:]
    return text, bool(edits), left


# -- the notice
def _leading_comments(text: str) -> tuple[list[str], str]:
    """The file's first comment lines (its licence and origins) and the rest of it."""
    lines = text.splitlines(keepends=True)
    i = 0
    while i < len(lines) and (lines[i].startswith("#") or not lines[i].strip()):
        i += 1
    head = [line.rstrip("\n") for line in lines[:i]]
    while head and not head[-1].strip():
        head.pop()
    return head, "".join(lines[i:])


def _wrap(prefix: str, text: str, width: int = 110) -> list[str]:
    return textwrap.wrap(text, width, initial_indent=prefix, subsequent_indent="# ") or [prefix.rstrip()]


def _notice(origin: dict, where: str, changes: list[str], target: str) -> list[str]:
    licence = origin.get("license", "")
    release = f" ({origin['version']})" if origin.get("version") else ""
    at = f" at {origin['commit'][:12]}{release}" if origin.get("commit") else release
    lines = [
        "#",
        f"# Copyright (c) {origin['year']}, {origin['modified_by'].rstrip('.')}. All rights reserved.",
        "#",
        f"# Adapted from {origin['project']}"
        + (f" ({origin['repository']})" if origin.get("repository") else ""),
        *_wrap("# Source: ", f"{where}{at}"),
        f"# Modified by {origin['modified_by']} for the AKLR project.",
    ]
    purpose = f"for {target}" if target else "for AKLR"
    if changes:
        lines += _wrap("# ", f"Modified {purpose}: " + "; ".join(changes))
    else:
        lines.append(f"# Carried unchanged {purpose}")
    if licence in _LICENCES:
        lines += [
            "#",
            f"# This file is distributed under {_LICENCES[licence]},",
            "# not the MIT license that covers the rest of AKLR (see LICENSE).",
        ]
    elif licence and licence != "MIT":
        lines += [
            "#",
            f"# This file is distributed under its own licence ({licence}), not AKLR's MIT license.",
        ]
    return lines


def _with_notice(text: str, origin: dict, where: str, changes: list[str], target: str) -> str:
    head, rest = _leading_comments(text)
    licence = origin.get("license", "")
    own = next(
        (
            line.split("SPDX-License-Identifier:", 1)[1].strip()
            for line in head
            if "SPDX-License-Identifier:" in line
        ),
        "",
    )
    if own:
        # a file under its own licence keeps it, whatever the repository's (aiter's FlyDSL MoE files are Apache-2.0)
        origin = {**origin, "license": own}
    elif licence:
        head = [f"# SPDX-License-Identifier: {licence}", *head]
    body = rest.rstrip("\n") + "\n" if rest.strip() else ""
    return "\n".join([*head, *_notice(origin, where, changes, target)]) + "\n" + body


def _summary(r: Replacement) -> str:
    """A replacement's line in a notice: its `why`, else its first changed line."""
    if r.why:
        return r.why.rstrip(".")
    first = next((line.strip() for line in r.old.splitlines() if line.strip()), r.old.strip())
    return f"`{first[:60]}` replaced"


# -- the carry
def _origin(source: Source, spec: Spec, package_rel: str) -> dict:
    origin = {"project": source.package, "repository": "", "license": "", "commit": "", "version": ""}
    origin["version"] = source.version() or ""
    origin["commit"] = source.commit() or ""
    try:
        url = subprocess.run(
            ["git", "-C", str(source.root), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        url = ""
    origin["repository"] = url.removesuffix(".git") if url.startswith("https://") else ""
    origin.update({k: v for k, v in spec.origin.items() if v not in (None, "")})
    origin.setdefault("modified_by", "Advanced Micro Devices, Inc.")
    origin.setdefault("year", datetime.date.today().year)
    origin["package"] = package_rel
    return origin


def _added(source: Source, spec: Spec, name: str, how: dict) -> tuple[str, str]:
    """An added file's text and where it comes from."""
    if "file" in how:
        path = spec.base / how["file"]
        return path.read_text(), ""
    if "carry" in how:
        from .carry import bundle

        wanted = []
        for dotted in [how["carry"]] if isinstance(how["carry"], str) else how["carry"]:
            module, _, name_ = dotted.rpartition(".")
            if source.path_of(module) is None:
                raise CarryError(f"add {name}: no module {module} in {source.root}")
            wanted.append((module, name_))
        carried = bundle(source, wanted, "", "")
        missing = [n for n in carried.notes if "not found to carry" in n]
        if missing:
            raise CarryError(f"add {name}: {'; '.join(missing)}")
        text = "\n".join(line.rstrip() for line in carried.text.strip("\n").splitlines()) + "\n"
        where = ", ".join(
            f"{source.path_of(m).relative_to(source.root).as_posix()} ({', '.join(n for mm, n in wanted if mm == m)})"
            for m in dict.fromkeys(m for m, _ in wanted)
        )
        return text, where
    raise CarryError(f"add {name}: neither `file` nor `carry`")


def flatten(package_dir: Path, spec: Spec) -> Flat:
    root, top = _source_root(package_dir)
    package_dir = package_dir.resolve()
    source = Source(root, top)
    package = source.module_of(package_dir / "__init__.py")
    package_rel = package_dir.relative_to(root).as_posix()
    origin = _origin(source, spec, package_rel)
    files = {p.relative_to(package_dir).as_posix(): source.text(p) for p in sorted(package_dir.rglob("*.py"))}
    entries = []
    for e in spec.entries:
        rel = e if e.endswith(".py") else e.removeprefix(package + ".").replace(".", "/") + ".py"
        if rel not in files:
            raise CarryError(f"entry {e}: no {rel} in {package_dir}")
        entries.append(rel)
    if not entries:
        raise CarryError("no entry: name the modules the kernel starts from (--entry, or the spec's entries)")
    added, added_from = {}, {}
    for name, how in sorted(spec.add.items()):
        if not _IDENTIFIER.fullmatch(name.removesuffix(".py")) or not name.endswith(".py"):
            raise CarryError(f"add {name}: not a file name AKLR takes (<identifier>.py)")
        if name in files:
            raise CarryError(f"add {name}: the package has a {name} at its top")
        added[name], added_from[name] = _added(source, spec, name, how)
    original = dict(files)
    # the replacements, on the files as the package has them (an added file by its name)
    texts = {**files, **added}
    hits, errors = [], []
    for i, r in enumerate(spec.replacements, 1):
        if r.file not in texts:
            errors.append(f"replacement {i} ({r.file}): no such file in the package")
            continue
        found = texts[r.file].count(r.old)
        hits.append({"file": r.file, "count": r.count, "found": found, "why": _summary(r)})
        if found != r.count:
            first = next((line.strip() for line in r.old.splitlines() if line.strip()), "")
            errors.append(
                f"replacement {i} ({r.file}, `{first[:60]}`): {found} matches, the list says {r.count}"
            )
            continue
        texts[r.file] = texts[r.file].replace(r.old, r.new)
    if errors:
        raise CarryError("the replacements do not match the tree:\n  " + "\n  ".join(errors))
    # added files sit at the package's top: a module of it each
    tree = _Tree(package, top, texts)
    if tree.errors:
        raise CarryError("after the replacements:\n  " + "\n  ".join(tree.errors))
    reached, importers = tree.reached(entries + sorted(added))
    before, _ = _Tree(package, top, {**original, **added}).reached(entries + sorted(added))
    dropped: dict[str, str] = {}
    for rel in sorted(files):
        if rel in reached:
            continue
        who = sorted(importers.get(rel, ()))
        if rel in before:
            why = "imported before the replacements, no more after them"
        elif who:
            why = f"imported only by files not carried ({', '.join(who)})"
        elif _is_package(rel):
            why = "a package's __init__: no name of it is imported"
        else:
            why = "imported by no file of the package"
        dropped[rel] = why
    for r in spec.replacements:
        if r.file in dropped:
            raise CarryError(f"a replacement changes {r.file}, which is not carried ({dropped[r.file]})")
    names = _flat_names([r for r in reached if r not in added], spec.renames, set(added), package_dir.name)
    names.update({a: a for a in added})
    out, sources, framework_imports, notes = {}, {}, [], []
    by_file: dict[str, list[str]] = {}
    for r in spec.replacements:
        by_file.setdefault(r.file, [])
        if _summary(r) not in by_file[r.file]:
            by_file[r.file].append(_summary(r))
    for rel in reached:
        text, rewrote, left = _rewrite_imports(tree, rel, names)
        framework_imports += left
        name = names[rel]
        changes = []
        if rel in added:
            if not added_from[rel]:
                out[name] = text.rstrip("\n") + "\n"
                sources[name] = f"{spec.add[rel]['file']} (beside the spec)"
                continue
            changes.append("the definitions it needs carried into one module")
            where = added_from[rel]
        else:
            where = f"{package_rel}/{rel}"
            if name != PurePosixPath(rel).name:
                changes.append(f"named {name} (the package's {rel})")
        if rewrote:
            changes.append("the package's imports made imports from the one directory the sources are in")
        changes += by_file.get(rel, [])
        out[name] = _with_notice(text, origin, where, changes, spec.target)
        sources[name] = where
    return Flat(out, sources, hits, dropped, framework_imports, notes, origin)


def manifest(flat: Flat, entries: list[str]) -> dict:
    return {
        "format": "fk-carry/1",
        "origin": flat.origin,
        "entries": entries,
        "files": [
            {
                "name": name,
                "from": flat.sources[name],
                "lines": text.count("\n"),
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
            for name, text in sorted(flat.files.items())
        ],
        "replacements": flat.hits,
        "dropped": [{"file": f, "why": w} for f, w in sorted(flat.dropped.items())],
        "framework_imports": flat.framework_imports,
        "notes": flat.notes,
    }


def write(flat: Flat, out: Path, manifest_path: Path, entries: list[str], force: bool = False) -> list[str]:
    """The files into `out` and the manifest; a rerun removes what the last one wrote and this one does not.
    A file in `out` the last run did not write is overwritten only with `force`. Returns what was removed."""
    previous = []
    if manifest_path.is_file():
        try:
            previous = [f["name"] for f in json.loads(manifest_path.read_text()).get("files", [])]
        except (ValueError, AttributeError):
            previous = []
    out.mkdir(parents=True, exist_ok=True)
    foreign = [n for n in flat.files if (out / n).exists() and n not in previous]
    if foreign and not force:
        raise CarryError(
            f"{out} already has {', '.join(sorted(foreign))}, not written by a carry (--force overwrites them)"
        )
    removed = []
    for name in previous:
        if name not in flat.files and (out / name).is_file():
            (out / name).unlink()
            removed.append(name)
    for name, text in flat.files.items():
        (out / name).write_text(text)
    manifest_path.write_text(json.dumps(manifest(flat, entries), indent=1) + "\n")
    return removed


def run(args) -> int:
    if args.package is None and args.audit is None:
        print("carry takes --package (with --out) or --audit DIR", file=sys.stderr)
        return 2
    code = 0
    out = args.out
    if args.package is not None:
        if out is None:
            print("carry --package takes --out", file=sys.stderr)
            return 2
        try:
            spec = load_spec(args.replacements, args.entry, args.target)
            flat = flatten(args.package, spec)
            manifest_path = args.manifest or out.parent / f"{out.name}.carry.json"
            removed = write(flat, out, manifest_path, spec.entries, args.force)
        except CarryError as error:
            print(f"carry: {error}", file=sys.stderr)
            return 1
        lines = sum(t.count("\n") for t in flat.files.values())
        print(f"{len(flat.files)} files, {lines} lines into {out} (manifest {manifest_path})")
        for name in sorted(flat.files):
            print(f"  {name:24s} {flat.sources[name]}")
        print(f"replacements: {len(flat.hits)}, every count matched")
        for rel, why in sorted(flat.dropped.items()):
            print(f"  dropped {rel}: {why}")
        for name in removed:
            print(f"  removed {name}: the last carry wrote it, this one does not")
        for line in flat.framework_imports:
            print(f"(!) an import left as written: {line}")
        for note in flat.notes:
            print(f"(!) {note}")
    if args.audit is not None:
        from . import carry_audit

        directory = Path(args.audit) if args.audit else out
        if directory is None:
            print("carry --audit takes a directory, or --package with --out", file=sys.stderr)
            return 2
        findings, notes = carry_audit.audit(directory, args.entry_point, args.contract, args.schema)
        print(carry_audit.render(directory, findings, notes))
        code = 1 if findings else code
    return code
