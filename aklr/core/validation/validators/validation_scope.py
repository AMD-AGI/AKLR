# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import functools
import json
import os
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Literal

from aklr.core.contract import locate, spec
from aklr.core.contract.locate import committed_schema_paths, schema_op_dir
from aklr.core.validation import traces

__all__ = ["SCHEMA_PATH_PATTERN", "PathKind", "ValidationScope", "schema_weight"]

PathKind = Literal["schema_data", "core", "trace", "other"]

SCHEMA_PATH_PATTERN: Final = re.compile(locate.REPOSITORY_SCHEMA_PATH_PATTERN)
_DECLARATIONS: Final = ("reference.py", "baseline.py")
_PLUGIN_MODULE: Final = re.compile(r"\baklr\.plugins(?:\.\w+)+")
_DECLARATION_MODULE: Final = re.compile(r"\baklr\.plugins(?:\.\w+)+\.(?:reference|baseline)\b")


@dataclass(frozen=True)
class ValidationScope:
    root: Path
    head_sha: str
    base_sha: str | None
    schema_paths: tuple[Path, ...]
    bench_paths: tuple[Path, ...]

    @classmethod
    def of_working_tree(cls, base: str | None, schema_paths: Sequence[Path] | None) -> ValidationScope:
        working_directory = cls(Path.cwd(), "", None, (), ())
        stdout = working_directory._git("rev-parse", "--show-toplevel")
        root = Path(os.fsdecode(stdout.rstrip(b"\n"))).resolve()
        scope = cls(root, "", None, (), ())
        head_sha = scope._git("rev-parse", "--verify", "HEAD^{commit}")
        base_sha = scope._git("merge-base", base, "HEAD") if base else None
        scope = replace(
            scope,
            head_sha=head_sha.decode().strip(),
            base_sha=None if base_sha is None else base_sha.decode().strip(),
        )
        kinds = {p: scope.path_kind(p) for p in scope.changed_paths()}
        is_schema_only = scope.base_sha is not None and "core" not in kinds.values()
        redeclared = scope._redeclared_schema_paths(
            {p for p, kind in kinds.items() if kind == "other" and p.startswith("aklr/plugins/")}
        )
        traced = scope._traced_schema_paths(kinds) if is_schema_only and "trace" in kinds.values() else ()
        if schema_paths is not None:
            for path in schema_paths:
                if not path.is_file() or not path.resolve().is_relative_to(root):
                    raise ValueError(f"{path} is not a file in the repository {root}")
            paths = tuple(p.resolve() for p in schema_paths)
        elif is_schema_only:
            changed = (root / p for p, kind in kinds.items() if kind == "schema_data")
            paths = tuple(sorted({*(p for p in changed if p.is_file()), *redeclared, *traced}))
        else:
            paths = _all_schema_paths(root)
        bench_paths = paths
        if is_schema_only:
            at_base = set(scope.paths_at_schema_roots())
            bench_paths = tuple(
                p for p in paths if p in redeclared or p in traced or scope.relative_path(p) not in at_base
            )
        return replace(scope, schema_paths=paths, bench_paths=bench_paths)

    def shard(self, index: int, count: int) -> ValidationScope:
        if not 0 <= index < count:
            raise ValueError(f"shard {index} is not one of {count} shards")
        bench_paths = set(self.bench_paths)
        weights = {path: schema_weight(path) if path in bench_paths else 0 for path in self.schema_paths}
        loads = [0] * count
        shards: list[set[Path]] = [set() for _ in range(count)]
        for path in sorted(weights, key=lambda path: (-weights[path], path)):
            lightest = min(range(count), key=lambda shard: (loads[shard], shard))
            loads[lightest] += weights[path]
            shards[lightest].add(path)
        chosen = shards[index]
        return replace(
            self,
            schema_paths=tuple(path for path in self.schema_paths if path in chosen),
            bench_paths=tuple(path for path in self.bench_paths if path in chosen),
        )

    def _redeclared_schema_paths(self, changed: set[str]) -> set[Path]:
        if not changed:
            return set()
        op_dirs = [p.parent for p in (self.root / "aklr/plugins").rglob("contract.py")]
        return {
            schema
            for op_dir in op_dirs
            if any(self._declares_through(op_dir / name, changed, set()) for name in _DECLARATIONS)
            or any(self._declares_through(p, changed, set()) for p in self._declarations_of(op_dir))
            for schema in committed_schema_paths(op_dir)
        }

    def _declarations_of(self, op_dir: Path) -> list[Path]:
        contract = op_dir / "contract.py"
        if not contract.is_file():
            return []
        modules = _DECLARATION_MODULE.findall(contract.read_text(encoding="utf-8", errors="replace"))
        return [self.root / f"{module.replace('.', '/')}.py" for module in modules]

    def _declares_through(self, file: Path, changed: set[str], seen: set[Path]) -> bool:
        if file.relative_to(self.root).as_posix() in changed:
            return True
        if file in seen or not file.is_file():
            return False
        seen.add(file)
        text = file.read_text(encoding="utf-8", errors="replace")
        directory = file.parent.relative_to(self.root).as_posix()
        for path in changed:
            parent, _, name = path.rpartition("/")
            if parent == directory and (f'"{name}"' in text or f"'{name}'" in text):
                return True
        return any(
            self._declares_through(self.root / f"{module.replace('.', '/')}.py", changed, seen)
            for module in _PLUGIN_MODULE.findall(text)
        )

    def _traced_schema_paths(self, changed: Sequence[str]) -> tuple[Path, ...]:
        listing = traces.LISTING
        base_text = self.text_at_base(listing) if listing in self.paths_at_base(traces.DIRECTORY) else None
        names = traces.changed_schemas(self.root, changed, base_text)
        adapters = {self.root / p for p in changed if traces.is_adapter(p)}
        listed = traces.schemas(self.root)
        return tuple(
            p
            for p in _all_schema_paths(self.root)
            if p.parent.name in names
            or (p.parent.name in listed and schema_op_dir(p) / traces.ADAPTER in adapters)
        )

    def relative_path(self, path: Path) -> str:
        return Path(path).resolve().relative_to(self.root.resolve()).as_posix()

    def under(self, directory: str, *, inside: bool = True) -> ValidationScope:
        relative = self.relative_path(self.root / directory)
        prefix = "" if relative == "." else relative + "/"
        kept = tuple(p for p in self.schema_paths if self.relative_path(p).startswith(prefix) == inside)
        bench = tuple(p for p in self.bench_paths if p in kept)
        return replace(self, schema_paths=kept, bench_paths=bench)

    def changed_paths(self) -> tuple[str, ...]:
        if self.base_sha is None:
            return ()
        diff = self._git(
            "diff", "--name-only", "--no-renames", "--ignore-submodules=dirty", "-z",
            self.base_sha, "--",
        )  # fmt: skip
        untracked = self._git("ls-files", "--others", "--exclude-standard", "-z")
        paths = (diff + untracked).split(b"\0")
        return tuple(sorted({os.fsdecode(p) for p in paths if p}))

    def paths_at_schema_roots(self) -> tuple[str, ...]:
        return tuple(p for d in locate.SCHEMA_ROOTS for p in self.paths_at_base(d))

    def paths_at_base(self, directory: str) -> tuple[str, ...]:
        if self.base_sha is None:
            return ()
        stdout = self._git("ls-tree", "-r", "--name-only", "-z", self.base_sha, "--", directory)
        return tuple(sorted(os.fsdecode(p) for p in stdout.split(b"\0") if p))

    @functools.cached_property
    def is_first_release(self) -> bool:
        return self.base_sha is not None and "schema_data" not in map(
            ValidationScope.path_kind, self.paths_at_schema_roots()
        )

    def text_at_base(self, path: str) -> str:
        if self.base_sha is None:
            raise ValueError(f"no base to read {path} at")
        blob = self._git("cat-file", "blob", f"{self.base_sha}:{path}")
        return blob.decode("utf-8", errors="replace")

    def texts_at_base(self, paths: Sequence[str]) -> dict[str, str]:
        texts = {}
        batched = [p for p in paths if "\n" not in p]
        if self.base_sha is not None and len(batched) > 1:
            try:
                stdout = self._git(
                    "cat-file",
                    "--batch",
                    input=os.fsencode("".join(f"{self.base_sha}:{p}\n" for p in batched)),
                )
            except ValueError:
                stdout = b""
            at = 0
            for path in batched:
                header_end = stdout.find(b"\n", at)
                header = stdout[at:header_end].split(b" ")
                if header_end < 0 or len(header) != 3 or header[1] != b"blob" or not header[2].isdigit():
                    break
                end = header_end + 1 + int(header[2])
                if stdout[end : end + 1] != b"\n":
                    break
                texts[path] = stdout[header_end + 1 : end].decode("utf-8", errors="replace")
                at = end + 1
        return {p: texts[p] if p in texts else self.text_at_base(p) for p in paths}

    def _git(self, *args: str, input: bytes | None = None) -> bytes:
        directory = self.root.resolve()
        argv = ["git", "-c", f"safe.directory={directory}", "-C", str(directory), *args]
        try:
            done = subprocess.run(argv, input=input, capture_output=True, check=False)
        except OSError as e:
            raise ValueError(f"git {' '.join(args)} in {directory} failed: {e}") from e
        if done.returncode:
            stderr = done.stderr.decode(errors="replace").strip()
            raise ValueError(f"git {' '.join(args)} in {directory} failed: {stderr}")
        return done.stdout

    @staticmethod
    def path_kind(path: str) -> PathKind:
        match = SCHEMA_PATH_PATTERN.fullmatch(path)
        is_schema_json = match is not None and match["language"] in spec.LANGUAGES
        if is_schema_json:
            return "schema_data"
        if path == "stack.json" or (path.startswith("aklr/core/") and not path.endswith(".md")):
            return "core"
        if path.startswith(f"{traces.DIRECTORY}/") or traces.is_adapter(path):
            return "trace"
        return "other"


def _all_schema_paths(root: Path) -> tuple[Path, ...]:
    op_dirs = [p.parent for p in (root / "aklr/plugins").rglob("contract.py")]
    return tuple(p for op_dir in sorted(op_dirs) for p in committed_schema_paths(op_dir))


def schema_weight(path: Path) -> int:
    schema = json.loads(path.read_text(encoding="utf-8"))
    kernel = schema.get("kernel") or {}
    return len(schema["workloads"]) if kernel.get("sources") else 0
