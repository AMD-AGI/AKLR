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
from aklr.core.contract.locate import committed_schema_paths

__all__ = ["SCHEMA_PATH_PATTERN", "PathKind", "ValidationScope"]

PathKind = Literal["schema_data", "core", "other"]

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
        if schema_paths is not None:
            for path in schema_paths:
                if not path.is_file() or not path.resolve().is_relative_to(root):
                    raise ValueError(f"{path} is not a file in the repository {root}")
            paths = tuple(p.resolve() for p in schema_paths)
        elif is_schema_only:
            changed = (root / p for p, kind in kinds.items() if kind == "schema_data")
            paths = tuple(sorted({*(p for p in changed if p.is_file()), *redeclared}))
        else:
            op_dirs = [p.parent for p in (root / "aklr/plugins").rglob("contract.py")]
            paths = tuple(p for op_dir in sorted(op_dirs) for p in committed_schema_paths(op_dir))
        bench_paths = paths
        if is_schema_only:
            at_base = set(scope.paths_at_schema_roots())
            bench_paths = tuple(p for p in paths if p in redeclared or scope.relative_path(p) not in at_base)
        return replace(scope, schema_paths=paths, bench_paths=bench_paths)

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

    def relative_path(self, path: Path) -> str:
        return Path(path).resolve().relative_to(self.root.resolve()).as_posix()

    def under(self, directory: str, *, inside: bool = True) -> ValidationScope:
        relative = self.relative_path(self.root / directory)
        prefix = "" if relative == "." else relative + "/"
        kept = tuple(p for p in self.schema_paths if self.relative_path(p).startswith(prefix) == inside)
        bench = tuple(p for p in self.bench_paths if p in kept)
        return replace(self, schema_paths=kept, bench_paths=bench)

    def requiring(self, library: str) -> ValidationScope:
        kept = tuple(p for p in self.schema_paths if library in _kernel_requires(p))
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

    def _git(self, *args: str) -> bytes:
        directory = self.root.resolve()
        argv = ["git", "-c", f"safe.directory={directory}", "-C", str(directory), *args]
        try:
            done = subprocess.run(argv, capture_output=True, check=False)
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
        return "other"


def _kernel_requires(path: Path) -> dict[str, str]:
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    kernel = data.get("kernel") if isinstance(data, dict) else None
    requires = kernel.get("requires") if isinstance(kernel, dict) else None
    return requires if isinstance(requires, dict) else {}
