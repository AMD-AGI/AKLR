# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compatibility patches: in-memory fixes AKLR's sglang and vllm plugins apply, with AKLR on, to the code
they serve on."""

from __future__ import annotations

import ast
import importlib.abc
import importlib.machinery
import importlib.util
import inspect
import json
import logging
import pkgutil
import re
import sys
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import Distribution, PackageNotFoundError, distribution
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import unquote, urlparse

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from aklr.core.platform import env

__all__ = [
    "DEFAULT_PRIORITY",
    "DISTRIBUTIONS",
    "FRAMEWORKS",
    "REGISTRY",
    "Installed",
    "Patch",
    "PatchError",
    "PatchRegistry",
    "PatchSkipped",
    "installed",
    "register_patch",
    "rewrite_source",
    "unmet",
]

_LOGGER = logging.getLogger(__name__)

FRAMEWORKS = ("sglang", "vllm")
DEFAULT_PRIORITY = 50
# the distributions an import name may come from, in the order looked up; any other name is its own
DISTRIBUTIONS: dict[str, tuple[str, ...]] = {"aiter": ("amd-aiter", "aiter")}
_COMMIT = re.compile(r"[0-9a-f]{7,40}")
_SPECIFIER_START = ("<", ">", "=", "!", "~")
# where a function rewrite_source returned keeps the source it was compiled from
_SOURCE = "__aklr_compat_source__"

Requires = Mapping[str, str | Sequence[str]] | Sequence[Mapping[str, str | Sequence[str]]]


class PatchError(RuntimeError):
    """The code a patch edits is not the code it knows."""


class PatchSkipped(Exception):  # noqa: N818 (a skip, not an error)
    """A patch has nothing to do: the code it edits already does what it would make it do."""


@dataclass(frozen=True)
class Installed:
    """An installed package, as ``requires`` sees it."""

    name: str
    distribution: str
    version: str
    # the full commit it was installed from (pip's direct_url.json), else the abbreviated one its
    # setuptools_scm version carries (+g<commit>); None when neither says
    commit: str | None
    # its setuptools_scm version says the tree it was built from had changes (.d<date>)
    dirty: bool

    def __str__(self) -> str:
        at = f" at {self.commit[:12]}" if self.commit else ""
        return f"{self.name} {self.version}{at}{' (dirty)' if self.dirty else ''}"


def installed(name: str) -> Installed | None:
    """The package ``import name`` would load, from the distribution it was installed by (``DISTRIBUTIONS``);
    None if there is none, or the module that import finds belongs to no such distribution or to more than one.
    A directory of that name without ``__init__.py`` on ``sys.path`` (a namespace package: sglang's image starts
    in /sgl-workspace, its checkout's root) does not hide the package a later finder loads the name's modules from
    (an editable install's)."""
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is not None and spec.origin is None:
        spec = _package_behind_namespace(name)
    if spec is None or spec.origin is None:
        return None
    origin = Path(spec.origin).resolve()
    owners = []
    for dist_name in DISTRIBUTIONS.get(name, (name,)):
        try:
            dist = distribution(dist_name)
        except PackageNotFoundError:
            continue
        direct = _direct_url(dist)
        if _owns(dist, direct, name, origin):
            owners.append((dist, direct))
    if len(owners) != 1:
        return None
    dist, direct = owners[0]
    commit, dirty = _scm(dist.version)
    vcs_commit = direct.get("vcs_info", {}).get("commit_id")
    return Installed(name, dist.metadata["Name"], dist.version, vcs_commit or commit, dirty)


def _package_behind_namespace(name: str) -> importlib.machinery.ModuleSpec | None:
    """The first package ``name`` with a module of its own that a ``sys.meta_path`` finder offers."""
    for finder in sys.meta_path:
        find = getattr(finder, "find_spec", None)
        if find is None:
            continue
        try:
            spec = find(name, None)
        except (ImportError, ValueError):
            continue
        if spec is not None and spec.origin is not None:
            return spec
    return None


def _direct_url(dist: Distribution) -> dict[str, Any]:
    text = dist.read_text("direct_url.json")
    try:
        return json.loads(text) if text else {}
    except json.JSONDecodeError:
        return {}


def _owns(dist: Distribution, direct: dict[str, Any], name: str, origin: Path) -> bool:
    """Whether ``origin``, the module ``name`` imports, is the one ``dist`` installed: a file its RECORD lists,
    or, without a RECORD, a file under where it would have put ``name``."""
    if direct.get("dir_info", {}).get("editable"):
        root = Path(unquote(urlparse(direct.get("url", "")).path)).resolve()
        return origin.is_relative_to(root)
    files = dist.files
    if files is not None:
        try:
            relative = origin.relative_to(Path(str(dist.locate_file(""))).resolve()).as_posix()
        except ValueError:
            return False
        return any(file.as_posix() == relative for file in files)
    package = Path(str(dist.locate_file(name))).resolve()
    module = Path(str(dist.locate_file(f"{name}.py"))).resolve()
    return origin.is_relative_to(package) or origin == module


def _scm(version: str) -> tuple[str | None, bool]:
    """The abbreviated commit and the dirty mark of a setuptools_scm version (0.1.2.dev3+gabc1234.d20260101)."""
    try:
        local = Version(version).local or ""
    except InvalidVersion:
        return None, False
    parts = local.split(".")
    commit = next((part[1:] for part in parts if part[:1] == "g" and _COMMIT.fullmatch(part[1:])), None)
    return commit, any(re.fullmatch(r"d\d{8}", part) for part in parts)


def _alternatives(requires: Requires) -> tuple[dict[str, tuple[str, ...]], ...]:
    """``requires`` as its mappings, each value a tuple of specs, every spec checked."""
    mappings = [requires] if isinstance(requires, Mapping) else list(requires)
    if not mappings:
        raise ValueError("requires: no mapping")
    normalized = []
    for mapping in mappings:
        entry = {}
        for name, specs in mapping.items():
            specs = (specs,) if isinstance(specs, str) else tuple(specs)
            if not specs:
                raise ValueError(f"requires: {name} has no spec")
            for spec in specs:
                _check_spec(name, spec)
            entry[name] = specs
        normalized.append(entry)
    return tuple(normalized)


def _check_spec(name: str, spec: str) -> None:
    if spec.startswith("@"):
        if not _COMMIT.fullmatch(spec[1:]):
            raise ValueError(
                f"requires: {name} {spec!r} is not @ and a commit of 7 to 40 lowercase hex digits"
            )
        return
    try:
        _specifier(spec)
    except InvalidSpecifier as e:
        raise ValueError(
            f"requires: {name} {spec!r} is neither a release, a PEP 440 range nor @<commit>"
        ) from e


def _specifier(spec: str) -> SpecifierSet:
    return SpecifierSet(spec if spec.startswith(_SPECIFIER_START) else f"=={spec}")


def _matches(package: Installed, spec: str) -> bool:
    if spec.startswith("@"):
        commit, wanted = package.commit, spec[1:]
        return commit is not None and (wanted.startswith(commit) or commit.startswith(wanted))
    try:
        release = Version(package.version)
    except InvalidVersion:
        return False
    return _specifier(spec).contains(release, prereleases=True)


def unmet(requires: Requires, framework: str) -> str | None:
    """Why the installed packages do not meet ``requires`` in a ``framework`` process; None if they do."""
    if framework not in FRAMEWORKS:
        raise ValueError(f"framework {framework!r}: expected one of {FRAMEWORKS}")
    reasons = []
    for mapping in _alternatives(requires):
        reason = _unmet_mapping(mapping, framework)
        if reason is None:
            return None
        reasons.append(reason)
    return "; ".join(reasons)


def _unmet_mapping(mapping: dict[str, tuple[str, ...]], framework: str) -> str | None:
    for name, specs in mapping.items():
        if name in FRAMEWORKS and name != framework:
            return f"for {name}, not {framework}"
        package = installed(name)
        if package is None:
            return f"{name} is not installed"
        if not any(_matches(package, spec) for spec in specs):
            return f"{package} is not {' or '.join(specs)}"
    return None


@dataclass(frozen=True)
class Patch:
    """A registered patch: ``fn`` edits ``module`` once imported, or returns the replacement of ``replace``."""

    id: str
    fn: Callable[[Any], Any]
    requires: tuple[dict[str, tuple[str, ...]], ...]
    module: str | None = None
    replace: str | None = None
    priority: int = DEFAULT_PRIORITY

    @property
    def target(self) -> str:
        return self.module or self.replace or ""


class PatchRegistry:
    """Patches by id, in registration order; ``apply`` runs the ones due in a framework's process."""

    def __init__(self) -> None:
        self._patches: dict[str, Patch] = {}
        self._applied: set[str] = set()

    def register(
        self,
        patch_id: str,
        *,
        requires: Requires,
        module: str | None = None,
        replace: str | None = None,
        priority: int = DEFAULT_PRIORITY,
    ) -> Callable[[Callable], Callable]:
        """Declare the decorated function a patch (see the module's docstring). A later patch of the same
        id replaces the earlier one, with a warning."""
        if (module is None) == (replace is None):
            raise ValueError(f"patch {patch_id}: give exactly one of module= and replace=")
        alternatives = _alternatives(requires)

        def declare(fn: Callable) -> Callable:
            if self._patches.pop(patch_id, None) is not None:
                _LOGGER.warning("aklr compat: patch %s registered again; the later one replaces it", patch_id)
            self._patches[patch_id] = Patch(patch_id, fn, alternatives, module, replace, priority)
            return fn

        return declare

    def patches(self) -> tuple[Patch, ...]:
        """Every patch registered, in registration order."""
        return tuple(self._patches.values())

    def apply(self, framework: str) -> None:
        """Apply, in a ``framework`` process, the patches ``AKLR_COMPAT_PATCHES`` selects whose ``requires``
        the installed packages meet: a ``replace=`` patch now, a ``module=`` patch once its module is
        imported. Once per framework and process: a later call does nothing, unless the earlier one raised,
        when it runs again."""
        if framework in self._applied:
            return
        due = self.due(framework)
        # every module not imported yet waits for its import before any patch runs: a replace= patch's
        # target may import it
        pending: dict[str, list[Patch]] = {}
        for patch in due:
            if patch.module is not None and patch.module not in sys.modules:
                pending.setdefault(patch.module, []).append(patch)
        # the trigger's own copy: it drops a module once patched, and the loop below still skips that module
        trigger = _ImportTrigger(dict(pending)) if pending else None
        if trigger is not None:
            sys.meta_path.insert(0, trigger)
        try:
            for patch in due:
                if patch.module is None:
                    _replace(patch)
                elif patch.module not in pending:
                    _patch_module(sys.modules[patch.module], [patch])
        except BaseException:
            if trigger is not None and trigger in sys.meta_path:
                sys.meta_path.remove(trigger)
            raise
        self._applied.add(framework)

    def due(self, framework: str) -> list[Patch]:
        """The patches, by priority, ``AKLR_COMPAT_PATCHES`` selects whose ``requires`` the installed packages
        meet in a ``framework`` process; the others are logged as skipped."""
        if framework not in FRAMEWORKS:
            raise ValueError(f"framework {framework!r}: expected one of {FRAMEWORKS}")
        selected = self._selected()
        due = []
        for patch in sorted(self._patches.values(), key=lambda p: p.priority):
            if selected is not None and patch.id not in selected:
                _LOGGER.info("aklr compat: skipped %s: not in AKLR_COMPAT_PATCHES", patch.id)
                continue
            reason = unmet(patch.requires, framework)
            if reason is not None:
                _LOGGER.info("aklr compat: skipped %s: %s", patch.id, reason)
                continue
            due.append(patch)
        return due

    def _selected(self) -> frozenset[str] | None:
        value = env.AKLR_COMPAT_PATCHES.strip()
        if value == "all":
            return None
        if value == "none":
            return frozenset()
        ids = frozenset(part.strip() for part in value.split(",") if part.strip())
        if unknown := sorted(ids - self._patches.keys()):
            raise ValueError(f"AKLR_COMPAT_PATCHES={value!r}: no patch {', '.join(unknown)}")
        return ids


def _run(patch: Patch, call: Callable[[], Any]) -> tuple[bool, Any]:
    """Run one patch: whether it applied, and what it returned. A failure is logged and skipped, or raised
    under ``AKLR_COMPAT_PATCHES_STRICT``."""
    try:
        result = call()
    except PatchSkipped as e:
        _LOGGER.info("aklr compat: skipped %s: %s", patch.id, e)
        return False, None
    except Exception:
        if env.AKLR_COMPAT_PATCHES_STRICT:
            raise
        _LOGGER.exception("aklr compat: %s failed on %s and is not applied", patch.id, patch.target)
        return False, None
    # a warning, so that the line shows at any framework log level
    _LOGGER.warning("aklr compat: applied [%d] %s on %s", patch.priority, patch.id, patch.target)
    return True, result


def _patch_module(module: ModuleType, patches: list[Patch]) -> None:
    for patch in patches:
        _run(patch, lambda patch=patch: patch.fn(module))


def _replace(patch: Patch) -> None:
    owner_name, _, attribute = patch.target.rpartition(".")
    try:
        owner = pkgutil.resolve_name(owner_name)
        original = getattr(owner, attribute)
    except Exception as e:
        if env.AKLR_COMPAT_PATCHES_STRICT:
            raise PatchError(f"{patch.target} is not there for {patch.id}") from e
        _LOGGER.exception("aklr compat: %s is not there; not applied: %s", patch.target, patch.id)
        return
    applied, replacement = _run(patch, lambda: patch.fn(original))
    if applied and replacement is not original:
        setattr(owner, attribute, replacement)


class _ImportTrigger(importlib.abc.MetaPathFinder):
    """Runs a module's patches right after the module first executes; leaves ``sys.meta_path`` once
    every module it waits for has been patched. A module whose patch raised (strict) is waited for again."""

    def __init__(self, pending: dict[str, list[Patch]]) -> None:
        self._pending = pending

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        patches = self._pending.get(fullname)
        if patches is None:
            return None
        # only the finders after this one: two triggers waiting for one module would otherwise ask each other
        finders = sys.meta_path
        if self in finders:
            finders = finders[finders.index(self) + 1 :]
        for finder in finders:
            find = getattr(finder, "find_spec", None)
            if finder is self or find is None:
                continue
            spec = find(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        spec.loader = _PatchingLoader(spec.loader, lambda module: self._patch(fullname, module))
        return spec

    def _patch(self, fullname: str, module: ModuleType) -> None:
        patches = self._pending.get(fullname)
        if patches is None:
            return
        _patch_module(module, patches)
        del self._pending[fullname]
        if not self._pending and self in sys.meta_path:
            sys.meta_path.remove(self)


class _PatchingLoader:
    """One spec's loader, its module patched once executed; the loader it wraps, which other modules may share,
    is left as it is."""

    def __init__(self, loader: Any, patch: Callable[[ModuleType], None]) -> None:
        self._loader = loader
        self._patch = patch

    def create_module(self, spec: Any) -> ModuleType | None:
        create = getattr(self._loader, "create_module", None)
        return create(spec) if create is not None else None

    def exec_module(self, module: ModuleType) -> None:
        self._loader.exec_module(module)
        self._patch(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)


def rewrite_source(func: Callable, old: str, new: str) -> Callable:
    """``func`` recompiled from its source with ``old``, found exactly once, replaced by ``new``, in its own
    module's globals and, for a method, its class's name, so its private names mangle as they did; its line
    numbers kept up to the edit. A function an earlier ``rewrite_source`` returned is edited from the source it
    was compiled from. ``PatchSkipped`` if its source already holds ``new`` (``new`` not part of ``old``),
    ``PatchError`` if ``old`` is not there once or the function closes over variables."""
    name = f"{func.__module__}.{func.__qualname__}"
    source = getattr(func, _SOURCE, None) or inspect.getsource(func)
    # a new that is part of old is in the unedited source too
    if new not in old and new in source:
        raise PatchSkipped(f"{name} already holds the edit")
    if (count := source.count(old)) != 1:
        raise PatchError(f"{name}: the code to replace is there {count} times, not once")
    if func.__code__.co_freevars:
        raise PatchError(
            f"{name} closes over {', '.join(func.__code__.co_freevars)}; it cannot be recompiled"
        )
    edited = source.replace(old, new)
    scopes = func.__qualname__.split(".")[:-1]
    owner = scopes[-1] if scopes and scopes[-1] != "<locals>" else None
    body = textwrap.dedent(edited)
    if owner is not None:
        # compiled in a class of its class's name, the source's private names (self.__x) mangle as they did
        body = f"class {owner}:\n{textwrap.indent(body, '    ')}"
    tree = ast.parse(body)
    ast.increment_lineno(tree, func.__code__.co_firstlineno - (2 if owner is not None else 1))
    namespace: dict[str, Any] = {}
    exec(compile(tree, inspect.getsourcefile(func) or name, "exec"), func.__globals__, namespace)  # noqa: S102
    rewritten = vars(namespace[owner])[func.__name__] if owner is not None else namespace[func.__name__]
    rewritten.__qualname__ = func.__qualname__
    setattr(rewritten, _SOURCE, edited)
    return rewritten


REGISTRY = PatchRegistry()
register_patch = REGISTRY.register
