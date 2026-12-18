# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from aklr.core.aot.compilation import AOTBackend, ArtifactError, CompileOutcome

if TYPE_CHECKING:
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, CompiledKernel


class TritonBackend(AOTBackend, name="triton"):
    caches = {"triton": "TRITON_CACHE_DIR"}
    packages = ("triton",)
    prefixes = ("TRITON_", "AMDGCN_")

    def gpu_target(self) -> GPUTarget:
        return self.target_for(self.target.arch)

    @staticmethod
    def target_for(arch: str) -> GPUTarget:
        from triton.backends.amd.compiler import HIPOptions
        from triton.backends.compiler import GPUTarget

        options = HIPOptions(arch=arch)
        return GPUTarget("hip", options.arch, options.warp_size)

    @staticmethod
    def accepts(category: str, parts: tuple[str, ...]) -> bool:
        return not parts[-1].endswith(".autotune.json")

    @classmethod
    def select(
        cls, root: Path, files: Mapping[tuple[str, ...], object], groups_only: bool
    ) -> tuple[set[tuple[str, ...]], int]:
        complete, incomplete = _triton_groups(root, files)
        if groups_only:
            named = ((group[0], child) for group, children in complete.items() for child in children)
            return {*complete, *named}, len(incomplete)
        broken = {entry for entry, _ in incomplete}
        entries = {parts[0] for parts in files if len(parts) == 2} - broken
        return {parts for parts in files if parts[0] in entries}, len(broken)

    @staticmethod
    def relocate(path: Path, member: str, final: Path) -> bool:
        if not final.name.startswith("__grp__"):
            return False
        _relocate_triton_group(path, member, final.parent)
        return True

    def source(self, fn: Any, *args: Any, **kwargs: Any) -> tuple[ASTSource, dict[str, Any]]:
        source, options, _ = self.bind(self.gpu_target(), fn, *args, **kwargs)
        return source, options

    @staticmethod
    def bind(
        target: GPUTarget, fn: Any, /, *args: Any, **kwargs: Any
    ) -> tuple[ASTSource, dict[str, Any], dict[str, Any]]:
        from triton import knobs
        from triton.compiler import ASTSource, make_backend
        from triton.runtime.jit import create_function_from_signature, find_paths_if, get_iterable_path

        kwargs["debug"] = kwargs.get("debug", fn.debug) or knobs.runtime.debug
        kwargs["instrumentation_mode"] = knobs.compilation.instrumentation_mode
        backend = make_backend(target)
        binder = create_function_from_signature(fn.signature, fn.params, backend)
        bound_args, specialization, _ = binder(*args, **kwargs)
        options = backend.parse_options(kwargs)
        sigkeys = [param.name for param in fn.params]
        for name in kwargs:
            if name not in options.__dict__ and name not in sigkeys:
                raise KeyError(f"Keyword argument {name} was specified but unrecognised")
        sigvals = [entry[0] for entry in specialization]
        signature = dict(zip(sigkeys, sigvals, strict=True))
        values = list(bound_args.values())
        constexprs = {
            path: get_iterable_path(values, path)
            for path in find_paths_if(sigvals, lambda _, value: value == "constexpr")
        }
        attrvals = ["" if entry[0] == "constexpr" else entry[1] for entry in specialization]
        attrs = {
            path: backend.parse_attr(get_iterable_path(attrvals, path))
            for path in find_paths_if(attrvals, lambda _, value: isinstance(value, str))
        }
        if fn.is_gluon():
            from triton.experimental.gluon._runtime import GluonASTSource

            source = GluonASTSource(fn, signature, constexprs, attrs)
        else:
            source = ASTSource(fn, signature, constexprs, attrs)
        return source, vars(options), bound_args

    @staticmethod
    def compile_source(
        target: GPUTarget, source: ASTSource, options: Mapping[str, object] | None
    ) -> CompiledKernel:
        import triton

        arch = (options or {}).get("arch") or triton.knobs.runtime.override_arch or target.arch
        if arch != target.arch:
            raise ValueError(f"no ahead-of-time compile for {arch}: only for {target.arch}")
        return triton.compile(source, target=target, options=options)

    def compile(
        self, source: ASTSource, *, options: Mapping[str, object] | None = None
    ) -> tuple[CompiledKernel, bool]:
        import triton

        previous = triton.knobs.compilation.listener
        hits: list[bool] = []

        def observe(**event: Any) -> None:
            hits.append(bool(event.get("cache_hit", False)))
            if previous is not None:
                previous(**event)

        triton.knobs.compilation.listener = observe
        try:
            kernel = self.compile_source(self.gpu_target(), source, options)
        finally:
            triton.knobs.compilation.listener = previous
        return kernel, (hits[-1] if hits else False)

    def compile_launch(self, fn: Any, *args: Any, **options: Any) -> CompileOutcome:
        source, compile_options = self.source(fn, *args, **options)
        kernel, cached = self.compile(source, options=compile_options)
        return CompileOutcome(
            kernel.metadata.name,
            "triton",
            "cached" if cached else "compiled",
            written=int(not cached),
            reused=int(cached),
        )


def _triton_groups(
    root: Path, files: Mapping[tuple[str, ...], object]
) -> tuple[dict[tuple[str, ...], list[str]], set[tuple[str, ...]]]:
    complete, incomplete = {}, set()
    for parts in files:
        if not _is_group("triton", parts):
            continue
        group = root.joinpath(*parts)
        try:
            children = _group_children(group.read_bytes(), group, parts)
        except (OSError, ArtifactError):
            incomplete.add(parts)
            continue
        if all((parts[0], child) in files for child in children):
            complete[parts] = children
        else:
            incomplete.add(parts)
    return complete, incomplete


def _group_children(content: bytes, where: object, parts: tuple[str, ...]) -> list[str]:
    entry, own_name = parts
    try:
        children = json.loads(content).get("child_paths")
    except (ValueError, AttributeError) as error:
        raise ArtifactError(f"Triton group {where} is not a JSON object") from error
    if isinstance(children, dict):
        for name, path in children.items():
            if not isinstance(path, str) or PurePosixPath(path).parts[-2:] != (entry, name):
                raise ArtifactError(f"Triton group {where} lists {name!r} at {path!r}, not beside the group")
        children = list(children)
    elif not isinstance(children, list):
        raise ArtifactError(f"Triton group {where} has no child_paths object or list")
    for name in children:
        if not isinstance(name, str) or name in ("", ".", "..") or PurePosixPath(name).name != name:
            raise ArtifactError(f"Triton group {where} lists {name!r}, not a file name")
        if name == own_name:
            raise ArtifactError(f"Triton group {where} names itself")
    if not children:
        raise ArtifactError(f"Triton group {where} names no file")
    return children


def _relocate_triton_group(group: Path, member: str, final_entry: Path) -> None:
    content = group.read_bytes()
    names = _group_children(content, member, (final_entry.name, group.name))
    missing = [name for name in names if not (group.parent / name).is_file()]
    if missing:
        raise ArtifactError(f"Triton group {member} names missing files: {', '.join(missing)}")
    data = json.loads(content)
    if isinstance(data["child_paths"], dict):
        data["child_paths"] = {
            name: str(final_entry / PurePosixPath(path).name) for name, path in data["child_paths"].items()
        }
    group.write_text(json.dumps(data, sort_keys=True))


def _is_group(category: str, parts: tuple[str, ...]) -> bool:
    return category == "triton" and len(parts) == 2 and parts[1].startswith("__grp__")


def _check_triton_groups(staged: list[tuple[str, tuple[str, ...], Path, dict]], archive: Path) -> None:
    held = {(category, *parts) for category, parts, _, _ in staged}
    named = set()
    for category, parts, path, _ in staged:
        if _is_group(category, parts):
            children = _group_children(path.read_bytes(), "/".join((category, *parts)), parts)
            named |= {(category, *parts), *((category, parts[0], child) for child in children)}
    if odd := sorted("/".join(parts) for parts in held ^ named):
        raise ArtifactError(f"{archive} holds other than complete Triton groups: {', '.join(odd)}")
