# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import ast
import contextlib
import dataclasses
import hashlib
import keyword
from functools import cached_property
from typing import Annotated, Any, Final, Literal, get_args

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from pydantic import (
    AfterValidator,
    Field,
    SerializerFunctionWrapHandler,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from aklr.core.contract.semantics import sorted_key_json
from aklr.core.contract.semantics._frozen_model import FrozenModel
from aklr.core.contract.spec._sources import SourceFile
from aklr.core.platform.device import DeviceTarget

# kernel.language and impls/<language>/: a new language is a code PR first, then a schema PR.
Language = Literal["flydsl", "hip", "hsaco", "triton"]
LANGUAGES: Final = get_args(Language)
# a library a kernel imports beyond torch, named in kernel.requires: a new one is a code PR first,
# with its distribution in aklr/core/platform/toolchain.py. sglang: a kernel whose op exists only in
# a version of sglang (its baseline is that sglang's code) names the versions, so dispatch and each
# CI image's validation take it only where that sglang is installed
Library = Literal["aiter", "mori", "sglang"]
LIBRARIES: Final = get_args(Library)
# each language's source suffixes, the entry file's first
SOURCE_SUFFIXES: Final = {"flydsl": (".py",), "hip": (".hip", ".h"), "hsaco": (".py",), "triton": (".py",)}
# the toolchain each language's kernels need, which kernel.requires names: the language's own, but an
# hsaco kernel needs no compiler, only the HIP that loads its code objects
TOOLCHAINS: Final = {"flydsl": "flydsl", "hip": "hip", "hsaco": "hip", "triton": "triton"}


class KernelSpec(FrozenModel):
    """A schema's ``kernel``. ``sources`` is empty in an export directory and filled by
    the author; ``spec.write_sources`` writes them."""

    language: Language
    # deduplicated and sorted; a target with no known field is a ValueError
    targets: Annotated[
        tuple[DeviceTarget, ...],
        Field(min_length=1),
        AfterValidator(DeviceTarget.normalize_targets),
    ]
    # the versions the kernel needs, by toolchain or library: {"triton": ">=3.8"}; a kernel names
    # its language's toolchain (TOOLCHAINS) and every library its sources import (requires_error)
    requires: dict[Language | Library, str] = {}  # noqa: RUF012
    # who wrote the kernel: a person, team or agent; "": not recorded
    author: str = ""
    # "<path>::<symbol>"
    entry_point: str
    sources: tuple[SourceFile, ...]

    @field_validator("requires")
    @classmethod
    def _check_requires(cls, requires: dict[str, str]) -> dict[str, str]:
        for name, specifier in requires.items():
            with contextlib.suppress(InvalidSpecifier):
                if SpecifierSet(specifier):  # an empty one requires nothing
                    continue
            raise ValueError(f"{name}: {specifier!r} is not a version specifier such as '>=3.8'")
        return requires

    @field_validator("author")
    @classmethod
    def _check_author(cls, author: str) -> str:
        if author != author.strip() or not author.isprintable():
            raise ValueError(f"{author!r} is not one line without surrounding spaces")
        return author

    @field_validator("entry_point")
    @classmethod
    def _check_entry_point(cls, entry_point: str) -> str:
        symbol = entry_point.partition("::")[2]
        if entry_point.count("::") != 1:
            raise ValueError(f"{entry_point!r} is not <path>::<symbol>")
        if not symbol.isidentifier() or keyword.iskeyword(symbol):
            raise ValueError(f"{symbol!r} is not a Python identifier")
        return entry_point

    @field_validator("sources")
    @classmethod
    def _check_sources(cls, sources: tuple[SourceFile, ...]) -> tuple[SourceFile, ...]:
        paths = [s.path for s in sources]
        if paths != sorted(set(paths)):
            raise ValueError(f"paths are not unique and ascending: {paths}")
        return sources

    @model_validator(mode="after")
    def _check_paths(self) -> KernelSpec:
        suffixes = SOURCE_SUFFIXES[self.language]
        paths = {s.path for s in self.sources}
        if foreign := sorted(p for p in paths if not p.endswith(suffixes)):
            raise ValueError(f"paths do not end in {' or '.join(suffixes)}: {foreign}")
        # a Python kernel is one flat package; C++ includes may nest
        if ".py" in suffixes and (nested := sorted(p for p in paths if "/" in p)):
            raise ValueError(f"paths are not single segments: {nested}")
        if not self.entry_file.endswith(suffixes[0]):
            raise ValueError(f"entry_point file {self.entry_file!r} is not a {suffixes[0]}")
        if paths and self.entry_file not in paths:
            raise ValueError(f"entry_point file {self.entry_file!r} is not in sources")
        return self

    @field_serializer("targets")
    def _serialize_targets(self, targets: tuple[DeviceTarget, ...]) -> list[dict[str, str]]:
        return [{k: v for k, v in dataclasses.asdict(t).items() if v is not None} for t in targets]

    @model_serializer(mode="wrap")
    def _omit_empty(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if not self.requires:
            data.pop("requires", None)
        if not self.author:
            data.pop("author", None)
        return data

    @property
    def requires_error(self) -> str | None:
        """Why ``requires`` misses the toolchain the kernel's language needs or a library its
        sources import; None when it names both or there are no sources (a definition)."""
        if not self.sources:
            return None
        imported = {name for s in self.sources if s.path.endswith(".py") for name in _imported(s.content)}
        for name in (TOOLCHAINS[self.language], *sorted(imported.intersection(LIBRARIES))):
            if name not in self.requires:
                return f'kernel.requires names no {name} version, such as {{"{name}": ">=<developed on>"}}'
        return None

    @property
    def entry_file(self) -> str:
        return self.entry_point.partition("::")[0]

    @property
    def entry_symbol(self) -> str:
        return self.entry_point.partition("::")[2]

    def same_kernel(self, other: KernelSpec) -> bool:
        """Equal to ``other`` but perhaps for ``author``, which only records who wrote
        it: validation's test of an unchanged kernel."""
        return self.model_copy(update={"author": ""}) == other.model_copy(update={"author": ""})

    @cached_property
    def content_hash(self) -> str:
        """sha256 of the entry point and the sources, so editing ``targets``, ``requires``
        or ``author`` rebuilds nothing; never in the json."""
        parts: dict[str, Any] = {
            "entry_point": self.entry_point,
            "sources": [[s.path, s.content] for s in self.sources],
        }
        return hashlib.sha256(sorted_key_json(parts).encode()).hexdigest()


def _imported(source: str) -> set[str]:
    """The top-level modules a Python source imports, anywhere in it; none if it does not
    parse (the audit reports that)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.partition(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.partition(".")[0])
    return names
