# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import hashlib
import json
import re
from dataclasses import dataclass, fields
from pathlib import PurePosixPath
from typing import Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet

from aklr.core.operator import DistOperator, Operator, Workload
from aklr.core.platform.device import Arch

# each also what its kernels must name a version of in requires
LANGUAGES = ("triton", "flydsl", "hip", "asm")
# those that compile as a kernel runs, so that only its author can tell what is to be compiled ahead
PRECOMPILED_LANGUAGES = ("triton", "flydsl")


@dataclass(frozen=True, kw_only=True)
class Kernel:
    """A task and its answer: which operator, which workloads it takes, which GPU architecture it runs on,
    the code an agent wrote for it, and who answers for that code. One JSON file each, impls/<arch>/<id>.json;
    its results are kept apart, a file per machine they were measured on,
    results/<arch>/<machine>/<id>.results.json.
    """

    id: str  # 8 hex digits, the file's name; not in JSON
    operator: str  # source.name@version
    description: str
    authors: tuple[str, ...]  # GitHub user names, told of what is found wrong with it; none if not known
    arch: str  # one of Arch, such as gfx950
    workloads: tuple[Workload, ...]
    language: str
    requires: dict[str, str]  # library -> version specifier, such as {"triton": ">=3.8"}
    entry: str  # file::function, called as the operator's function is
    sources: dict[str, str]  # file -> source
    # file::function, called as entry is, that compiles what entry launches; None: not compiled ahead
    precompile: str | None = None

    @classmethod
    def from_json(cls, kernel_id: str, operator: type[Operator], data: dict[str, Any]) -> "Kernel":
        """A kernel from JSON, every field checked. Whoever reads the file adds its path to what is raised."""
        if not re.fullmatch(r"[0-9a-f]{8}", kernel_id):
            raise ValueError(f"id {kernel_id!r} is not 8 hex digits")
        unknown = set(data) - {field.name for field in fields(cls) if field.name != "id"}
        if unknown:
            raise ValueError(f"a kernel has no {sorted(unknown)}")
        if data["operator"] != operator.name:
            raise ValueError(f"a kernel of {data['operator']}, not {operator.name}")
        authors = data["authors"]
        if not isinstance(authors, list) or not all(isinstance(author, str) for author in authors):
            raise ValueError(f"authors {authors!r} is not a list of GitHub user names")
        kernel = cls(
            id=kernel_id,
            operator=operator.name,
            description=data["description"],
            authors=tuple(authors),
            arch=data["arch"],
            workloads=tuple(operator.workload_from_json(workload) for workload in data["workloads"]),
            language=data["language"],
            requires=data["requires"],
            entry=data["entry"],
            sources=data["sources"],
            precompile=data.get("precompile"),
        )
        if not kernel.description:
            raise ValueError("the description is empty")
        if kernel.arch not in list(Arch):
            raise ValueError(f"arch {kernel.arch!r} is none AKLR knows: {', '.join(Arch)}")
        if not kernel.workloads:
            raise ValueError("no workload")
        if kernel.language not in LANGUAGES:
            raise ValueError(f"language {kernel.language!r} is not one of {LANGUAGES}")
        if kernel.language not in kernel.requires:
            raise ValueError(f"requires names no {kernel.language} version")
        for name, specifier in kernel.requires.items():
            try:
                SpecifierSet(specifier)
            except InvalidSpecifier:
                raise ValueError(f"requires {name}: {specifier!r} is not a version specifier") from None
        _check_sources(kernel)
        if kernel.precompile is not None:
            if kernel.language not in PRECOMPILED_LANGUAGES:
                raise ValueError(f"precompile is for {PRECOMPILED_LANGUAGES}, not {kernel.language}")
            if issubclass(operator, DistOperator):
                raise ValueError("precompile is not for the kernel of an operator several GPUs compute")
        return kernel

    def to_json(self) -> dict[str, Any]:
        precompile = {} if self.precompile is None else {"precompile": self.precompile}
        return {
            "operator": self.operator,
            "description": self.description,
            "authors": list(self.authors),
            "arch": self.arch,
            "workloads": [workload.to_json() for workload in self.workloads],
            "language": self.language,
            "requires": self.requires,
            "entry": self.entry,
            **precompile,
            "sources": self.sources,
        }

    def code_hash(self) -> str:
        """sha256 of the kernel's code, its workloads left out: adding one keeps the others' results. So is
        precompile, which changes nothing of a call. Results are checked against it, and build names its
        directory after it.
        """
        code = json.dumps([self.language, self.requires, self.entry, self.sources], sort_keys=True)
        return hashlib.sha256(code.encode()).hexdigest()


def _check_sources(kernel: Kernel) -> None:
    """Raises unless the entry, and precompile where there is one, is file::function of a file among the
    sources, the entry's of the kind its language builds from, and every source is within the kernel.
    """
    for field, named in (("entry", kernel.entry), ("precompile", kernel.precompile)):
        if named is not None:
            file, _, function = named.partition("::")
            if file not in kernel.sources or not function.isidentifier():
                raise ValueError(f"{field} {named!r} is not file::function of a file among the sources")
    file = kernel.entry.partition("::")[0]
    if kernel.language == "hip" and not file.endswith(".hip"):
        raise ValueError(f"entry {kernel.entry!r} is not in a .hip file: a hip kernel's others are headers")
    if kernel.language == "asm":
        if not file.endswith(".py"):
            raise ValueError(f"entry {kernel.entry!r} is not in a .py file, which launches the assembly")
        if not any(path.endswith(".s") for path in kernel.sources):
            raise ValueError("an asm kernel with no .s file among its sources")
    for path in map(PurePosixPath, kernel.sources):
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"source {path} is outside the kernel")
