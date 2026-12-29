# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import hashlib
import json
import re
from dataclasses import dataclass, fields
from pathlib import PurePosixPath
from typing import Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet

from aklr.core.operator import Operator, Workload
from aklr.core.platform.device import Arch

# each also what its kernels must name a version of in requires
LANGUAGES = ("triton", "flydsl", "hip", "asm")
# how to optimize, and nothing else: macros and includes belong in the sources, where they are checked
COMPILE_FLAG = re.compile(r"-O\w+|-f[\w=.,+-]+|-mllvm -[\w=.,+-]+")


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
    # environment variables it is tested and used under, each one of its operator's env_vars
    env: dict[str, str]
    # file::function, called as entry is, that compiles what entry launches; None: not compiled ahead
    precompile: str | None = None
    compile_flags: tuple[str, ...] = ()  # hip only: given to hipcc after AKLR's own, so they win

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
            compile_flags=_compile_flags(data),
            env=data["env"],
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
        _check_env(kernel, operator)
        return kernel

    def to_json(self) -> dict[str, Any]:
        precompile = {} if self.precompile is None else {"precompile": self.precompile}
        compile_flags = {"compile_flags": list(self.compile_flags)} if self.compile_flags else {}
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
            **compile_flags,
            "env": self.env,
            "sources": self.sources,
        }

    def code_hash(self) -> str:
        """sha256 of the kernel's code, its workloads left out: adding one keeps the others' results. So is
        precompile, which changes nothing of a call; env is in it. Results are checked against it, and build
        names its directory after it.
        """
        code = [self.language, self.requires, self.entry, self.sources, self.env]
        if self.compile_flags:  # only then, so that kernels without keep their hash and results
            code.append(self.compile_flags)
        return hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()


def _compile_flags(data: dict[str, Any]) -> tuple[str, ...]:
    """The compile flags in a kernel's JSON. Raises unless it is a hip kernel's and each is a COMPILE_FLAG."""
    flags = data.get("compile_flags", [])
    if flags and data["language"] != "hip":
        raise ValueError(f"compile_flags are for hip, not {data['language']}")
    if not isinstance(flags, list) or not all(COMPILE_FLAG.fullmatch(str(flag)) for flag in flags):
        raise ValueError(f"compile_flags {flags!r} is not a list of -O, -f and '-mllvm -option' flags")
    return tuple(flags)


def _check_env(kernel: Kernel, operator: type[Operator]) -> None:
    """Raises unless env is of strings, each variable one of the operator's env_vars: not LD_PRELOAD."""
    env = kernel.env
    if not isinstance(env, dict) or not all(isinstance(v, str) for item in env.items() for v in item):
        raise ValueError(f"env {env!r} is not of variables' names and values")
    unknown = sorted(set(env) - set(operator.env_vars))
    if unknown:
        raise ValueError(f"env sets {unknown}, which {operator.name} does not name in env_vars")


def _check_sources(kernel: Kernel) -> None:
    """Raises unless the entry is file::function of a file among the sources, of the kind its language
    builds from, and every source is within the kernel.
    """
    file, _, function = kernel.entry.partition("::")
    if file not in kernel.sources or not function.isidentifier():
        raise ValueError(f"entry {kernel.entry!r} is not file::function of a file among the sources")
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
