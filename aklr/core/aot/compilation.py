# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import platform
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from importlib import metadata
from pathlib import Path
from struct import Struct
from typing import TYPE_CHECKING, Any, ClassVar

from aklr.core.common import Registrable
from aklr.core.platform.device import DeviceTarget

if TYPE_CHECKING:
    from aklr.core.contract.op import OpContract

_ELF64_HEADER = Struct("<7s9xHHI28xH10x")
_ELF64_LITTLE_ENDIAN = b"\x7fELF\x02\x01\x01"
_ET_DYN = 3
_ELF_MACHINE = {"x86_64": 62, "aarch64": 183}


class ArtifactError(Exception):
    pass


class CachePolicy:
    caches: ClassVar[Mapping[str, str | None]] = {}
    packages: ClassVar[tuple[str, ...]] = ()
    prefixes: ClassVar[tuple[str, ...]] = ()
    excluded_env: ClassVar[tuple[str, ...]] = ()
    shared_objects: ClassVar[tuple[str, ...]] = ()

    @staticmethod
    def all() -> tuple[type[CachePolicy], ...]:
        return (ExtensionCaches, *(AOTBackend.resolve(name) for name in AOTBackend.names()))

    @classmethod
    def keeps(cls, category: str, parts: tuple[str, ...]) -> bool:
        if parts[-1].endswith(".lock") or any(part.startswith("tmp.pid_") for part in parts):
            return False
        return cls.accepts(category, parts)

    @staticmethod
    def accepts(category: str, parts: tuple[str, ...]) -> bool:
        return True

    @classmethod
    def compatible(cls, category: str, path: Path) -> bool:
        if category not in cls.shared_objects:
            return True
        with path.open("rb") as stream:
            header = stream.read(_ELF64_HEADER.size)
        if len(header) != _ELF64_HEADER.size:
            return False
        ident, kind, machine, version, size = _ELF64_HEADER.unpack(header)
        return (
            ident == _ELF64_LITTLE_ENDIAN
            and kind == _ET_DYN
            and machine == _ELF_MACHINE.get(platform.machine())
            and version == 1
            and size == _ELF64_HEADER.size
        )

    @classmethod
    def select(
        cls, root: Path, files: Mapping[tuple[str, ...], object], groups_only: bool
    ) -> tuple[set[tuple[str, ...]], int]:
        return set(files), 0

    @staticmethod
    def relocate(path: Path, member: str, final: Path) -> bool:
        return False


class ExtensionCaches(CachePolicy):
    caches = {"tilelang": "TILELANG_CACHE_DIR", "tvm-ffi": "TVM_FFI_CACHE_DIR"}
    packages = ("torch", "tilelang", "apache-tvm-ffi")
    prefixes = ("TILELANG_", "TVM_FFI_")
    shared_objects = ("tvm-ffi",)

    @staticmethod
    def accepts(category: str, parts: tuple[str, ...]) -> bool:
        if category == "tilelang":
            return parts[0] != "tmp"
        try:
            major, minor = metadata.version("torch").split(".")[:2]
        except metadata.PackageNotFoundError:
            return False
        return parts == (f"libtorch_c_dlpack_addon_torch{major}{minor}-rocm.so",)


class AOTBackend(Registrable, CachePolicy):
    def __init__(self, target: DeviceTarget) -> None:
        self.check_target(target)
        self.target = target
        self.extra: dict[str, Any] = {}

    @staticmethod
    def check_target(target: DeviceTarget) -> None:
        if not target.is_complete:
            raise ValueError(f"ahead-of-time compilation requires a complete device target, got {target}")

    @staticmethod
    def verify(
        result: CompileOutcome,
        evidence: dict[str, Any],
        replay: Callable[..., tuple[CompileOutcome, dict[str, Any]]],
    ) -> CompileOutcome:
        return replace(result, status="failed", reason=f"{result.backend} does not support replay")


class CompileStatus(StrEnum):
    VERIFIED = "verified"
    COMPILED = "compiled"
    CACHED = "cached"
    FALLBACK = "fallback"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    NOT_STARTED = "not_started"
    SKIPPED = "skipped"
    REQUESTED = "requested"


@dataclass(frozen=True)
class CompileTask:
    key: str
    backend: str
    run: Callable[[AOTBackend], CompileOutcome]
    role: str = ""
    cost: float = 1.0
    heavy: bool = False
    covers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        AOTBackend.resolve(self.backend)


@dataclass(frozen=True)
class CompileRequest:
    """Calls a GPU run will make, for ``compile`` to compile what they reach ahead of it. ``calls`` yields each
    call, named, and makes them in the process it runs in; ``schema`` is that of the AKLR kernel they run, None
    for code outside AKLR, such as an op's Baseline."""

    key: str
    role: str
    calls: Callable[[], Iterable[tuple[str, Callable[[], object]]]]
    schema: OpContract | None = None
    ranks: int = 1
    cost: float = 1.0
    covers: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompileOutcome:
    key: str
    backend: str
    status: CompileStatus
    role: str = ""
    reason: str = ""
    covers: tuple[str, ...] = ()
    written: int = 0
    reused: int = 0
    calls: int = 0
    fallbacks: tuple[str, ...] = ()
    elapsed_secs: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", CompileStatus(self.status))
