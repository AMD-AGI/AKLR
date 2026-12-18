# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from aklr.core.aot.compilation import AOTBackend, CompileOutcome, CompileTask
from aklr.core.platform.device import DeviceTarget

if TYPE_CHECKING:
    from aklr.core.contract.op import OpContract


class HipBackend(AOTBackend, name="hip"):
    caches = {"aklr-kernels": None}

    @staticmethod
    def accepts(category: str, parts: tuple[str, ...]) -> bool:
        return parts[0] != "build_locks"

    @staticmethod
    def package(schema: OpContract) -> str | None:
        from aklr.core.runtime.builder import HipBuilder

        if schema.kernel is None or not HipBuilder().can_build(schema):
            return None
        return f"aklr_hip_{schema.kernel.content_hash[:16]}"

    @classmethod
    def task(cls, schema: OpContract, *, role: str = "", **metadata: Any) -> CompileTask:
        package = cls.package(schema)
        if package is None:
            raise ValueError(f"{schema.name} is not a hip kernel")
        run = partial(cls.compile, schema=schema, role=role)
        return CompileTask(package, cls.name, run, role=role, **metadata)

    def compile(self, schema: OpContract, *, role: str = "") -> CompileOutcome:
        from aklr.core.jit import hip_extension
        from aklr.core.runtime.builder.builder import get_build_cache_path

        package = self.package(schema)
        if package is None or schema.kernel is None:
            raise ValueError(f"{schema.name} is not a hip kernel")
        if not DeviceTarget.matches_target(self.target, schema.kernel.targets):
            targets = ", ".join(map(str, schema.kernel.targets))
            raise ValueError(f"{schema.name} is for {targets}, not {self.target}")
        build_path = get_build_cache_path() / "hip" / package
        before = (
            {path: path.stat().st_mtime_ns for path in build_path.glob("*/built") if path.is_file()}
            if build_path.is_dir()
            else {}
        )
        sources = {source.path: source.content for source in schema.kernel.sources}
        library = hip_extension.load_library(package, sources, build_path, self.target.arch)
        marker = library.with_name("built")
        if not library.is_file():
            raise RuntimeError(f"hip_extension built {package} but no {library}")
        cached = marker in before and marker.stat().st_mtime_ns == before[marker]
        return CompileOutcome(
            package,
            "hip",
            "cached" if cached else "compiled",
            role=role,
            written=0 if cached else 1,
            reused=1 if cached else 0,
        )
