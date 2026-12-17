# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import importlib
import importlib.util
import os
from collections.abc import Iterable
from pathlib import Path

from aklr.core.aot.compilation import AOTBackend, CompileOutcome, CompileTask


class AiterBackend(AOTBackend, name="aiter"):
    caches = {"aiter-jit": "AITER_JIT_DIR", "aiter-root": "AITER_ROOT_DIR"}
    packages = ("amd-aiter",)
    prefixes = ("AITER_", "CU_NUM")
    excluded_env = ("AITER_MAX_JOBS",)
    shared_objects = ("aiter-root",)

    @staticmethod
    def accepts(category: str, parts: tuple[str, ...]) -> bool:
        if category == "aiter-root":
            return len(parts) == 3 and parts[0] == "build" and parts[2] == "lib.so"
        return (len(parts) == 1 and parts[0].endswith(".so")) or parts[0] == "flydsl_aot"

    @staticmethod
    def _verify_module(name: str, library: Path) -> None:
        from aiter.jit import core

        loaded = core.get_module(name)
        if not library.samefile(loaded.__file__):
            raise RuntimeError(f"aiter loaded {loaded.__file__} instead of {library}")

    @classmethod
    def preparation(cls, tasks: Iterable[CompileTask]) -> CompileTask | None:
        if not any(task.backend in ("aiter", "flydsl") for task in tasks):
            return None
        if importlib.util.find_spec("aiter") is None:
            return None
        return CompileTask("aiter core", cls.name, cls._prepare, role="helper")

    def _prepare(self) -> CompileOutcome:
        from aiter.jit import core

        name = "module_aiter_core"
        self._verify_module(name, Path(core.get_user_jit_dir(), name + core.JIT_LIB_EXT))
        fallbacks: list[str] = []
        try:
            from aiter.aot.flydsl.common import replay_env

            importlib.import_module("aiter.aot.flydsl.dry_run")
            env = replay_env(self.target.arch)
            self.extra["replay_env"] = {
                "set": {name: value for name, value in env.items() if os.environ.get(name) != value},
                "unset": sorted(set(os.environ) - set(env)),
            }
        except ImportError as error:
            fallbacks.append(f"this aiter has no FlyDSL AOT dry run: {error}")
        return CompileOutcome(
            "aiter core",
            "aiter",
            "verified",
            role="helper",
            reason="; ".join(fallbacks),
            fallbacks=tuple(fallbacks),
        )
