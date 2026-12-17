# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

from aklr.core.aot.compilation import AOTBackend, CompileOutcome

NO_LAUNCH = (
    "the calls requested no FlyDSL kernel in AITER's dry run: what else they compile, such as AITER's C++"
    " modules, may be compiled at its first call on the GPU"
)


class FlyDSLBackend(AOTBackend, name="flydsl"):
    caches = {"flydsl-runtime": "FLYDSL_RUNTIME_CACHE_DIR"}
    packages = ("flydsl",)
    prefixes = ("FLYDSL_",)
    excluded_env = ("FLYDSL_AUTOTUNE_CACHE_DIR",)

    @staticmethod
    def verify(
        result: CompileOutcome,
        evidence: dict[str, Any],
        replay: Callable[..., tuple[CompileOutcome, dict[str, Any]]],
    ) -> CompileOutcome:
        checked, repeated = replay(FLYDSL_RUNTIME_RUN_ONLY="1")
        keys = set(evidence.get("requests", ()))
        fallbacks = tuple(dict.fromkeys(result.fallbacks + checked.fallbacks))
        reasons = [result.reason, checked.reason]
        if checked.status != "requested":
            status, reused = checked.status, 0
        elif (
            keys and keys == set(repeated.get("requests", ())) and result.calls == checked.calls == len(keys)
        ):
            proved = not checked.fallbacks and not checked.reason
            failed = fallbacks or result.reason or checked.reason
            status, reused = "fallback" if failed else "verified", len(keys) if proved else 0
        else:
            status, reused = "fallback", 0
            reasons.insert(0, "FlyDSL replay coverage changed")
        reason = "; ".join(dict.fromkeys(filter(None, reasons)))
        return replace(checked, status=status, reused=reused, reason=reason, fallbacks=fallbacks)

    @contextmanager
    def compile_context(self) -> Iterator[set[Any]]:
        from aiter.aot.flydsl.common import check_replay_process
        from aiter.aot.flydsl.dry_run import dry_run
        from aiter.aot.flydsl.replay import requested_kernels
        from aiter.jit.utils.build_targets import get_build_targets_env

        check_replay_process(self.target.arch)
        targets = get_build_targets_env()
        if len(targets) != 1:
            raise ValueError(f"set CU_NUM to select one AITER build target for {self.target}: {targets}")
        ((arch, cu_num),) = targets
        if arch != self.target.arch or cu_num <= 0:
            raise ValueError(f"invalid AITER build target {arch}/{cu_num} for {self.target}")
        name = self.target.hardware
        if name and name.startswith("MI"):
            name = f"AMD Instinct {name}"
        with (
            requested_kernels() as kernels,
            dry_run(arch, cu_num, name, python_ops=True),
        ):
            yield kernels
            self.extra.setdefault("requests", []).extend(map(repr, kernels))

    def replay(
        self, calls: Callable[[], Iterable[tuple[str, Callable[[], object]]]], *, key: str, role: str
    ) -> CompileOutcome:
        errors = []
        requested: set[Any] = set()
        try:
            with self.compile_context() as kernels:
                requested = kernels
                try:
                    for name, call in calls():
                        try:
                            call()
                        except Exception as error:
                            errors.append(f"{name}: {error}")
                except Exception as error:
                    errors.append(f"the calls stopped: {error}")
        except Exception as error:
            errors.append(str(error))
        return CompileOutcome(
            key,
            "flydsl",
            "requested" if requested else "fallback",
            role,
            reason="; ".join(errors[:3]) or ("" if requested else NO_LAUNCH),
            calls=len(requested),
            fallbacks=tuple(errors),
        )
