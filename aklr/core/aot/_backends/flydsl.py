# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from inspect import signature
from typing import Any

from aklr.core.aot._backends.aiter import AiterBackend
from aklr.core.aot.compilation import AOTBackend, CompileOutcome, CompileTask

Calls = Callable[[], Iterable[tuple[str, Callable[[], object]]]]

NO_LAUNCH = (
    "the calls requested no FlyDSL kernel in AITER's dry run: what else they compile, such as AITER's C++"
    " modules, may be compiled at its first call on the GPU"
)


class FlyDSLBackend(AOTBackend, name="flydsl"):
    caches = {"flydsl-runtime": "FLYDSL_RUNTIME_CACHE_DIR"}
    packages = ("flydsl",)
    prefixes = ("FLYDSL_",)
    excluded_env = ("FLYDSL_AUTOTUNE_CACHE_DIR",)

    @classmethod
    def preparation(cls) -> CompileTask | None:
        return AiterBackend.preparation()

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
        return replace(
            checked,
            status=status,
            reused=reused,
            reason=reason,
            fallbacks=fallbacks,
            build_calls=result.build_calls,
        )

    @contextmanager
    def _dry_run(self) -> Iterator[None]:
        from aiter.aot.flydsl.common import check_replay_process
        from aiter.aot.flydsl.dry_run import dry_run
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
        with dry_run(arch, cu_num, name, python_ops=True):
            yield

    @contextmanager
    def compile_context(self) -> Iterator[set[Any]]:
        from aiter.aot.flydsl.replay import requested_kernels

        with self._dry_run(), requested_kernels() as kernels:
            yield kernels
            self.extra["requests"] = sorted(map(repr, kernels))

    @classmethod
    def task(cls, key: str, calls: Calls, **metadata: Any) -> CompileTask:
        return CompileTask(
            key,
            cls.name,
            partial(cls.replay, calls=calls),
            identify=partial(cls.identify, calls=calls),
            reusable=True,
            **metadata,
        )

    def identify(self, calls: Calls) -> CompileOutcome:
        """AITER's trace memo is valid only inside this one dry run."""
        errors = []
        groups = {}
        count = 0
        try:
            from aiter.aot.flydsl.replay import identified_kernels

            with self._dry_run():
                options = {"memo": {}} if "memo" in signature(identified_kernels).parameters else {}
                for index, (name, call) in enumerate(calls()):
                    count += 1
                    with identified_kernels(**options) as keys:
                        try:
                            call()
                        except Exception as error:
                            errors.append(f"{name}: {error}")
                        else:
                            if not keys:
                                errors.append(NO_LAUNCH)
                    if keys:
                        groups.setdefault(tuple(sorted(map(repr, keys))), index)
        except Exception as error:
            errors.append(str(error))
        self.extra["specializations"] = [(index, keys) for keys, index in groups.items()]
        errors = list(dict.fromkeys(errors))
        reason = "; ".join(errors[:3]) or ("" if groups else NO_LAUNCH)
        return CompileOutcome(
            "",
            self.name,
            "fallback" if errors or not groups else "requested",
            reason=reason,
            discovered=count,
            fallbacks=tuple(errors),
        )

    def replay(self, calls: Calls, selection: dict[int, tuple[str, ...]]) -> CompileOutcome:
        errors = []
        requested = set()
        attempted = 0
        try:
            from aiter.aot.flydsl.replay import requested_kernels

            with self._dry_run():
                for index, (name, call) in enumerate(calls()):
                    if index not in selection:
                        continue
                    attempted += 1
                    with requested_kernels() as keys:
                        try:
                            call()
                        except Exception as error:
                            errors.append(f"{name}: {error}")
                    actual = set(map(repr, keys))
                    requested.update(actual)
                    if actual != set(selection[index]):
                        errors.append(f"{name}: FlyDSL replay coverage changed")
        except Exception as error:
            errors.append(str(error))
        expected = {key for group in selection.values() for key in group}
        if expected != requested:
            errors.append("FlyDSL replay coverage changed")
        self.extra["requests"] = sorted(requested)
        return CompileOutcome(
            "",
            self.name,
            "requested" if requested else "fallback",
            reason="; ".join(errors[:3]),
            calls=len(requested),
            build_calls=attempted,
            fallbacks=tuple(errors),
        )
