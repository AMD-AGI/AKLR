# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from unittest import mock

from aklr.core.aot._host import gpu_host
from aklr.core.aot._toolchain import CacheMiss, OnLaunch, Toolchain
from aklr.core.platform.device import DeviceTarget


class FlyDSLToolchain(Toolchain, name="flydsl"):
    """FlyDSL. ``on_launch`` takes the ``JitFunction`` and the arguments of the call."""

    CACHE_VARIABLE = "FLYDSL_RUNTIME_CACHE_DIR"

    @classmethod
    @contextmanager
    def compile_only(cls, target: DeviceTarget, on_launch: OnLaunch | None = None) -> Iterator[None]:
        from flydsl._mlir import ir
        from flydsl.compiler.jit_function import JitFunction

        compile_or_execute = JitFunction._compile_or_execute

        # COMPILE_ONLY=1 would do, but under it ``flyc.compile`` answers None, which host code goes on to call
        def compile_without_launching(
            function: JitFunction, args: Any, kwargs: Any, *, execute: bool, return_compiled: bool = False
        ) -> Callable[..., None] | Any:
            if ir.Context.current is not None:  # a call in another function's trace is inlined there
                return compile_or_execute(function, args, kwargs, execute=execute)

            def launch(*args: Any, **kwargs: Any) -> None:
                if on_launch is not None:
                    on_launch(function, args, kwargs)

            compile_or_execute(function, args, kwargs, execute=False)
            if execute:
                launch(*args, **kwargs)
            return launch if return_compiled else None

        with (
            gpu_host(target),
            mock.patch.object(JitFunction, "_compile_or_execute", compile_without_launching),
        ):
            yield

    @classmethod
    @contextmanager
    def require(cls) -> Iterator[None]:
        from flydsl.compiler.jit_function import MlirCompiler

        def refuse_a_compile(*args: Any, func_name: str, **_: Any) -> None:
            raise CacheMiss(f"{func_name} is not in the FlyDSL cache")

        with mock.patch.object(MlirCompiler, "compile", refuse_a_compile):
            yield
