# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest import mock

from aklr.core.aot._host import gpu_host
from aklr.core.aot._toolchain import CacheMiss, OnLaunch, Toolchain
from aklr.core.platform.device import DeviceTarget


class TritonToolchain(Toolchain, name="triton"):
    """Triton, and Gluon with it. ``on_launch`` takes the ``CompiledKernel``, the grid and the arguments."""

    CACHE_VARIABLE = "TRITON_CACHE_DIR"

    @classmethod
    @contextmanager
    def compile_only(cls, target: DeviceTarget, on_launch: OnLaunch | None = None) -> Iterator[None]:
        from triton.backends.amd.compiler import HIPOptions
        from triton.backends.compiler import GPUTarget
        from triton.compiler.compiler import CompiledKernel
        from triton.runtime.driver import driver

        def load_nothing(kernel: CompiledKernel) -> None:
            def launch(x: int, y: int, z: int, *launcher_args: Any) -> None:
                # stream, function, metadata, launch metadata and the two hooks come before the kernel's own
                if on_launch is not None:
                    on_launch(kernel, (x, y, z), launcher_args[6:])

            kernel._run = launch

        gpu = GPUTarget("hip", target.arch, HIPOptions(arch=target.arch).warp_size)
        previous = driver._active
        with gpu_host(target), mock.patch.object(CompiledKernel, "_init_handles", load_nothing):
            driver.set_active(
                SimpleNamespace(
                    get_current_target=lambda: gpu,
                    get_current_device=lambda: 0,
                    get_current_stream=lambda device=0: 0,
                )
            )
            try:
                yield
            finally:
                driver.set_active(previous)

    @classmethod
    @contextmanager
    def require(cls) -> Iterator[None]:
        from triton import knobs

        def refuse_a_compile(*, src: Any, cache_hit: bool, **_: Any) -> None:
            if not cache_hit:
                raise CacheMiss(f"{src.name} is not in the Triton cache")

        with mock.patch.object(knobs.compilation, "listener", refuse_a_compile):
            yield
