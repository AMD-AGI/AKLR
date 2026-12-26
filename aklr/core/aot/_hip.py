# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest import mock

from aklr.core.aot._host import gpu_host
from aklr.core.aot._toolchain import CacheMiss, OnLaunch, Toolchain
from aklr.core.jit import hip_extension
from aklr.core.platform.device import DeviceTarget


class HipToolchain(Toolchain, name="hip"):
    """HIP C++ built into torch extensions. Building compiles all of a kernel, and its call, an op's, is not
    reported to ``on_launch``."""

    CACHE_VARIABLE = "AKLR_KERNEL_CACHE_DIR"

    @classmethod
    @contextmanager
    def compile_only(cls, target: DeviceTarget, on_launch: OnLaunch | None = None) -> Iterator[None]:
        with gpu_host(target):
            yield

    @classmethod
    @contextmanager
    def require(cls) -> Iterator[None]:
        def refuse_a_build(name: str, *_: Any) -> None:
            raise CacheMiss(f"{name} is not in the kernel cache")

        with mock.patch.object(hip_extension, "_build", refuse_a_build):
            yield
