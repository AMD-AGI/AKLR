# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compiles kernels ahead of time, on a machine that needs no GPU.

A kernel's own host code runs, on CPU tensors and with the launches left out, so each language's JIT
fills the cache it reads at run time under the keys it computes itself."""

from aklr.core.aot import _flydsl, _hip, _triton  # noqa: F401 -- registers the toolchains
from aklr.core.aot._build import Outcome, Unit, build
from aklr.core.aot._host import NeedsGpu, gpu_host
from aklr.core.aot._toolchain import CacheMiss, Toolchain
from aklr.core.aot._wheel import pack, use_prebuilt

__all__ = [
    "CacheMiss",
    "NeedsGpu",
    "Outcome",
    "Toolchain",
    "Unit",
    "build",
    "gpu_host",
    "pack",
    "use_prebuilt",
]
