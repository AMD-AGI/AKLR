# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import ClassVar

from aklr.core.common import Registrable
from aklr.core.platform.device import DeviceTarget

__all__ = ["CacheMiss", "OnLaunch", "Toolchain"]

# called with what a launch was given instead of the launch; the arguments are the toolchain's own
OnLaunch = Callable[..., None]


class CacheMiss(Exception):
    """A kernel was about to compile under :meth:`Toolchain.require`."""


class Toolchain(Registrable, ABC):
    """One kernel language's compiler."""

    CACHE_VARIABLE: ClassVar[str]

    @classmethod
    def cache_env(cls, root: Path) -> dict[str, str]:
        """The environment in which every language caches under ``root``, which may move."""
        variables = (Toolchain.resolve(name).CACHE_VARIABLE for name in Toolchain.names())
        directories = {variable: str(root.absolute() / variable.lower()) for variable in variables}
        return directories | {"TRITON_CACHE_MANAGER": "aklr.core.jit.triton_cache:RelocatableCache"}

    @classmethod
    @abstractmethod
    def compile_only(
        cls, target: DeviceTarget, on_launch: OnLaunch | None = None
    ) -> AbstractContextManager[None]:
        """Kernels compile for ``target`` and do not launch."""

    @classmethod
    @abstractmethod
    def require(cls) -> AbstractContextManager[None]:
        """A kernel that is not in the cache raises :class:`CacheMiss`."""
