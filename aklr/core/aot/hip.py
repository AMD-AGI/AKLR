# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The HIP builder the ahead-of-time compiler asks for a kernel's package; it imports torch, so the
compiler imports this module only when it compiles a HIP kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING

from aklr.core.runtime.builder import HipBuilder

if TYPE_CHECKING:
    from pathlib import Path

    from aklr.core.contract.op import OpContract


class _HipBuilder(HipBuilder):
    """:class:`HipBuilder`'s package name and build path, without the GPU it builds for."""

    def package_and_build_path(self, schema: OpContract) -> tuple[str, Path]:
        return self._get_package_name_and_build_path(schema)
