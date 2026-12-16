# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

from typing import TYPE_CHECKING

from aklr.core.jit import hip_extension
from aklr.core.runtime.builder import HipBuilder

if TYPE_CHECKING:
    from pathlib import Path

    from aklr.core.contract.op import OpContract

__all__ = ["CpuHipBuilder"]


class CpuHipBuilder(HipBuilder):
    def package(self, schema: OpContract) -> str:
        return self._get_package_name_and_build_path(schema)[0]

    def build_library(self, schema: OpContract, arch: str) -> Path:
        assert schema.kernel is not None
        package, build_path = self._get_package_name_and_build_path(schema)
        sources = {source.path: source.content for source in schema.kernel.sources}
        return hip_extension.load_library(package, sources, build_path, arch)
