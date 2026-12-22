# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import os
import sys
import sysconfig
import zipfile
from importlib import metadata
from pathlib import Path
from typing import Final

from aklr.core.aot._toolchain import Toolchain
from aklr.core.platform import env
from aklr.core.platform.device import DeviceTarget

__all__ = ["pack", "use_prebuilt"]

_PACKAGE: Final = "aklr_prebuilt"
_COMPILED_BY: Final = ("aklr", "torch", "triton", "flydsl")


def pack(root: Path, target: DeviceTarget, directory: Path) -> Path:
    """Write the caches under ``root`` into ``directory`` as a wheel, which installs only beside the versions
    that compiled them; returns its path."""
    versions = {name: metadata.version(name) for name in _COMPILED_BY}
    version = f"{versions['aklr']}{'.' if '+' in versions['aklr'] else '+'}{target.arch}"
    python = f"cp{sys.version_info.major}{sys.version_info.minor}"
    tag = f"{python}-{python}-{sysconfig.get_platform().replace('-', '_').replace('.', '_')}"
    requires = "".join(f"Requires-Dist: {name}=={required}\n" for name, required in versions.items())
    info = f"{_PACKAGE}-{version}.dist-info"
    described = {
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: aklr-prebuilt\nVersion: {version}\n{requires}",
        f"{info}/WHEEL": f"Wheel-Version: 1.0\nGenerator: aklr\nRoot-Is-Purelib: false\nTag: {tag}\n",
    }
    wheel = directory / f"{_PACKAGE}-{version}-{tag}.whl"
    record = io.StringIO()
    rows = csv.writer(record, lineterminator="\n")
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as archive:

        def add(name: str, content: bytes) -> None:
            archive.writestr(name, content)
            digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
            rows.writerow((name, f"sha256={digest}", len(content)))

        for path in sorted(root.rglob("*")):
            if path.is_file():
                add(f"{_PACKAGE}/{path.relative_to(root)}", path.read_bytes())
        for name, text in described.items():
            add(name, text.encode())
        rows.writerow((f"{info}/RECORD", "", ""))
        archive.writestr(f"{info}/RECORD", record.getvalue())
    return wheel


def use_prebuilt() -> None:
    """Cache in the installed wheel of :func:`pack`, if there is one, in each language whose cache directory the
    environment does not name."""
    spec = importlib.util.find_spec(_PACKAGE)
    if spec is None:
        return
    (root,) = spec.submodule_search_locations
    for variable, value in Toolchain.cache_env(Path(root)).items():
        os.environ.setdefault(variable, value)
    env.reset_cache("AKLR_KERNEL_CACHE_DIR")
