# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import functools
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from aklr.core.aot import CacheMiss, Toolchain
from aklr.core.platform import env
from aklr.core.validation.validators.report._finding import FindingCode, FindingRaised

__all__ = ["prebuilt"]


@functools.cache
def unsupported(report: Path) -> frozenset[str]:
    outcomes = json.loads(report.read_text())
    return frozenset(o["name"].partition("#")[0] for o in outcomes if o["status"] == "unsupported")


@contextmanager
def prebuilt(path: str, language: str) -> Iterator[None]:
    report = env.AKLR_REQUIRE_PREBUILT
    if report is None or language not in Toolchain.names() or path in unsupported(report):
        yield
        return
    try:
        with Toolchain.resolve(language).require():
            yield
    except CacheMiss as miss:
        raise FindingRaised(FindingCode.PLATFORM_FAULT, str(miss)) from miss
