# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Self

from aklr.core.common import Registrable

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from aklr.core.validation.validators._extract import Extraction
    from aklr.core.validation.validators.sanitize._verdict import SanitizeCheckResult, SanitizeGranularity

__all__ = ["Sanitizer", "ended", "file_digest"]


def file_digest(path: str | Path) -> str:
    with open(path, "rb") as read:
        return hashlib.file_digest(read, "sha256").hexdigest()


def ended(tool: str, returncode: int, said: str) -> str:
    lines = [line.strip() for line in said.splitlines() if line.strip()]
    return f"crashed: {tool} exited {returncode}" + (f": {lines[-1]}" if lines else "")


class Sanitizer(Registrable, ABC):
    granularity: ClassVar[SanitizeGranularity]

    @classmethod
    def configured(cls, options: Mapping[str, Any]) -> Self:
        return cls()

    @property
    def description(self) -> str:
        return self.name

    def prepare(self, directory: Path) -> None:
        pass

    @abstractmethod
    def check(self, extraction: Extraction, directory: Path) -> SanitizeCheckResult: ...
