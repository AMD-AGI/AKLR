# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator

from aklr.core.kernel import Kernel
from aklr.core.operator import Operator


class OperatorCheck(ABC):
    """A rule for an operator, checked without running it. A subclass's docstring is the rule."""

    @abstractmethod
    def check(self, operator: type[Operator]) -> Iterator[str]:
        """Yields what breaks the rule."""


class KernelCheck(ABC):
    """A rule for a kernel's sources, checked without running them. A subclass's docstring is the rule."""

    @abstractmethod
    def check(self, kernel: Kernel, operator: type[Operator]) -> Iterator[str]:
        """Yields what breaks the rule, each as file:line: what."""


def blank(found: re.Match[str]) -> str:
    """What a pattern found, as spaces: the lines after it keep their numbers."""
    return re.sub(r"[^\n]", " ", found[0])


def line_of(text: str, at: int) -> int:
    """The number of the line that the character at is in."""
    return text.count("\n", 0, at) + 1
