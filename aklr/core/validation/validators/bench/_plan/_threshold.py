###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################


from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum

from aklr.core.platform import env
from aklr.core.platform.env import DEFAULT_MIN_SPEEDUP
from aklr.core.validation.validators.report._finding import FindingCode

__all__ = ["Threshold"]


class Threshold(StrEnum):
    failing_code: FindingCode

    def __new__(cls, value: str, read_bar: Callable[[], float], failing_code: FindingCode) -> Threshold:
        member = str.__new__(cls, value)
        member._value_ = value
        member._read_bar = read_bar
        member.failing_code = failing_code
        return member

    HARD_ENTRY = "hard_entry", lambda: DEFAULT_MIN_SPEEDUP, FindingCode.NOT_FASTER
    SOFT_ENTRY = "soft_entry", lambda: env.AKLR_SOFT_MIN_SPEEDUP, FindingCode.NO_QUALIFYING_WORKLOAD
    RETAIN = "retain", lambda: 0.99, FindingCode.REGRESSED

    @property
    def bar(self) -> float:
        return self._read_bar()

    def passes(self, ratio: float) -> bool:
        return ratio > self.bar
