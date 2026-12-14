# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

from typing import Literal

from aklr.core.common.frozen_model import frozen_dataclass

__all__ = ["SanitizeCheckResult", "SanitizeGranularity", "SanitizeIssue", "SanitizeStatus"]

SanitizeStatus = Literal["clean", "rejected", "unchecked"]
SanitizeGranularity = Literal["code_object", "launch"]


@frozen_dataclass
class SanitizeIssue:
    category: str
    summary: str


@frozen_dataclass
class SanitizeCheckResult:
    status: SanitizeStatus
    detail: str = ""
    issues: tuple[SanitizeIssue, ...] = ()
