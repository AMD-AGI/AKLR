# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from dataclasses import dataclass

import torch

from aklr.core.operator.criteria import SNRCriterion


@dataclass(frozen=True, kw_only=True)
class RowSNRCriterion(SNRCriterion):
    """Right when the tensor's signal-to-noise ratio is at least min_db, and that of each vector of its last
    axis at least min_row_db. The tensor's alone does not show one wrong row among thousands.
    """

    min_row_db: float

    def compare(self, actual: torch.Tensor, expected: torch.Tensor) -> tuple[float | None, str | None]:
        value, wrong = super().compare(actual, expected)
        if wrong or not len(expected):
            return value, wrong
        noise = (actual.float() - expected.float()).square().sum(-1)
        rows = 10 * torch.log10(expected.float().square().sum(-1) / noise)
        lowest = rows.masked_fill(noise == 0, torch.inf).min().item()
        return value, None if lowest >= self.min_row_db else f"a row's {lowest:.4g} against {self}"
