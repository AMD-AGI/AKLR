# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The criteria of the outputs where one wrong row of many would pass by the SNR of all of them together."""

import math
from dataclasses import dataclass

import torch

from aklr.core.operator import SNRCriterion


def row_snr(actual: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """The SNR in dB of each index of the first dimension."""
    noise = (actual.double() - expected.double()).square().flatten(1).sum(-1)
    signal = expected.double().square().flatten(1).sum(-1)
    return torch.where(noise == 0, math.inf, 10 * torch.log10(signal / noise))


@dataclass(frozen=True, kw_only=True)
class WorstRowSNRCriterion(SNRCriterion):
    """The SNR of the row furthest off."""

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> float:
        return row_snr(actual, expected).min().item()  # NaN if any is


@dataclass(frozen=True, kw_only=True)
class EveryRowSNRCriterion(SNRCriterion):
    """The SNR of all the rows together, and a lower one of each."""

    row_min_db: float

    def compare(self, actual: torch.Tensor, expected: torch.Tensor) -> tuple[float | None, str | None]:
        value, failure = super().compare(actual, expected)
        if failure is None:
            worst = row_snr(actual, expected).min().item()  # NaN if any is
            if not worst >= self.row_min_db:
                failure = f"a row of {worst:.4g} against {self}"
        return value, failure
