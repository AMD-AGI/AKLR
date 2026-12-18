# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The kinds of criterion, then common ones. The common ones' numbers are Primus-Turbo's (tests/pytorch);
an operator that needs others writes them with the reason beside.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch


class Criterion(ABC):
    """How a kernel's tensor is judged against the right one."""

    def compare(self, actual: torch.Tensor, expected: torch.Tensor) -> tuple[float | None, str | None]:
        """The measured value, and why actual is wrong; None when it is right. A tensor of another shape,
        dtype or device is wrong and not measured.
        """
        got = (tuple(actual.shape), actual.dtype, actual.device)
        want = (tuple(expected.shape), expected.dtype, expected.device)
        if got != want:
            return None, f"{got}, expected {want}"
        value = self.measure(actual, expected)
        return value, None if self.passes(value) else f"{value:.4g} against {self}"

    @abstractmethod
    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> float:
        """How far apart the two are, in this criterion's terms, e.g. SNR in dB."""

    @abstractmethod
    def passes(self, value: float) -> bool:
        """Whether a measured value meets the criterion."""


@dataclass(frozen=True, kw_only=True)
class SNRCriterion(Criterion):
    """Right when the signal-to-noise ratio is at least min_db."""

    min_db: float

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> float:
        """In dB, from float64 sums, so squares of large values do not overflow."""
        if torch.equal(actual, expected):
            return math.inf
        noise = (actual.double() - expected.double()).square().mean()
        signal = expected.double().square().mean()
        return (10 * torch.log10(signal / noise)).item()

    def passes(self, value: float) -> bool:
        return value >= self.min_db


@dataclass(frozen=True, kw_only=True)
class ToleranceCriterion(Criterion):
    """Right when every element is within atol + rtol * |expected| of the expected one."""

    atol: float
    rtol: float

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> int:
        """The number of elements out of tolerance."""
        close = torch.isclose(actual.double(), expected.double(), rtol=self.rtol, atol=self.atol)
        return int((~close).sum())

    def passes(self, value: float) -> bool:
        return value == 0


@dataclass(frozen=True, kw_only=True)
class EqualCriterion(Criterion):
    """Right when every element equals the expected one; NaN equals nothing."""

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> int:
        """The number of elements that differ."""
        return int((actual != expected).sum())

    def passes(self, value: float) -> bool:
        return value == 0


# get_tolerances, test_utils.py, without its fp8 and fp4 rows: those judge tensors dequantized from
# fp8 or fp4, not tensors of those dtypes
FP32_TOLERANCE = ToleranceCriterion(atol=1e-4, rtol=1e-4)
BF16_TOLERANCE = ToleranceCriterion(atol=1e-2, rtol=1e-2)
FP16_TOLERANCE = ToleranceCriterion(atol=1e-2, rtol=1e-2)

# SNR floors named by the dtype an operator computes in, for any operator: those of aiter's GEMM tests
# (test_grouped_gemm.py, test_gemm_fp8.py, test_gemm_fp4.py). The fp8 and fp4 ones are against a
# reference on the unquantized inputs, so they include the quantization error.
FP16_SNR = SNRCriterion(min_db=50)
BF16_SNR = SNRCriterion(min_db=45)
FP8_E4M3_SNR = SNRCriterion(min_db=25)
FP8_E5M2_SNR = SNRCriterion(min_db=20)
FP4_SNR = SNRCriterion(min_db=10)
