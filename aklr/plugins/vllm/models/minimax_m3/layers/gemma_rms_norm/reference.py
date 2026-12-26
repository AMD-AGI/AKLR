# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from dataclasses import dataclass
from typing import Any

import torch

from aklr.core.operator import Correctness, Criterion, EqualCriterion, Reference

_READ_ONLY = ("x", "weight", "residual")


@dataclass(frozen=True)
class RelativeL2Criterion(Criterion):
    """vLLM tests/kernels/test_minimax_m3_amd_ops.py: _relerr for both Gemma norm variants."""

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> float:
        reference = expected.float()
        return ((actual.float() - reference).norm() / (reference.norm() + 1e-8)).item()

    def passes(self, value: float) -> bool:
        return value < 5e-3


class GemmaRMSNormReference(Reference):
    """The Gemma RMS norm in float32, rounded once to bf16, of the unrounded sum where there is a residual."""

    criteria: dict[str, dict[torch.dtype, Criterion]] = {
        "out": {torch.bfloat16: RelativeL2Criterion()},
        "residual_out": {torch.bfloat16: EqualCriterion()},
    }

    def run(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor,
        variance_epsilon: float,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        rows = x.float()
        if residual is not None:
            rows = rows + residual.float()
        normalized = rows * torch.rsqrt(rows.pow(2).mean(dim=-1, keepdim=True) + variance_epsilon)
        out = (normalized * (1.0 + weight.float())).to(x.dtype)
        if residual is None:
            return out
        return out, rows.to(x.dtype)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, and the inputs the call only reads exact."""
        result = super().check(actual, expected)
        metrics, failures = dict(result.metrics), dict(result.failures)
        for name in _READ_ONLY:
            if actual[name] is None or expected[name] is None:
                if actual[name] is not expected[name]:
                    failures[name] = (
                        f"{type(actual[name]).__name__}, expected {type(expected[name]).__name__}"
                    )
                continue
            value, failure = EqualCriterion().compare(actual[name], expected[name])
            if value is not None:
                metrics[name] = value
            if failure:
                failures[name] = failure
        return Correctness(metrics=metrics, failures=failures)
