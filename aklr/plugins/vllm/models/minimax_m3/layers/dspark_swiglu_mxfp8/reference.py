# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference, SNRCriterion, ToleranceCriterion
from aklr.core.operator.reference import Correctness

GROUP = 32  # the columns an MXFP8 scale covers
E8M0_BIAS = 127  # an e8m0 scale is 2 ** (its byte - 127)


class MiniMaxM3DSparkSwigluMxfp8Reference(Reference):
    """The activation in float32, then its MXFP8."""

    # x_q by the values it stands for. vLLM rounds the activation to bf16 before it quantizes it.
    criteria = {
        "x_q": {torch.float32: SNRCriterion(min_db=30)},
        "x_scale": {torch.uint8: ToleranceCriterion(atol=1, rtol=0)},
    }

    def run(
        self, gate_up: torch.Tensor, limit: float, alpha: float, beta: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate, up = gate_up.float().chunk(2, dim=-1)
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        groups = (gate * torch.sigmoid(alpha * gate) * (up + beta)).unflatten(-1, (-1, GROUP))
        largest = groups.abs().amax(-1)
        mantissa, exponent = torch.frexp(largest)  # mantissa in [0.5, 1)
        exponent = exponent - 1 + (mantissa > 0.875).int()
        scale = (exponent - 8 + E8M0_BIAS).clamp(0, 254).where(largest > 0, 0)
        codes = torch.ldexp(groups, (E8M0_BIAS - scale).unsqueeze(-1)).flatten(-2)
        return codes.to(torch.float8_e4m3fn), scale.to(torch.uint8)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """x_q is judged by the values it stands for with x_scale: a group whose largest value is where the
        scale goes up may have the next scale, and its codes with it.
        """
        return super().check(
            actual | {"x_q": _values(actual["x_q"], actual["x_scale"])},
            expected | {"x_q": _values(expected["x_q"], expected["x_scale"])},
        )


def _values(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The float32 values of MXFP8 rows, 2 ** (scale - 127) the scale of 32 columns. Codes of another dtype
    than e4m3 come back in float64, which no criterion here takes.
    """
    if codes.dtype != torch.float8_e4m3fn:
        return codes.double()
    groups = codes.float().unflatten(-1, (-1, GROUP))
    return torch.ldexp(groups, scale.int().unsqueeze(-1) - E8M0_BIAS).flatten(-2)
