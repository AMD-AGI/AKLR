# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference, SNRCriterion
from aklr.core.operator.reference import Correctness

GROUP = 32
E8M0_BIAS = 127
FP4_MAGNITUDES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
)  # by a code's low three bits; the fourth is the sign


class MuseSparkRowQuantReference(Reference):
    """The norm in float32, rounded to bf16, then each 32 columns' codes and scale by the definition."""

    # Over the values the bytes stand for, which check decodes. The rounding rule is one, so what is left is a
    # value the norm rounds an ulp apart next to a step of fp4; another rule is 20 dB and more below this
    # (main's measure).
    criteria = {
        "a1": {torch.uint8: SNRCriterion(min_db=40)},
        "a1_scale": {torch.uint8: SNRCriterion(min_db=40)},
    }

    def run(
        self, hidden_states: torch.Tensor, norm_weight: torch.Tensor, eps: float, gain_center: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = hidden_states.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (norm_weight.float() + gain_center)
        groups = x.to(hidden_states.dtype).float().unflatten(-1, (-1, GROUP))
        largest = (
            groups.abs().amax(-1, keepdim=True).clamp(min=1e-10)
        )  # a group of zeros has aiter's least scale
        mantissa, exponent = torch.frexp(largest / FP4_MAGNITUDES[7])
        exponent = (
            exponent - (mantissa == 0.5).int()
        )  # frexp's mantissa is in [0.5, 1): 0.5 is a power of two
        scaled = torch.ldexp(groups, -exponent)
        steps = torch.tensor(FP4_MAGNITUDES, device=x.device)
        distance = (scaled.abs().unsqueeze(-1) - steps).abs()
        # the nearest magnitude, the even code of two as near
        code = torch.where(
            distance[..., 0::2].amin(-1) <= distance[..., 1::2].amin(-1),
            2 * distance[..., 0::2].argmin(-1),
            2 * distance[..., 1::2].argmin(-1) + 1,
        )
        code = (code | (torch.signbit(scaled).long() << 3)).flatten(-2)
        a1 = (code[:, 0::2] | code[:, 1::2] << 4).to(torch.uint8)
        a1_scale = (exponent + E8M0_BIAS).flatten(-2).to(torch.uint8)
        return a1, a1_scale

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, of the values a1 and a1_scale stand for together: a scale a step apart with codes
        half as large is the same row, and a byte says nothing of how far a value is off.
        """
        for name in ("a1", "a1_scale"):
            got, want = actual[name], expected[name]
            if (got.shape, got.dtype) != (want.shape, want.dtype):
                return Correctness(
                    metrics={}, failures={name: f"{got.dtype} {tuple(got.shape)}, expected {want.dtype}"}
                )
        value, failure = self.criteria["a1"][expected["a1"].dtype].compare(_values(actual), _values(expected))
        return Correctness(
            metrics={} if value is None else {"a1": value}, failures={"a1": failure} if failure else {}
        )


def _values(rows: dict[str, Any]) -> torch.Tensor:
    packed = rows["a1"]
    exponent = rows["a1_scale"].int() - E8M0_BIAS
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2)
    steps = torch.tensor(FP4_MAGNITUDES + tuple(-step for step in FP4_MAGNITUDES), device=packed.device)
    return torch.ldexp(steps[codes.long()], exponent.repeat_interleave(GROUP, dim=-1))
