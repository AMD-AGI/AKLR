# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_SNR, BF16_TOLERANCE


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class MuseSparkDSparkBoundaryReference(Reference):
    """The boundary in float32, rounded where vLLM rounds."""

    criteria = {
        "out": {torch.bfloat16: BF16_TOLERANCE},
        # two right post-norms can round to neighbouring bf16 values, further apart than FP32_TOLERANCE
        "new_stream": {torch.float32: BF16_SNR},
    }

    def run(
        self,
        branch: torch.Tensor,
        stream: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
        post_eps: float,
        post_gain_center: float,
        pre_eps: float,
        pre_gain_center: float,
        post_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = branch.float()
        if post_weight is not None:
            x = x * (post_weight.float() + post_gain_center)
        rounded = _rms(x, post_eps).to(branch.dtype).float()
        new_stream = alpha.float() * stream.float() + beta.float() * rounded
        out = _rms(new_stream.to(branch.dtype).float(), pre_eps) * (pre_weight.float() + pre_gain_center)
        return out.to(branch.dtype), new_stream
