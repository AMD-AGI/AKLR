# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, FP32_TOLERANCE


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class MuseSparkAttentionBoundaryReference(Reference):
    """The boundary in float32, rounded where vLLM's kernel stores: the new stream to float32, the output
    to bf16.
    """

    # On CPU, vLLM's kernel's statements in float32 pass at 1 to 512 rows of 8192, 89 to 138 dB (out) and
    # 145 dB (new_stream) from the original double-precision calculation; vLLM's unfused path, which rounds
    # the post-norm to bf16 first, fails.
    criteria = {
        "out": {torch.bfloat16: BF16_TOLERANCE},
        "new_stream": {torch.float32: FP32_TOLERANCE},
    }

    def run(
        self,
        branch: torch.Tensor,
        stream: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
        post_eps: float,
        pre_eps: float,
        pre_gain_center: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        new_stream = alpha.float() * stream.float() + beta.float() * _rms(branch.float(), post_eps)
        out = _rms(new_stream, pre_eps) * (pre_weight.float() + pre_gain_center)
        return out.to(torch.bfloat16), new_stream
