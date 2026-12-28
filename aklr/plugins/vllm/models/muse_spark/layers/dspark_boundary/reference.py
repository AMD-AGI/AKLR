# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, SNRCriterion

# Two right float32 post-norms can round to neighbouring bf16 values, which moves an element of the stream by
# more than float32's tolerance.
NEW_STREAM_SNR = SNRCriterion(min_db=70)


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class MuseSparkDSparkBoundaryReference(Reference):
    """The boundary in float32, rounded where vLLM rounds: the post-norm to bf16, the new stream to float32,
    its copy for the input norm to bf16, the output to bf16.
    """

    criteria = {
        "out": {torch.bfloat16: BF16_TOLERANCE},
        "new_stream": {torch.float32: NEW_STREAM_SNR},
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
