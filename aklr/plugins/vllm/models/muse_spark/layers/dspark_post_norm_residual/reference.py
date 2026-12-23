# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import SNRCriterion

# Two correct float32 post-norms of a row part in their last bits, so a post-norm value at the middle of two
# bf16 values rounds to either, and the new stream then parts by beta times a bf16 step there. On CPU, over
# 12 seeds at 7 to 448 rows of 8192, vLLM's own post-norm and add are 90.7 dB or more from the original
# double-precision calculation. Skipping bf16 rounding of the post-norm gives at most 61.6 dB.
# Scaling after the norm gives 41 to 43 dB.
# One such step on the largest post-norm values of 7 rows would cost about 78 dB.
NEW_STREAM_SNR = SNRCriterion(min_db=70)


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class MuseSparkDSparkPostNormResidualReference(Reference):
    """The post-norm and the add in float32, rounded where vLLM rounds: the post-norm to bf16, the new stream
    to float32.
    """

    criteria = {"new_stream": {torch.float32: NEW_STREAM_SNR}}

    def run(
        self,
        branch: torch.Tensor,
        stream: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        post_eps: float,
        post_gain_center: float,
        post_input_scale: bool,
        post_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = branch.float()
        if post_weight is None:
            normed = _rms(x, post_eps)
        elif post_input_scale:
            normed = _rms(x * (post_weight.float() + post_gain_center), post_eps)
        else:
            normed = _rms(x, post_eps) * (post_weight.float() + post_gain_center)
        rounded = normed.to(branch.dtype).float()
        return alpha.float() * stream.float() + beta.float() * rounded
