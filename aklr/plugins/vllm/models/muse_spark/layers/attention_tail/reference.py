# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import DistReference
from aklr.core.operator.criteria import BF16_SNR
from aklr.core.operator.reference import Correctness
from aklr.plugins.vllm.models.muse_spark.layers.moe_tail.reference import check_on_every_rank, sum_over_ranks


class MuseSparkAttentionTailReference(DistReference):
    """The tail in float32, rounded where vLLM rounds: the gated heads, each rank's projection and their sum
    to bf16, the outputs to their dtypes.
    """

    # new_stream too: a value of the sum two right kernels round apart in bf16 is in it
    criteria = {
        "attn": {torch.bfloat16: BF16_SNR},
        "out": {torch.bfloat16: BF16_SNR},
        "new_stream": {torch.float32: BF16_SNR},
    }

    def run(
        self,
        attn: torch.Tensor,
        gate: torch.Tensor,
        stream: torch.Tensor,
        o_weight: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
        o_eps: float,
        post_eps: float,
        pre_eps: float,
        pre_gain_center: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn.copy_(_rms(attn.float(), o_eps) * gate.float().sigmoid())
        partial = (attn.flatten(1).float() @ o_weight.float().T).to(attn.dtype)
        branch = sum_over_ranks(partial).float()
        new_stream = alpha * stream + beta * _rms(branch, post_eps)
        out = _rms(new_stream, pre_eps) * (pre_weight.float() + pre_gain_center)
        return out.to(attn.dtype), new_stream

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        return check_on_every_rank(super().check(actual, expected), actual, ("out", "new_stream"))


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
