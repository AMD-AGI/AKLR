# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_SNR, BF16_TOLERANCE


class Qwen38HyperConnectionReference(Reference):
    """The operator in torch, in float32 but for the streams written, which are bf16. sglang and the kernels
    round the normalized streams to bf16 as well, each at a point of its own, and between the mix's two
    projections; here nothing is rounded there.
    """

    criteria = {
        "mixed_input": {torch.bfloat16: BF16_SNR},
        "new_residual": {torch.bfloat16: BF16_TOLERANCE},
        # float32, but of streams rounded to bf16. Not an SNR: a token has 4 logits, and near 0 no error is
        # small beside them
        "next_inject_logits": {torch.float32: BF16_TOLERANCE},
    }

    def run(
        self,
        block_output: torch.Tensor,
        residual: torch.Tensor,
        inject_logits: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        down_weight: torch.Tensor,
        up_weight: torch.Tensor,
        inject_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        streams = inject_logits.shape[1]
        gates = 2 * torch.sigmoid(inject_logits)
        written = block_output.float()[:, None] * gates[:, :, None]
        new_residual = (residual.float().unflatten(1, (streams, -1)) + written).bfloat16()
        x = new_residual.float()
        normed = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).flatten(1)
        normed = normed * (1 + norm_weight.float())
        low = torch.nn.functional.silu(normed @ down_weight.float().T / streams)
        gated = torch.sigmoid(low @ up_weight.float().T) * normed
        mixed_input = gated.unflatten(1, (streams, -1)).mean(1).bfloat16()
        next_inject_logits = normed @ inject_weight.float().T / streams
        return mixed_input, new_residual.flatten(1), next_inject_logits
