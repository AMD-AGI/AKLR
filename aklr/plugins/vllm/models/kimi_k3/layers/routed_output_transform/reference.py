# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_SNR


class KimiRoutedOutputTransformReference(Reference):
    """The norm and the up projection in torch, in float32 but where vLLM rounds to bf16: the normalized
    rows, their product with the norm's weight and the projection's output.
    """

    criteria = {"output": {torch.bfloat16: BF16_SNR}}

    def run(
        self,
        hidden_states: torch.Tensor,
        up_weight: torch.Tensor,
        row_sharded: bool,
        up_quant_method: str,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float | None = None,
    ) -> torch.Tensor:
        latent = hidden_states.float()
        if norm_weight is not None:
            assert norm_eps is not None
            normalized = latent * torch.rsqrt(latent.square().mean(dim=-1, keepdim=True) + norm_eps)
            weighted = normalized.to(torch.bfloat16).float() * norm_weight.float()
            latent = weighted.to(torch.bfloat16).float()
        return (latent @ up_weight.float().T).to(torch.bfloat16)
