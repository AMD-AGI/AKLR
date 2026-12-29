# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE


class MuseSparkMoEFinalizeReference(Reference):
    """The finalize in torch, in float32 to the one rounding of output."""

    # The routes to experts of other GPUs are selected out, not multiplied by zero: a NaN there changes
    # nothing.

    criteria = {"output": {torch.bfloat16: BF16_TOLERANCE}}

    def run(
        self,
        output: torch.Tensor,
        routed: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_mask: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        gain_center: float,
    ) -> None:
        owned = (expert_mask[topk_ids.long()] != 0).unsqueeze(-1)
        y = torch.where(owned, routed.float(), 0.0) * (norm_weight.float() + gain_center)
        scale = torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * topk_weights.unsqueeze(-1)
        output.copy_(torch.where(owned, y * scale, 0.0).sum(1))
