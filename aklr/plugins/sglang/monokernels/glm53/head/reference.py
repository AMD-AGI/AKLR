# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference
from aklr.core.operator.criteria import BF16_TOLERANCE


class Glm53HeadReference(DistReference):
    """Each rank's hidden states times its rows of the LM head, in bf16 as sglang computes them: the sums
    rounded to bf16. The ranks' are gathered along the vocabulary in rank order, and widened to float32,
    which changes no value.
    """

    # bf16's common tolerance: the logits are a bf16 GEMM's outputs, whose sums another order rounds otherwise
    criteria = {"logits": {torch.float32: BF16_TOLERANCE}}

    def run(self, hidden_states: torch.Tensor, lm_head_weight: torch.Tensor) -> torch.Tensor:
        own = torch.matmul(hidden_states, lm_head_weight.T)
        of_ranks = [torch.empty_like(own) for _ in range(dist.get_world_size())]
        dist.all_gather(of_ranks, own)
        return torch.cat(of_ranks, dim=-1).float()
