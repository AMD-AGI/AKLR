# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference
from aklr.core.operator.criteria import BF16_TOLERANCE


class Glm53NextnEntryReference(DistReference):
    """eh_proj(enorm(e) | hnorm(hidden_states)) on this rank. e is each row's embedding, the row of the rank
    that holds its token, exact in bf16. A norm is x / sqrt(mean(x^2) + eps) * weight in float32, rounded to
    bf16, as sglang's RMSNorm leaves it; eh_proj's sums of bf16 products are in float32, rounded to bf16, as
    its bf16 GEMM's. A kernel may sum in another order, so it is judged by bf16's common tolerance.
    """

    criteria = {"out": {torch.bfloat16: BF16_TOLERANCE}}

    def run(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        embed_weight: torch.Tensor,
        enorm_weight: torch.Tensor,
        hnorm_weight: torch.Tensor,
        eh_proj_weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        vocab_rows = embed_weight.shape[0]
        local = input_ids.long() - dist.get_rank() * vocab_rows
        held = (local >= 0) & (local < vocab_rows)
        own = embed_weight[local.clamp(0, vocab_rows - 1)] * held[:, None]
        of_ranks = [torch.empty_like(own) for _ in range(dist.get_world_size())]
        dist.all_gather(of_ranks, own)
        e = torch.stack(of_ranks).sum(dim=0)  # one rank's row and zeros: exact
        x = torch.cat([_rms_norm(e, enorm_weight, eps), _rms_norm(hidden_states, hnorm_weight, eps)], dim=-1)
        return (x.float() @ eh_proj_weight.float().T).to(hidden_states.dtype)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return (x * (x.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * weight.float()).to(weight.dtype)
