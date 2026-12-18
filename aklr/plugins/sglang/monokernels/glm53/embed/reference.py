# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, EqualCriterion


class Glm53EmbedReference(DistReference):
    """A row's token looked up in this rank's rows of the vocabulary, zeros where another rank holds it, and
    the ranks' rows summed, in bf16 throughout, as sglang computes it. A token is held by one rank, so the
    sum is that rank's row whatever the order, and a kernel's is to equal it.
    """

    criteria = {"embeddings": {torch.bfloat16: EqualCriterion()}}

    def run(self, input_ids: torch.Tensor, embed_weight: torch.Tensor) -> torch.Tensor:
        vocab_rows = embed_weight.shape[0]
        local = input_ids.long() - dist.get_rank() * vocab_rows
        held = (local >= 0) & (local < vocab_rows)
        own = embed_weight[local.clamp(0, vocab_rows - 1)] * held[:, None]
        of_ranks = [torch.empty_like(own) for _ in range(dist.get_world_size())]
        dist.all_gather(of_ranks, own)
        return torch.stack(of_ranks).sum(dim=0)
