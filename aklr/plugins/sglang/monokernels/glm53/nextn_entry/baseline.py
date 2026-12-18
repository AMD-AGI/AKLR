# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline


class Glm53NextnEntryBaseline(DistBaseline):
    """sglang's DeepseekModelNextN.forward up to its decoder layer, as a server of several ranks runs it on
    ROCm: embed_tokens (VocabParallelEmbedding.forward: its lookup kernel on this rank's rows of the table,
    then its TP group's all_reduce), enorm and hnorm (RMSNorm), torch.cat, and eh_proj, an nn.Linear without
    bias. setup makes the group as a server makes its own, with the communicators a server's has.
    """

    group: Any = None

    @classmethod
    def setup(cls) -> None:
        # on use: AKLR also loads without sglang
        from sglang.srt.distributed.parallel_state import init_model_parallel_group

        ranks = list(range(dist.get_world_size()))
        cls.group = init_model_parallel_group([ranks], torch.cuda.current_device(), "nccl", group_name="tp")

    @classmethod
    def teardown(cls) -> None:
        cls.group.destroy()
        cls.group = None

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
        from sglang.kernels.ops.embeddings.vocab_parallel_embedding import vocab_parallel_embedding

        vocab_rows = embed_weight.shape[0]
        start = dist.get_rank() * vocab_rows
        vocab = dist.get_world_size() * vocab_rows  # GLM-5.3 has no added tokens: their range is empty
        own = vocab_parallel_embedding(input_ids, embed_weight, start, start + vocab_rows, 0, vocab, vocab)
        e = self.group.all_reduce(own)
        x = torch.cat((_rms_norm(e, enorm_weight, eps), _rms_norm(hidden_states, hnorm_weight, eps)), dim=-1)
        return torch.nn.functional.linear(x, eh_proj_weight)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """sglang's RMSNorm with the weight, called as the model calls enorm and hnorm: it takes the way sglang
    takes on this machine, aiter's rmsnorm2d_fwd with SGLANG_USE_AITER set, as sglang's ROCm image sets it.
    """
    return torch.func.functional_call(_norm(weight.shape[0], eps), {"weight": weight}, (x,))


@functools.cache
def _norm(d_model: int, eps: float) -> torch.nn.Module:
    """Made once, as a model makes its own: making one fills a weight on the GPU, which no step does."""
    from sglang.srt.layers.layernorm import RMSNorm

    return RMSNorm(d_model, eps=eps)
