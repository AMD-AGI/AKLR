# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline


class Glm53EmbedBaseline(DistBaseline):
    """sglang's embed_tokens, as VocabParallelEmbedding.forward runs it on a server of several ranks: its
    lookup kernel on this rank's rows of the table, then its TP group's all_reduce. setup makes the group as
    a server makes its own, with the communicators a server's has.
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

    def run(self, input_ids: torch.Tensor, embed_weight: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.embeddings.vocab_parallel_embedding import vocab_parallel_embedding

        vocab_rows = embed_weight.shape[0]
        start = dist.get_rank() * vocab_rows
        vocab = dist.get_world_size() * vocab_rows  # GLM-5.3 has no added tokens: their range is empty
        own = vocab_parallel_embedding(input_ids, embed_weight, start, start + vocab_rows, 0, vocab, vocab)
        return self.group.all_reduce(own)
