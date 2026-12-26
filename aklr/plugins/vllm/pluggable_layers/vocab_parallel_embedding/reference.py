# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, EqualCriterion


def padded_vocab_sizes(num_embeddings: int, org_vocab_size: int, padding_size: int) -> tuple[int, int]:
    """The base vocabulary padded to padding_size, and the whole table: the padded base and the added
    ids, padded again, as vLLM's VocabParallelEmbedding pads them.
    """
    org_padded = -(-org_vocab_size // padding_size) * padding_size
    added = num_embeddings - org_vocab_size
    return org_padded, -(-(org_padded + added) // padding_size) * padding_size


def layer_rank(tp_size: int) -> int:
    """The layer's rank among its tp_size: torch.distributed's where the ranks are the layer's TP group, 0
    for a layer with TP disabled.
    """
    return dist.get_rank() if tp_size > 1 else 0


class VocabParallelEmbeddingReference(DistReference):
    """Each id's row, taken from this rank's rows where its base or added range holds the id, else 0; where
    summed, the ranks' outputs summed by torch.distributed. A row has one holder, so the sum is exact.
    """

    criteria = {
        "output": {
            torch.bfloat16: EqualCriterion(),
            torch.float16: EqualCriterion(),
            torch.float32: EqualCriterion(),
        }
    }

    def run(
        self,
        input_: torch.Tensor,
        tp_size: int,
        num_embeddings: int,
        org_vocab_size: int,
        padding_size: int,
        reduce_results: bool,
        embedding_dim: int,
        params_dtype: torch.dtype,
        quant_method: str,
        weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert weight is not None  # the operator takes no layer without one
        ids = input_.long()
        if tp_size == 1:
            return weight[ids]
        org_padded, total_padded = padded_vocab_sizes(num_embeddings, org_vocab_size, padding_size)
        org_rows = org_padded // tp_size
        added_rows = (total_padded - org_padded) // tp_size
        rank = layer_rank(tp_size)
        org_start, org_end = (min(i * org_rows, org_vocab_size) for i in (rank, rank + 1))
        added_start, added_end = (
            min(org_vocab_size + i * added_rows, num_embeddings) for i in (rank, rank + 1)
        )
        in_org = (ids >= org_start) & (ids < org_end)
        in_added = (ids >= added_start) & (ids < added_end)
        rows = torch.where(in_org, ids - org_start, torch.where(in_added, org_rows + ids - added_start, 0))
        output = weight[rows]
        output[~(in_org | in_added)] = 0
        if reduce_results:
            dist.all_reduce(output)
        return output
