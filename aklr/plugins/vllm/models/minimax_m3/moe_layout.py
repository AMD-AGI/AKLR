# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""aiter's ``moe_sorting`` layout of a MoE's routes, as MiniMax-M3's glue front hands its two GEMM stages."""

from __future__ import annotations

from torch import Tensor

__all__ = ["moe_sorted_layout"]


def moe_sorted_layout(
    topk_ids: Tensor, topk_weights: Tensor, experts: int, block_m: int, length: int
) -> dict:
    """``topk_ids`` and ``topk_weights`` [rows, topk] as aiter's ``moe_sorting`` lays them out for a MoE's two GEMM
    stages, in sorted buffers of ``length`` entries: ``sorted_ids`` each expert's entries ``slot << 24 | row`` in row
    order, padded to whole blocks of ``block_m`` with ``topk << 24 | rows`` (an expert no row picks takes no block),
    ``sorted_weights`` the entries' weights (0 on padding), ``sorted_expert_ids`` a block's expert, ``num_valid_ids``
    [the padded entries, rows]. Entries past the padded ones are padding, blocks past them expert 0."""
    import torch

    rows, topk = topk_ids.shape
    ids, weights = topk_ids.to(torch.int64).cpu(), topk_weights.float().cpu()
    pad = (topk << 24) | rows
    cpu = torch.device("cpu")
    sorted_ids = torch.full((length,), pad, dtype=torch.int64, device=cpu)
    sorted_weights = torch.zeros(length, dtype=torch.float32, device=cpu)
    sorted_expert_ids = torch.zeros(length // block_m, dtype=torch.int64, device=cpu)
    at = 0
    for expert in range(experts):
        row, slot = (ids == expert).nonzero(as_tuple=True)  # row-major: in row order
        if not len(row):
            continue
        blocks = -(-len(row) // block_m)
        if at + blocks * block_m > length:
            raise ValueError(f"{length} sorted entries hold no more than {at} rows of the routes")
        sorted_ids[at : at + len(row)] = (slot << 24) | row
        sorted_weights[at : at + len(row)] = weights[row, slot]
        sorted_expert_ids[at // block_m : at // block_m + blocks] = expert
        at += blocks * block_m
    device = topk_ids.device
    return {
        "sorted_ids": sorted_ids.to(torch.int32).to(device),
        "sorted_weights": sorted_weights.to(device),
        "sorted_expert_ids": sorted_expert_ids.to(torch.int32).to(device),
        "num_valid_ids": torch.tensor([at, rows], dtype=torch.int32, device=cpu).to(device),
    }
