# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference
from aklr.core.operator.criteria import BF16_SNR


class KimiK3DCPCombineReference(DistReference):
    """The merge in float32, the sum in the ranks' order, rounded to bf16 once."""

    criteria = {"out": {torch.bfloat16: BF16_SNR}}

    def run(
        self,
        partials: torch.Tensor,
        lse: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        out.copy_(_merge(partials, lse, seq_lens, query_start_loc))


class KimiK3DCPCombineGateReference(DistReference):
    """The projection, the merge and the gate in float32, each rounded to bf16 as vLLM rounds."""

    criteria = {"out": {torch.bfloat16: BF16_SNR}}

    def run(
        self,
        partials: torch.Tensor,
        lse: torch.Tensor,
        w_uv: torch.Tensor,
        gate: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        values = torch.einsum("mhl,hlv->mhv", partials.float(), w_uv.float()).to(torch.bfloat16)
        merged = _merge(values, lse, seq_lens, query_start_loc).flatten(1)
        out.copy_(merged.float() * gate.float().sigmoid())


def _merge(
    partials: torch.Tensor, lse: torch.Tensor, seq_lens: torch.Tensor, query_start_loc: torch.Tensor
) -> torch.Tensor:
    rows = torch.arange(len(partials), device=partials.device)
    is_empty = rows >= query_start_loc[-1]
    if len(seq_lens):
        request = torch.searchsorted(query_start_loc[1:], rows, right=True).clamp(max=len(seq_lens) - 1)
        is_empty |= seq_lens[request] == 0
    counts = lse.isfinite() & ~is_empty[:, None]
    parts, weights = _exchange(partials).float(), _exchange(lse.where(counts, -torch.inf))
    weights = weights.softmax(0).nan_to_num(0.0)[..., None]  # NaN where no rank has a key
    return (weights * parts.where(weights != 0, 0.0)).sum(0).to(partials.dtype)


def _exchange(every_head: torch.Tensor) -> torch.Tensor:
    """What every rank holds of the heads this rank keeps, by rank."""
    ranks = dist.get_world_size()
    sent = [part.contiguous() for part in every_head.chunk(ranks, dim=1)]
    received = [torch.empty_like(sent[0]) for _ in range(ranks)]
    dist.all_to_all(received, sent)
    return torch.stack(received)
