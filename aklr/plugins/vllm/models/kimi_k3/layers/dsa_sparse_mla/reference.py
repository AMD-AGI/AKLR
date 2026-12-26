# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, Reference
from aklr.core.operator.criteria import SNRCriterion, ToleranceCriterion

LATENT, GROUP = 512, 128  # an fp8_ds_mla record: its e4m3 values, and those of a scale
ROWS = 64  # rows computed at once: the KV rows of one are 5 MB in float32


class KimiK3DSASparseMLAReference(Reference):
    """The scores, the softmax and the sum in float32, on values rounded to bf16, the output rounded once."""

    criteria = {
        # the kernels round the softmax's weights to bf16 before the sum, as AITER's does
        "out": {torch.bfloat16: SNRCriterion(min_db=40)},
        "lse": {torch.float32: ToleranceCriterion(atol=1e-3, rtol=1e-3)},
    }

    def run(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        req_id: torch.Tensor,
        block_table: torch.Tensor,
        ranks: int,
        dcp_rank: int,
        interleave: int,
        block_size: int,
        block_stride_rows: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, is_here = _kv_rows(
            topk_indices, req_id, block_table, ranks, dcp_rank, interleave, block_size, block_stride_rows
        )
        out, lse = _attend_all(q, kv_cache, rows, is_here, scale)
        return out.to(q.dtype), lse


class KimiK3DSATokenShardReference(DistReference):
    """The scores, the softmax and the sum in float32, on values rounded to bf16, the sum over every rank's
    tokens rounded once, then the projection in float32, rounded.
    """

    # vLLM rounds each rank's sum and its projection before it merges them, the kernels theirs once
    criteria = {"out": {torch.bfloat16: SNRCriterion(min_db=40)}}

    def run(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        req_id: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        w_uv: torch.Tensor,
        block_size: int,
        block_stride_rows: int,
        scale: float,
        out: torch.Tensor,
    ) -> None:
        ranks, rank, own = dist.get_world_size(), dist.get_rank(), q.shape[1]
        heads = [torch.empty_like(q) for _ in range(ranks)]
        dist.all_gather(heads, q.contiguous())
        rows, is_here = _kv_rows(
            topk_indices, req_id, block_table, ranks, rank, 1, block_size, block_stride_rows
        )
        # the softmax over every rank's tokens is that over a rank's, times the softmax of their lse
        partial, lse = _attend_all(torch.cat(heads, dim=1), kv_cache, rows, is_here, scale)
        weights = _exchange(lse).softmax(0).nan_to_num(0.0)  # NaN where a row has no token
        latent = (weights[..., None] * _exchange(partial)).sum(0).to(q.dtype)
        projection = w_uv[rank * own : (rank + 1) * own]
        out.copy_(torch.einsum("mhl,hlv->mhv", latent.float(), projection.float()))


def _exchange(every_head: torch.Tensor) -> torch.Tensor:
    """What every rank holds of the heads this rank keeps, by rank."""
    ranks = dist.get_world_size()
    sent = [part.contiguous() for part in every_head.chunk(ranks, dim=1)]
    received = [torch.empty_like(sent[0]) for _ in range(ranks)]
    dist.all_to_all(received, sent)
    return torch.stack(received)


def _kv_rows(
    topk_indices: torch.Tensor,
    req_id: torch.Tensor,
    block_table: torch.Tensor,
    ranks: int,
    dcp_rank: int,
    interleave: int,
    block_size: int,
    block_stride_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The KV row of each token on this rank, and whether it is here."""
    position = topk_indices.long()
    is_here = (position >= 0) & (position // interleave % ranks == dcp_rank)
    index = position // (ranks * interleave) * interleave + position % interleave
    index = index.where(is_here, 0)
    blocks = block_table.long()[req_id.long()].gather(1, index // block_size)
    return blocks * block_stride_rows + index % block_size, is_here


def _attend_all(
    q: torch.Tensor, kv_cache: torch.Tensor, rows: torch.Tensor, is_here: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    parts = [
        _attend(q[i : i + ROWS].float(), kv_cache, rows[i : i + ROWS], is_here[i : i + ROWS], scale)
        for i in range(0, len(q), ROWS)
    ]
    outs, lses = zip(*parts, strict=True)
    return torch.cat(outs), torch.cat(lses)


def _attend(
    q: torch.Tensor, kv_cache: torch.Tensor, rows: torch.Tensor, is_here: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    records = kv_cache[rows]
    scales_end = LATENT + 4 * (LATENT // GROUP)
    values = records[..., :LATENT].contiguous().view(torch.float8_e4m3fn).float()
    scales = records[..., LATENT:scales_end].contiguous().view(torch.float32)
    value = (values * scales.repeat_interleave(GROUP, dim=-1)).to(torch.bfloat16).float()
    rope = records[..., scales_end:].contiguous().view(torch.bfloat16).float()
    scores = q @ torch.cat((value, rope), dim=-1).mT * scale
    scores = scores.masked_fill(~is_here[:, None], -torch.inf)
    lse = scores.logsumexp(-1)
    weights = (scores - lse[..., None]).exp().masked_fill(~is_here[:, None], 0)
    return weights @ value, lse
