# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import SNRCriterion

TILE = 16  # the rows, and the bytes, of a tile of aiter's shuffle_weight
FP8_MAX = 448.0
ROWS_AT_ONCE = 4  # of m: their keys and values are in memory at once


class Qwen38QsaAttendVerifyReference(Reference):
    """In fp32, rounded where sglang rounds: the attention to bf16, its product with the gate to bf16, that to
    FP8 at the row's scale, and the output to bf16.
    """

    # the output is of a product in FP8: what sglang runs is at 35 to 57 dB on the workloads
    criteria = {"output": {torch.bfloat16: SNRCriterion(min_db=30)}}

    def run(
        self,
        query: torch.Tensor,
        gate: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        req_to_token: torch.Tensor,
        row_requests: torch.Tensor,
        blocks: torch.Tensor,
        positions: torch.Tensor,
        sequence_lengths: torch.Tensor,
        o_proj_weight: torch.Tensor,
        o_proj_weight_scale: torch.Tensor,
        scaling: float,
        compress_ratio: int,
    ) -> torch.Tensor:
        seen = positions.long()[:, None] + 1
        of_a_block = torch.arange(compress_ratio)
        selected = blocks.long()[:, :, None] * compress_ratio + of_a_block
        selected = torch.where(blocks[:, :, None] >= 0, selected, -1).flatten(1)
        last = seen // compress_ratio * compress_ratio + of_a_block[:-1]
        tokens = torch.cat((selected, torch.where(last < seen, last, -1)), dim=1)
        attended = (tokens >= 0) & (tokens < sequence_lengths[:, None])
        slots = req_to_token[row_requests.long()[:, None], tokens * attended].long() * attended
        attention = torch.cat(
            [
                _attention(
                    query[rows], key_cache[slots[rows]], value_cache[slots[rows]], attended[rows], scaling
                )
                for rows in torch.arange(len(query)).split(ROWS_AT_ONCE)
            ]
        ).bfloat16()
        x = (attention.float() * gate.float().sigmoid()).bfloat16().float().flatten(1)
        scale = x.abs().amax(1, keepdim=True).clamp(min=1e-10) / FP8_MAX
        x = (x * (1 / scale)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()
        n, k = o_proj_weight.shape
        tiles = o_proj_weight.float().reshape(n // TILE, k // TILE, TILE, TILE)
        weight = tiles.transpose(1, 2).reshape(n, k)
        return (x @ weight.T * scale * o_proj_weight_scale.flatten()).to(query.dtype)


def _attention(
    query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, attended: torch.Tensor, scaling: float
) -> torch.Tensor:
    """[m, h, d] in fp32, of query [m, h, d] and keys, values [m, tokens, kv, d]."""
    groups = query.float().unflatten(1, (keys.shape[2], -1))
    scores = torch.einsum("mghd,mtgd->mght", groups, keys.float()) * scaling
    weights = scores.masked_fill(~attended[:, None, None], -torch.inf).softmax(-1)
    return torch.einsum("mght,mtgd->mghd", weights, values.float()).flatten(1, 2)
