# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What minimax_sparse_decode's contract says, in torch, in fp32: each row's positions of its KV head's selected
blocks below its visible length, their pool slots, and the softmax-weighted sum of their values; no rounding but
the output's."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["MinimaxSparseDecodeReference"]

# rows a step: bounds the gathered keys and values to about rows * topk * block_size * n_q_heads * head_dim floats
_ROWS_A_STEP = 4


class MinimaxSparseDecodeReference(OpReference):
    def reference(
        self, *, q, k_cache, v_cache, req_to_token, req_pool_indices, topk_indices, seq_lens, block_size=128, **_
    ):  # fmt: skip
        """Per row and query head: softmax over the attended tokens of its KV head (each named block's positions
        below the row's visible length, once per naming) of q . k * head_dim ** -0.5, applied to their v; 0 for a
        row that attends none."""
        n_rows, n_q_heads, head_dim = q.shape
        n_kv_heads = k_cache.shape[1]
        group = n_q_heads // n_kv_heads
        lengths = seq_lens.long().clamp(max=req_to_token.shape[1])[:, None, None]
        # [n_rows, n_kv_heads, topk * block_size]: each KV head's named positions of the row, -1 for none
        blocks = topk_indices.long().permute(1, 0, 2)
        offsets = torch.arange(block_size, device=q.device)
        positions = torch.where(blocks[..., None] >= 0, blocks[..., None] * block_size + offsets, -1).flatten(
            2
        )
        attended = (positions >= 0) & (positions < lengths)
        requests = req_pool_indices.long()[:, None, None]
        # the table may hold only part of the last block: positions it does not hold are not attended
        held = positions.clamp(min=0, max=req_to_token.shape[1] - 1)
        slots = torch.where(attended, req_to_token[requests, held].long(), 0)
        heads = torch.arange(n_kv_heads, device=q.device)[None, :, None]
        output = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
        for start in range(0, n_rows, _ROWS_A_STEP):
            rows = slice(start, start + _ROWS_A_STEP)
            keys = k_cache[slots[rows], heads].float()  # [rows, n_kv_heads, T, head_dim]
            values = v_cache[slots[rows], heads].float()
            # slot 0 stands in for the tokens not attended: whatever it holds stays out of the sum
            values = torch.where(attended[rows, :, :, None], values, 0.0)
            query = q[rows].float().unflatten(1, (n_kv_heads, group))  # [rows, n_kv_heads, group, head_dim]
            dots = torch.einsum("rkgd,rktd->rkgt", query, keys)
            dots = dots.masked_fill(~attended[rows, :, None, :], float("-inf"))
            scores = (dots - dots.amax(dim=-1, keepdim=True)) * head_dim**-0.5
            # weight 0 for the tokens not attended: every token of a row with none, whose scores are nan
            weights = torch.softmax(scores, dim=-1).masked_fill(~attended[rows, :, None, :], 0.0)
            output[rows] = torch.einsum("rkgt,rktd->rkgd", weights, values).flatten(1, 2)
        return {"output": output.to(q.dtype)}
