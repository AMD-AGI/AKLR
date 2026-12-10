# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What minimax_m3_sparse_attn's contract says, in torch, in float32: each row's selected blocks gathered from
its sequence's pages, their keys and values dequantized with the scales, the keys past the row's position or the
sequence masked; no rounding but the output's."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["MinimaxM3SparseAttnReference"]

# rows a step: bounds the gathered keys and values to about rows * topk * page_size * head_dim floats each
_ROWS_A_STEP = 64


class MinimaxM3SparseAttnReference(OpReference):
    def reference(
        self, *, q, kv_cache, topk_indices, block_table, cu_seqlens, seq_lens, k_scale, v_scale, sm_scale, **_,
    ):  # fmt: skip
        """Per row and query head: softmax over the row's visible keys of q . k * sm_scale, applied to their v;
        0 for a row that sees none."""
        n_tokens, n_heads, head_dim = q.shape
        n_kv_heads, page_size = kv_cache.shape[1], kv_cache.shape[2]
        group = n_heads // n_kv_heads
        offsets = cu_seqlens.long().tolist()
        lengths = seq_lens.long().tolist()
        k_scale, v_scale = k_scale.float().reshape(()), v_scale.float().reshape(())
        within = torch.arange(page_size, device=q.device)
        output = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
        for seq, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:])):
            prefix = lengths[seq] - (end - begin)
            for start in range(begin, end, _ROWS_A_STEP):
                rows = torch.arange(start, min(end, start + _ROWS_A_STEP), device=q.device)
                query_position = (prefix + rows - begin)[:, None, None]
                for head in range(n_kv_heads):
                    blocks = topk_indices[head, rows].long()  # [rows, topk]
                    named = blocks >= 0
                    pages = block_table[seq, blocks.clamp(min=0)].long()
                    positions = blocks[..., None] * page_size + within  # [rows, topk, page_size]
                    visible = named[..., None] & (positions <= query_position) & (positions < lengths[seq])
                    visible = visible.flatten(1)
                    kv = kv_cache[pages, head].float()  # [rows, topk, page_size, 2 * head_dim]
                    keys = kv[..., :head_dim].flatten(1, 2) * k_scale
                    values = kv[..., head_dim:].flatten(1, 2) * v_scale
                    # unread pages may hold any finite bytes: what a masked key holds stays out of the sum
                    values = torch.where(visible[..., None], values, 0.0)
                    heads = slice(head * group, (head + 1) * group)
                    dots = torch.einsum("rhd,rtd->rht", q[rows, heads].float(), keys)
                    dots = dots.masked_fill(~visible[:, None, :], float("-inf"))
                    scores = (dots - dots.amax(dim=-1, keepdim=True)) * float(sm_scale)
                    # weight 0 for every key of a row with none visible, whose scores are nan
                    weights = torch.softmax(scores, dim=-1).masked_fill(~visible[:, None, :], 0.0)
                    output[rows, heads] = torch.einsum("rht,rtd->rhd", weights, values)
        return {"output": output.to(q.dtype)}
