# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What qsa_sparse_decode's contract says, in torch, in fp32: each row's positions (its blocks expanded, then
its incomplete last block), their pool slots, and the softmax-weighted sum of their values; no rounding but
the output's."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["QsaSparseDecodeReference", "attended_positions"]

# rows a step: bounds the gathered keys and values to about rows * topk * ratio * n_q_heads * head_dim floats
_ROWS_A_STEP = 4


def attended_positions(topk_indices, seq_lens, compress_ratio):
    """[n_rows, T] int64: each row's attended logical positions, -1 for none. compress_ratio 1: the valid entries
    (0 <= p < seq_len) among the row's first `count` columns, count being how many valid entries the row has (sglang
    packs a row as if its valid entries were a prefix). compress_ratio c > 1: entry b names c*b .. c*b + c - 1
    (none for b < 0), then c - 1 columns for c * (seq_len // c) .. seq_len - 1."""
    entries = topk_indices.long()
    lengths = seq_lens.long()[:, None]
    ratio = int(compress_ratio)
    if ratio == 1:
        named = (entries >= 0) & (entries < lengths)
        columns = torch.arange(entries.shape[1], device=entries.device)
        return torch.where(named & (columns < named.sum(dim=1, keepdim=True)), entries, -1)
    offsets = torch.arange(ratio, device=entries.device)
    blocks = torch.where(entries[..., None] >= 0, entries[..., None] * ratio + offsets, -1).flatten(1)
    tail = lengths // ratio * ratio + torch.arange(ratio - 1, device=entries.device)
    positions = torch.cat((blocks, tail), dim=1)
    return torch.where((positions >= 0) & (positions < lengths), positions, -1)


class QsaSparseDecodeReference(OpReference):
    def reference(
        self, *, q, k_cache, v_cache, req_to_token, req_pool_indices, topk_indices, seq_lens, sm_scale,
        compress_ratio=1, **_,
    ):  # fmt: skip
        """Per row and query head: softmax over the attended tokens of q . k * sm_scale (each named token once
        per naming), applied to their v; 0 for a row that attends none. The scale multiplies each score's
        distance from the row's largest, which the softmax reads alone: no product passes float32 that q . k
        does not, and a q . k that does shows as nan."""
        positions = attended_positions(topk_indices, seq_lens, compress_ratio)
        attended = positions >= 0
        requests = req_pool_indices.long()[:, None]
        slots = torch.where(attended, req_to_token[requests, positions.clamp(min=0)].long(), 0)
        group = q.shape[1] // k_cache.shape[1]
        output = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
        for start in range(0, q.shape[0], _ROWS_A_STEP):
            rows = slice(start, start + _ROWS_A_STEP)
            keys = k_cache[slots[rows]].float().repeat_interleave(group, dim=2)  # [rows, T, n_q_heads, dim]
            values = v_cache[slots[rows]].float().repeat_interleave(group, dim=2)
            # slot 0 stands in for the tokens not attended: whatever it holds stays out of the sum
            values = torch.where(attended[rows, :, None, None], values, 0.0)
            dots = torch.einsum("rhd,rthd->rht", q[rows].float(), keys)
            dots = dots.masked_fill(~attended[rows, None, :], float("-inf"))
            scores = (dots - dots.amax(dim=-1, keepdim=True)) * float(sm_scale)
            # weight 0 for the tokens not attended: every token of a row with none, whose scores are nan
            weights = torch.softmax(scores, dim=-1).masked_fill(~attended[rows, None, :], 0.0)
            output[rows] = torch.einsum("rht,rthd->rhd", weights, values)
        return {"output": output.to(q.dtype)}
