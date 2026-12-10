# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What qsa_sparse_prefill's contract says, in torch, in fp32: each row's request and position, its attended
positions (each distinct one once), their pool slots, and the softmax-weighted sum of their values; no rounding but
the output's."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["QsaSparsePrefillReference", "attended_positions", "row_requests"]

# rows a step: bounds the gathered keys and values to about rows * topk * n_kv_heads * head_dim floats each
_ROWS_A_STEP = 16


def row_requests(cu_seqlens_q, seq_lens, n_rows):
    """(request, position) of every row, int64 [n_rows] each."""
    starts = cu_seqlens_q.long()
    lengths = starts.diff()
    request = torch.repeat_interleave(
        torch.arange(lengths.numel(), device=starts.device), lengths, output_size=n_rows
    )
    position = (
        seq_lens.long()[request]
        - lengths[request]
        + torch.arange(n_rows, device=starts.device)
        - starts[request]
    )
    return request, position


def attended_positions(topk_indices, cu_seqlens_q, seq_lens):
    """[n_rows, topk] int64: each row's attended positions, -1 for none: the entries p of its first
    min(topk, position + 1) columns with 0 <= p < its request's seq_len, each distinct p once (at its first column)."""
    entries = topk_indices.long()
    request, position = row_requests(cu_seqlens_q, seq_lens, entries.shape[0])
    columns = torch.arange(entries.shape[1], device=entries.device)
    named = (columns < position[:, None] + 1) & (entries >= 0) & (entries < seq_lens.long()[request][:, None])
    positions = torch.where(named, entries, -1)
    # a repeat counts once: drop every copy past the first (stable sort keeps the column order of equal entries)
    ordered, order = positions.sort(dim=1, stable=True)
    repeat = torch.zeros_like(named)
    repeat[:, 1:] = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)
    repeat = torch.zeros_like(named).scatter(1, order, repeat)
    return torch.where(repeat, -1, positions)


class QsaSparsePrefillReference(OpReference):
    def reference(
        self, *, q, k_cache, v_cache, req_to_token, req_pool_indices, cu_seqlens_q, seq_lens, topk_indices,
        sm_scale, **_,
    ):  # fmt: skip
        """Per row and query head: softmax over the attended tokens of q . k * sm_scale, applied to their v; 0 for
        a row that attends none. The scale multiplies each score's distance from the row's largest, taken in float64
        (a distance of two float32 scores, or its product with the scale, may pass float32 where the scaled one does
        not), which the softmax reads alone; a q . k that passes float32 shows as nan."""
        positions = attended_positions(topk_indices, cu_seqlens_q, seq_lens)
        attended = positions >= 0
        request, _ = row_requests(cu_seqlens_q, seq_lens, q.shape[0])
        requests = req_pool_indices.long()[request][:, None]
        slots = torch.where(attended, req_to_token[requests, positions.clamp(min=0)].long(), 0)
        n_kv_heads = k_cache.shape[1]
        group = q.shape[1] // n_kv_heads
        output = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
        for start in range(0, q.shape[0], _ROWS_A_STEP):
            rows = slice(start, start + _ROWS_A_STEP)
            keys = k_cache[slots[rows]].float()  # [rows, T, n_kv_heads, dim]
            # slot 0 stands in for the tokens not attended: whatever it holds stays out of the sum
            values = torch.where(attended[rows, :, None, None], v_cache[slots[rows]].float(), 0.0)
            queries = q[rows].float().unflatten(1, (n_kv_heads, group))  # [rows, n_kv_heads, group, dim]
            dots = torch.einsum("rkgd,rtkd->rkgt", queries, keys)
            dots = dots.masked_fill(~attended[rows, None, None, :], float("-inf"))
            distances = dots.double() - dots.amax(dim=-1, keepdim=True).double()
            scores = (distances * float(sm_scale)).float()
            # weight 0 for the tokens not attended: every token of a row with none, whose scores are nan
            weights = torch.softmax(scores, dim=-1).masked_fill(~attended[rows, None, None, :], 0.0)
            output[rows] = torch.einsum("rkgt,rtkd->rkgd", weights, values).flatten(1, 2)
        return {"output": output.to(q.dtype)}
