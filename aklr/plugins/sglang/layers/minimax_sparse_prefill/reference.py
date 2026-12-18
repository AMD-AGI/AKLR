# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What minimax_sparse_prefill's contract says, in torch, in fp32: per request, its context's keys and values
read through its row of req_to_token, and per new row the softmax over the keys of its named blocks up to its own
position; no rounding but the output's."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["MinimaxSparsePrefillReference"]

_BLOCK = 128
# rows a step: bounds the scores to about rows * n_q_heads * context floats
_ROWS_A_STEP = 256


def _named_blocks(lists, blocks):
    """[rows, n_kv_heads, blocks] bool: whether a row's list (per KV head) names each block of the context."""
    valid = (lists >= 0) & (lists < blocks)
    named = torch.zeros((*lists.shape[:2], blocks + 1), dtype=torch.bool, device=lists.device)
    named.scatter_(2, torch.where(valid, lists, blocks), True)
    return named[..., :blocks]


class MinimaxSparsePrefillReference(OpReference):
    def reference(
        self, *, q, k_cache, v_cache, req_to_token, slot_ids, topk_idx, cu_seqlens, seq_lens, prefix_lens,
        sm_scale, k_scale=1.0, v_scale=1.0, **_,
    ):  # fmt: skip
        """Per request and new row: softmax of q . k * k_scale * sm_scale over the keys at positions up to the
        row's own whose block its list names, applied to v * v_scale; 0 for a row that attends none."""
        group = q.shape[1] // k_cache.shape[1]
        output = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
        offsets, contexts = cu_seqlens.tolist(), seq_lens.tolist()
        for b, (start, end) in enumerate(zip(offsets, offsets[1:])):
            context, prefix = contexts[b], int(prefix_lens[b])
            slots = req_to_token[slot_ids[b], :context].long()
            keys = (k_cache[slots].float() * float(k_scale)).repeat_interleave(
                group, dim=1
            )  # [context, heads, dim]
            values = (v_cache[slots].float() * float(v_scale)).repeat_interleave(group, dim=1)
            key_positions = torch.arange(context, device=q.device)
            blocks = -(-context // _BLOCK)
            for first in range(start, end, _ROWS_A_STEP):
                rows = slice(first, min(first + _ROWS_A_STEP, end))
                positions = prefix + torch.arange(rows.start - start, rows.stop - start, device=q.device)
                named = _named_blocks(topk_idx[:, rows].permute(1, 0, 2).long(), blocks)
                named = named.repeat_interleave(group, dim=1)[
                    ..., key_positions // _BLOCK
                ]  # [rows, heads, context]
                attended = named & (key_positions <= positions[:, None, None])
                scores = torch.einsum("rhd,khd->rhk", q[rows].float(), keys) * float(sm_scale)
                scores = scores.masked_fill(~attended, float("-inf"))
                weights = torch.softmax(scores, dim=-1).nan_to_num(0.0)
                output[rows] = torch.einsum("rhk,khd->rhd", weights, values)
        return {"out": output.to(q.dtype)}
