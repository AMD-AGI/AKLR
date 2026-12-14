# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What minimax_m3_index_score's contract says, in torch, in float32: each row's dot products with its sequence's
index keys, read through the block table, those past the row's position masked, the max taken per block."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["MinimaxM3IndexScoreReference"]

# rows a step: bounds the dot products to about rows * score_blocks * page_size floats per head
_ROWS_A_STEP = 512


class MinimaxM3IndexScoreReference(OpReference):
    def reference(self, *, q, index_cache, block_table, cu_seqlens, seq_lens, score, **_):
        """-inf where a row sees no key of the block."""
        n_tokens, n_heads, _ = q.shape
        page_size = index_cache.shape[1]
        n_blocks = score.shape[-1]
        out = torch.full((n_heads, n_tokens, n_blocks), float("-inf"), dtype=torch.float32, device=q.device)
        offsets = cu_seqlens.long().tolist()
        lengths = seq_lens.long().tolist()
        for seq, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:])):
            prefix = lengths[seq] - (end - begin)
            seen = -(-lengths[seq] // page_size)
            keys = (
                index_cache[block_table[seq, :seen].long()].float().flatten(0, 1)
            )  # [seen * page_size, dim]
            positions = torch.arange(keys.shape[0], device=q.device)
            for start in range(begin, end, _ROWS_A_STEP):
                rows = torch.arange(start, min(end, start + _ROWS_A_STEP), device=q.device)
                visible = positions[None, :] <= (prefix + rows - begin)[:, None]
                dots = torch.einsum("rhd,kd->hrk", q[rows].float(), keys)
                dots = dots.masked_fill(~visible[None], float("-inf"))
                out[:, rows, :seen] = dots.unflatten(-1, (seen, page_size)).amax(dim=-1)
        return {"score": out}
