# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import SNRCriterion

TILE = 16  # the rows, and the bytes, of a tile of aiter's shuffle_weight
FP8_MAX = 448.0
ROWS_AT_ONCE = 512


class Qwen38QsaAttendPrefillReference(Reference):
    """In fp32, rounded where sglang rounds: the attention to bf16, its product with the gate to bf16, that to
    FP8 at the row's scale, and the output to bf16. A row with an empty list attends nothing: 0.
    """

    # the output is of a product in FP8: what sglang runs is at 32 to 36 dB on the workloads
    criteria = {"output": {torch.bfloat16: SNRCriterion(min_db=30)}}

    def run(
        self,
        q: torch.Tensor,
        gate: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        topk_indices: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        seq_lens: torch.Tensor,
        o_proj_weight: torch.Tensor,
        o_proj_weight_scale: torch.Tensor,
        scaling: float,
        max_extend_len: int,
        max_seq_len: int,
        total_seq_len: int,
        token_slot_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden, o_proj_in = o_proj_weight.shape
        tiles = o_proj_weight.float().reshape(hidden // TILE, o_proj_in // TILE, TILE, TILE)
        weight = tiles.transpose(1, 2).reshape(hidden, o_proj_in)
        output = torch.empty(q.shape[0], hidden, dtype=q.dtype)
        row_of = torch.arange(q.shape[0], device=q.device)
        request_of = torch.searchsorted(cu_seqlens_q[1:], row_of, right=True)
        for some in row_of.split(ROWS_AT_ONCE):
            requests, positions = request_of[some, None], topk_indices[some].long()
            listed, positions = positions >= 0, positions.clamp(min=0)
            if token_slot_table is None:
                kv_rows = cu_seqlens_q[requests] + positions
            else:
                kv_rows = token_slot_table[requests, positions]
            kv_rows = kv_rows.where(listed, 0)
            queries = q[some].float().unflatten(1, (k.shape[1], -1))
            attention = torch.empty_like(queries)
            for head in range(k.shape[1]):
                scores = scaling * queries[:, head] @ k[kv_rows, head].float().mT
                weights = scores.masked_fill(~listed[:, None], float("-inf")).softmax(-1)
                weights = weights.where(listed.any(1)[:, None, None], 0.0)
                values = v[kv_rows, head].float().where(listed[:, :, None], 0.0)
                attention[:, head] = weights @ values
            x = attention.to(q.dtype).float().flatten(1) * gate[some].float().sigmoid().flatten(1)
            x = x.to(q.dtype).float()
            scale = x.abs().amax(1, keepdim=True).clamp(min=1e-10) / FP8_MAX
            x = (x * (1 / scale)).clamp(-FP8_MAX, FP8_MAX).to(o_proj_weight.dtype).float()
            output[some] = (x @ weight.T * scale * o_proj_weight_scale.flatten()).to(q.dtype)
        return output
