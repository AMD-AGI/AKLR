# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import SNRCriterion

CHUNK_VALUES = 2**28  # fp32 values of KV gathered at once: 1 GB

OUT_SNR = SNRCriterion(min_db=30)  # sglang's own kernel is 37 to 39 dB from this reference


class SparseMlaFwdReference(Reference):
    """out[0, i, h] = softmax(sm_scale * q[i, h] @ kv_i.T) @ kv_i[:, :d_v], q the latent then the RoPE part
    and kv_i the KV entries row i lists, in fp32; zeros for a row that lists none.
    """

    criteria = {"out": {torch.bfloat16: OUT_SNR}}

    def run(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        sm_scale: float,
        **unread: Any,
    ) -> torch.Tensor:
        rows, heads, d_v = q_nope.shape
        q = torch.cat([q_nope.float(), q_rope.float()], dim=-1)
        entries = kv.reshape(-1, kv.shape[-1])
        lists = indices.reshape(rows, -1)
        out = torch.empty(1, rows, heads, d_v, dtype=torch.bfloat16, device=q.device)
        rows_at_once = max(1, CHUNK_VALUES // (lists.shape[1] * entries.shape[1]))
        for some in torch.arange(rows, device=q.device).split(rows_at_once):
            listed = lists[some] >= 0  # [rows, topk]
            its = entries[lists[some].clamp(min=0).long()].float()  # [rows, topk, d_qk]
            scores = sm_scale * torch.einsum("rhd,rld->rhl", q[some], its)
            weights = scores.masked_fill(~listed[:, None, :], float("-inf")).softmax(dim=-1)
            weights = weights.nan_to_num(nan=0.0)  # of a row that lists none
            out[0, some] = torch.einsum("rhl,rld->rhd", weights, its[..., :d_v]).to(out.dtype)
        return out
