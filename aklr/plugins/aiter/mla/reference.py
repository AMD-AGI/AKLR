# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import FP32_TOLERANCE, SNRCriterion, ToleranceCriterion

CHUNK_VALUES = 2**28  # fp32 values of KV gathered at once: 1 GB

O_SNR = SNRCriterion(min_db=30)  # aiter's own kernel is 36 to 41 dB from this reference
LSE_TOLERANCE = ToleranceCriterion(atol=1e-3, rtol=1e-3)  # of scores from fp8 q and KV


class MlaDecodeFwdReference(Reference):
    """o[t, h] = softmax(sm_scale * q[t, h] @ kv_t.T) @ kv_t[:, :d_v] and lse[t, h] the log of the
    softmax's sum, in fp32, kv_t the entries of query t's request at no later place than it, as the
    Definition places them. The schedule and the switches the definition takes at one value change
    nothing of it; logits are not asked for, so None, and lse None unless return_lse.
    """

    criteria = {
        "o": {torch.bfloat16: O_SNR},
        "logits": {torch.float32: FP32_TOLERANCE},
        "lse": {torch.float32: LSE_TOLERANCE},
    }

    def run(
        self,
        q: torch.Tensor,
        kv_buffer: torch.Tensor,
        o: torch.Tensor,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        sm_scale: float | None,
        q_scale: torch.Tensor,
        kv_scale: torch.Tensor,
        return_lse: bool,
        g_kv_indptr: torch.Tensor | None,
        cp_world_size: int,
        cp_rank: int,
        **unread: Any,
    ) -> tuple[None, torch.Tensor | None]:
        d_qk, d_v = q.shape[-1], o.shape[-1]
        sm_scale = d_qk**-0.5 if sm_scale is None else sm_scale
        entries = kv_buffer.reshape(-1, d_qk)
        starts, lengths = kv_indptr[:-1].long(), kv_indptr.diff().long()
        tokens = lengths if g_kv_indptr is None else g_kv_indptr.diff().long()
        queries = qo_indptr.diff().long()
        request = torch.repeat_interleave(torch.arange(queries.shape[0], device=q.device), queries)
        # where each query row sits among its request's tokens: its queries are the last of them
        place = (
            tokens[request]
            - queries[request]
            + torch.arange(q.shape[0], device=q.device)
            - qo_indptr[request]
        )
        lse = torch.full(q.shape[:2], float("-inf"), device=q.device) if return_lse else None
        longest = max(int(lengths.max()), 1)
        position = torch.arange(longest, device=q.device)
        rows_at_once = max(1, CHUNK_VALUES // (longest * d_qk))
        for rows in torch.arange(q.shape[0], device=q.device).split(rows_at_once):
            ours = request[rows]
            # [rows, longest]: whether the request has that many entries, and the row sees that one
            listed = (position < lengths[ours, None]) & (
                position * cp_world_size + cp_rank <= place[rows, None]
            )
            numbers = kv_indices[(starts[ours, None] + position).clamp(max=kv_indices.shape[0] - 1)]
            kv = entries[numbers.long()].float() * kv_scale  # [rows, longest, d_qk]
            scores = sm_scale * torch.einsum("rhd,rld->rhl", q[rows].float() * q_scale, kv)
            scores = scores.masked_fill(~listed[:, None, :], float("-inf"))
            # a row seeing no entry: zeros, lse -inf; aiter's own kernel leaves o as it was under its
            # schedule, so the Initializer makes none
            weights = scores.softmax(dim=-1).nan_to_num(nan=0.0)
            o[rows] = torch.einsum("rhl,rld->rhd", weights, kv[..., :d_v]).to(o.dtype)
            if lse is not None:
                lse[rows] = scores.logsumexp(dim=-1)
        return None, lse
