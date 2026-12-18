# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import FP32_TOLERANCE, SNRCriterion

CHUNK_VALUES = 2**28  # fp32 values of KV gathered at once: 1 GB

O_SNR = SNRCriterion(min_db=30)  # aiter's own kernel is 36 to 41 dB from this reference


class MlaDecodeFwdReference(Reference):
    """o[i, h] = softmax(sm_scale * q[i, h] @ kv_i.T) @ kv_i[:, :d_v], kv_i the KV entries of row i, in
    fp32. The schedule and the switches the definition takes at one value change nothing of it; logits
    and lse are not asked for, so None.
    """

    criteria = {
        "o": {torch.bfloat16: O_SNR},
        "logits": {torch.float32: FP32_TOLERANCE},
        "lse": {torch.float32: FP32_TOLERANCE},
    }

    def run(
        self,
        q: torch.Tensor,
        kv_buffer: torch.Tensor,
        o: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        sm_scale: float | None,
        q_scale: torch.Tensor,
        kv_scale: torch.Tensor,
        **unread: Any,
    ) -> tuple[None, None]:
        d_qk, d_v = q.shape[-1], o.shape[-1]
        sm_scale = d_qk**-0.5 if sm_scale is None else sm_scale
        entries = kv_buffer.reshape(-1, d_qk)
        starts, lengths = kv_indptr[:-1].long(), (kv_indptr[1:] - kv_indptr[:-1]).long()
        longest = int(lengths.max())
        position = torch.arange(longest, device=q.device)
        rows_at_once = max(1, CHUNK_VALUES // (max(longest, 1) * d_qk))
        for rows in torch.arange(q.shape[0], device=q.device).split(rows_at_once):
            listed = position < lengths[rows, None]  # [rows, longest]: whether the row has that many
            numbers = kv_indices[(starts[rows, None] + position).clamp(max=kv_indices.shape[0] - 1)]
            kv = entries[numbers.long()].float() * kv_scale  # [rows, longest, d_qk]
            scores = sm_scale * torch.einsum("rhd,rld->rhl", q[rows].float() * q_scale, kv)
            weights = scores.masked_fill(~listed[:, None, :], float("-inf")).softmax(dim=-1)
            # a row with no KV is not defined: aiter leaves its o as it was with its schedule, zeros it
            # without; zeros here, and the Initializer makes none
            weights = weights.nan_to_num(nan=0.0)
            o[rows] = torch.einsum("rhl,rld->rhd", weights, kv[..., :d_v]).to(o.dtype)
        return None, None
