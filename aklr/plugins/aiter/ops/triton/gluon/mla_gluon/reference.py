# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference, ToleranceCriterion
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, FP32_TOLERANCE

LATENT = 512
ROPE = 64


class MlaPagedDecodeReference(Reference):
    """Attention in float32, request by request, each query over the rows it reads."""

    criteria = {
        "o": {
            torch.bfloat16: BF16_TOLERANCE,
            torch.float16: FP16_TOLERANCE,
            torch.float32: ToleranceCriterion(atol=1e-2, rtol=1e-2),  # from bf16 queries: as in bf16
        },
        "lse": {torch.float32: FP32_TOLERANCE},
    }

    def run(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c: torch.Tensor,
        o: torch.Tensor,
        page_table: torch.Tensor,
        seq_info: torch.Tensor,
        sm_scale: float,
        k_pe: torch.Tensor | None = None,
        kv_pe_offset: int = LATENT,
        use_2d_view: bool = True,
        kv_scale: float = 1.0,
        min_kv_seq_len: int = 1,
        return_lse: bool = False,
    ) -> torch.Tensor:
        query = torch.cat((q_nope, q_pe), dim=-1).float()  # (batch, queries, heads, 576)
        batch, queries, heads, _ = query.shape
        output = torch.zeros(batch, queries, heads, LATENT, device=query.device)
        lse = torch.full((batch, queries, heads), -torch.inf, device=query.device)
        rope_source = kv_c if k_pe is None else k_pe
        lengths = seq_info.tolist()
        for request in range(batch):
            if use_2d_view:
                rows = page_table[request, : lengths[request]]
            else:
                rows = page_table.flatten()[lengths[request] : lengths[request + 1]]
            rows = rows.long()
            latent = kv_c[rows, :LATENT].float() * kv_scale
            rope = rope_source[rows, kv_pe_offset : kv_pe_offset + ROPE].float() * kv_scale
            keys = torch.cat((latent, rope), dim=-1)
            for i in range(queries):
                seen = rows.shape[0] - queries + i + 1
                if seen <= 0:
                    continue
                scores = query[request, i] @ keys[:seen].T * sm_scale
                output[request, i] = scores.softmax(dim=-1) @ latent[:seen]
                lse[request, i] = scores.logsumexp(dim=-1)
        o.copy_(output)
        return lse if return_lse else torch.empty(0, dtype=torch.float32, device=query.device)
