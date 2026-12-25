# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import SNRCriterion
from aklr.plugins.sglang.models.glm53.dsa.layout import bf16, fp8_linear, quantized

SCALING = 0.0625  # of the attention's scores: 256 ** -0.5, a head of the checkpoint having 256 values
ROWS_AT_ONCE = 64  # whose KV entries are in memory at once


class Glm53DsaAttendReference(Reference):
    """In fp32, rounded where sglang rounds: the attention and the heads' outputs to bf16, then to FP8 for the
    product that takes them.
    """

    # the output is of two products in FP8, and sglang rounds the softmax's weights to FP8 as well
    criteria = {"output": {torch.bfloat16: SNRCriterion(min_db=25)}}

    def run(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        w_vc: torch.Tensor,
        w_scale: torch.Tensor,
        o_proj_weight: torch.Tensor,
        o_proj_weight_scale_inv: torch.Tensor,
    ) -> torch.Tensor:
        latent = w_vc.shape[1]
        attended = torch.cat(
            [
                _attended(query[some].float(), kv_cache[:, 0], topk_indices[some].long(), latent)
                for some in torch.arange(len(query)).split(ROWS_AT_ONCE)
            ]
        )
        values = torch.einsum("rhl,hlv->rhv", quantized(bf16(attended)), w_vc.float() * w_scale)
        output = fp8_linear(bf16(values).flatten(1), o_proj_weight, o_proj_weight_scale_inv)
        return output.to(torch.bfloat16)


def _attended(query: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor, latent: int) -> torch.Tensor:
    """The attention over the entries at slots [rows, heads, latent]; 0 where a row has none."""
    entries = cache[slots.clamp(min=0)].float()
    scores = torch.einsum("rhd,rtd->rht", query, entries) * SCALING
    weights = scores.masked_fill(slots[:, None] < 0, -torch.inf).softmax(-1).nan_to_num(0.0)
    return torch.einsum("rht,rtl->rhl", weights, entries[..., :latent])
