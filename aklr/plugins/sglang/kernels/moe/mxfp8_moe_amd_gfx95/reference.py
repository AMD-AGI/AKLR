# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import SNRCriterion

BLOCK = 32  # values a scale is of

OUT_SNR = SNRCriterion(min_db=40)  # sglang's own function is 54 to 69 dB from this reference


def mxfp8(x: torch.Tensor) -> torch.Tensor:
    """x in MXFP8, as fp32: fp8 e4m3 values at a scale 2**ceil(log2(amax / 448)) per BLOCK of a row."""
    blocks = x.unflatten(-1, (-1, BLOCK))
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=torch.finfo(torch.float32).tiny)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448)).clamp(-127, 127))
    return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).flatten(-2)


def weight(values: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """An MXFP8 weight in fp32: its values times 2**(byte - 127), a byte per BLOCK of a row."""
    return values.float() * torch.exp2(scale.float() - 127).repeat_interleave(BLOCK, dim=-1)


class FusedMoeMxfp8NativeReference(Reference):
    """Each route through its expert in fp32, rounded where the operator rounds: the rows and the SwiGLU's
    output to MXFP8, gate, up and the SwiGLU's output to bf16 before, the sum of a token's routes to bf16.
    """

    criteria = {"out": {torch.bfloat16: OUT_SNR}}

    def run(
        self,
        hidden_states: torch.Tensor,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        alpha: float,
        beta: float,
        limit: float,
        **unread: Any,
    ) -> torch.Tensor:
        x = mxfp8(hidden_states.float())
        routes = x.new_zeros(*topk_ids.shape, x.shape[-1])
        for expert in topk_ids.unique().tolist():
            routed = topk_ids == expert
            rows = x[routed.nonzero(as_tuple=True)[0]]
            gate_up = (rows @ weight(w13[expert], w13_scale[expert]).T).to(hidden_states.dtype).float()
            gate, up = gate_up.chunk(2, dim=-1)
            gate = gate.clamp(max=limit)
            y = gate * torch.sigmoid(alpha * gate) * (up.clamp(-limit, limit) + beta)
            y = mxfp8(y.to(hidden_states.dtype).float())
            routes[routed] = y @ weight(w2[expert], w2_scale[expert]).T
        out = (routes * topk_weights.float().unsqueeze(-1)).sum(dim=1)
        return out.to(hidden_states.dtype)
