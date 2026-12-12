# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""mxfp8_moe_swiglu_oai in float32: the weights decoded by their e8m0 scales, and nothing rounded or quantized
but what the op defines: the rows and the SwiGLU's output to MXFP8 (the output rounded to bf16 first), as
fused_moe's reference quantizes activations, and the sum of the routes to bf16 once."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32
from aklr.plugins.aiter.provider.fused_moe.reference import mxfp8

__all__ = ["Mxfp8MoeSwigluOaiReference"]

_BLOCK = 32


def _weight(values, scale):
    """An MXFP8 weight in float32: its fp8 values times their e8m0 scale per 32."""
    return values.float() * to_float32(scale, "float8_e8m0").repeat_interleave(_BLOCK, dim=-1)


class Mxfp8MoeSwigluOaiReference(OpReference):
    def reference(
        self,
        *,
        hidden_states,
        w13,
        w13_scale,
        w2,
        w2_scale,
        topk_weights,
        topk_ids,
        swiglu_alpha,
        swiglu_beta,
        swiglu_limit,
        **_,
    ):
        """Each route through its expert's gate-up GEMM, the clamped SwiGLU and the down GEMM, weighted, and
        the token's routes summed; a route to another rank's expert (-1) is zero."""
        x = mxfp8(hidden_states.float())
        ids = topk_ids.long()
        routes = x.new_zeros((*ids.shape, x.shape[-1]))
        for expert in ids.unique().tolist():
            if expert < 0:
                continue
            routed = ids == expert
            tokens = routed.nonzero(as_tuple=True)[0]  # a row's ids are distinct
            gate, up = (x[tokens] @ _weight(w13[expert], w13_scale[expert]).mT).chunk(2, dim=-1)
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(-swiglu_limit, swiglu_limit)
            y = gate * torch.sigmoid(swiglu_alpha * gate) * (up + swiglu_beta)
            y = y.to(hidden_states.dtype).float()
            routes[routed] = mxfp8(y) @ _weight(w2[expert], w2_scale[expert]).mT
        out = (routes * topk_weights.float().unsqueeze(-1)).sum(dim=1)
        return {"out": out.to(hidden_states.dtype)}
