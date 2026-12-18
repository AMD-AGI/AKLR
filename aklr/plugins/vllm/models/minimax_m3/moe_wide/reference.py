# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MoE block past the decode glue from the arithmetic, nothing rounded but the result: the float64
router, sigmoid scores with the correction bias for the selection (ties to the lower expert), the top-k weights
renormalized and scaled; each route through its MXFP4 expert on the bf16 rows themselves (the codes decoded, exact),
the clamped SwiGLU and the down projection in float32; the MXFP8 shared expert alike on the same rows; the two summed
in float32 and rounded to bf16 once.

vLLM's path and a kernel round the rows and the gate-up output to MXFP4 for the routed stages and the shared
expert's to MXFP8: that error is the contract's bound's to take (``contract.MOE_A4W4_SNR``), not the reference's.
x_q and x_scale, the rows' MXFP8 copy vLLM's shared expert reads, add nothing here."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32

__all__ = ["MinimaxM3MoeWideReference", "routes"]

_ALPHA = 1.702  # MiniMax-M3's SwiGLU: gate * sigmoid(1.702 gate) * (up + 1)


def routes(rows, router_weight, bias, topk, scale):
    """(experts [rows, topk], their weights): the float64 router's sigmoid scores, the top-k by score plus ``bias``
    (ties to the lower expert), the weights the scores over their sum times ``scale``."""
    scores = torch.sigmoid(rows.double() @ router_weight.double().T)
    ids = torch.sort(scores + bias.double(), dim=-1, descending=True, stable=True).indices[:, :topk]
    weights = scores.gather(1, ids)
    return ids, weights / weights.sum(-1, keepdim=True) * scale


def _decoded(weight, scale, dtype):
    """An MX weight [..., n, k] in float32: its codes times its 1 x 32 blocks' e8m0 scales."""
    return to_float32(weight, dtype) * to_float32(scale, "float8_e8m0").repeat_interleave(32, dim=-1)


def _expert(rows, w1, w1_scale, w2, w2_scale, dtype, limit):
    """``rows`` through one expert in float32: gate-up, the clamped SwiGLU, down."""
    gate, up = (rows @ _decoded(w1, w1_scale, dtype).mT).chunk(2, dim=-1)
    gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    return (gate * torch.sigmoid(_ALPHA * gate) * (up + 1)) @ _decoded(w2, w2_scale, dtype).mT


class MinimaxM3MoeWideReference(OpReference):
    def reference(
        self,
        *,
        hidden_states,
        router_weight,
        correction_bias,
        w1,
        w2,
        w1_scale,
        w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        routed_scaling_factor,
        swiglu_limit,
        topk=4,
        **_,
    ):
        rows, limit = hidden_states.float(), float(swiglu_limit)
        ids, weights = routes(rows, router_weight, correction_bias, topk, float(routed_scaling_factor))
        moe = torch.zeros_like(rows)
        for expert in ids.unique().tolist():  # an expert at a time: its rows, then its weight on each
            row, slot = (ids == expert).nonzero(as_tuple=True)
            out = _expert(
                rows[row], w1[expert], w1_scale[expert], w2[expert], w2_scale[expert], "float4_e2m1", limit
            )
            moe.index_add_(0, row, out * weights[row, slot].float().unsqueeze(-1))
        shared = _expert(rows, shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, "float8_e4m3fn", limit)
        return {"out": (moe + shared).to(hidden_states.dtype)}
