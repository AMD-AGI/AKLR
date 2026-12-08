# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch: situv2_a4w4_moe's reference from after its token quantization. The tokens come
as MXFP4 values at an e8m0 scale per 32, and the first stage takes them as they are; from there on the steps are
fused_moe's reference's under situv2_a4w4_moe's settings (SiTUv2, gate and up rows separated, the gated product
rounded to bf16 and then to MXFP4 for the second stage, the routing weights applied after it). The tokens are not
rounded to MXFP4 again as fused_moe's reference rounds its input: that gives an MXFP4 block back only while its
largest magnitude is above the rounding's floor (1e-10), and the contract takes any positive scale."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32
from aklr.plugins.aiter.provider.fused_moe.reference import _mxfp4, mxfp4_weight

__all__ = ["Situv2A4w4MoePrequantReference"]


class Situv2A4w4MoePrequantReference(OpReference):
    def reference(
        self,
        *,
        hidden_states,
        a1_scale,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        beta,
        linear_beta,
        **_,
    ):
        """Each token through its top-k experts, weighted by its routing weights, summed."""
        # exact in float32 and bf16: an MXFP4 value has two significant bits
        x = mxfp4_weight(hidden_states, a1_scale).to(torch.bfloat16).float()
        # e2m1's 8 magnitudes, ascending, as fused_moe's reference rounds the second stage's activations
        codes = torch.arange(16, dtype=torch.uint8, device=x.device)
        grid = to_float32(codes, "float4_e2m1")[0::2][:8].contiguous()
        ids = topk_ids.long()
        out = x.new_zeros((*ids.shape, x.shape[-1]))
        for expert in ids.unique().tolist():
            routed = ids == expert
            tokens = routed.nonzero(as_tuple=True)[0]  # topk_ids rows are distinct
            gate, up = (x[tokens] @ mxfp4_weight(w1[expert], w1_scale[expert]).mT).chunk(2, dim=-1)
            gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
            gated = (gate * (linear_beta * torch.tanh(up / linear_beta))).to(torch.bfloat16).float()
            out[routed] = _mxfp4(gated, grid) @ mxfp4_weight(w2[expert], w2_scale[expert]).mT
        out = out * topk_weights.float().unsqueeze(-1)
        return {"out": out.sum(dim=1).to(torch.bfloat16)}
