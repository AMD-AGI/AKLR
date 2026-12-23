# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
from torch.nn import functional

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_SNR


class GDNOutputProjectionReference(Reference):
    """The gated norm and the projection in torch, in float32 but where vLLM rounds to bf16: the gated norm's
    output and the projection's.
    """

    criteria = {"output": {torch.bfloat16: BF16_SNR}}

    def run(
        self,
        core_attn_out: torch.Tensor,
        z: torch.Tensor,
        norm_weight: torch.Tensor,
        out_weight: torch.Tensor,
        norm_eps: float,
        norm_activation: str,
        norm_before_gate: bool,
        tp_size: int,
        out_proj_class: str,
        out_quant_method: str,
        norm_group_size: int | None = None,
    ) -> torch.Tensor:
        x = core_attn_out.float()
        gate = z.float()
        normed = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + norm_eps) * norm_weight.float()
        activated = torch.sigmoid(gate) if norm_activation == "sigmoid" else functional.silu(gate)
        gated = (normed * activated).to(core_attn_out.dtype).float()
        return (gated.flatten(-2) @ out_weight.float().T).to(torch.bfloat16)
