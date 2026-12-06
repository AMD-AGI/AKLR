# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch: situv2_a4w4_moe's reference from after its token quantization. The tokens come
as MXFP4 values at an e8m0 scale per 32; rounding them to MXFP4 again, as fused_moe's reference does first, gives
them back (an MXFP4 block's values are codes of the scale its largest picks: the same, or 2, 4 or 8 times finer)."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.plugins.aiter.provider.fused_moe.reference import FusedMoeReference, mxfp4_weight

__all__ = ["Situv2A4w4MoePrequantReference"]


class Situv2A4w4MoePrequantReference(OpReference):
    def reference(self, *, hidden_states, a1_scale, **call):
        """Each token through its top-k experts, weighted by its routing weights, summed."""
        # exact in bf16: an MXFP4 value has two significant bits
        tokens = mxfp4_weight(hidden_states, a1_scale).to(torch.bfloat16)
        return FusedMoeReference().reference(
            hidden_states=tokens,
            **call,
            activation="situv2",
            act_quant=4,
            gate_mode="separated",
            doweight_stage1=False,
        )
