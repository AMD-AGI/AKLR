# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32
from aklr.plugins.aiter.provider.fused_moe.reference import FusedMoeReference

__all__ = ["MinimaxM3RoutedSharedMoeReference"]


def _mxfp8_weight(weight, scale):
    return to_float32(weight, "float8_e4m3fn") * to_float32(scale, "float8_e8m0").repeat_interleave(
        32, dim=-1
    )


class MinimaxM3RoutedSharedMoeReference(OpReference):
    def reference(
        self,
        *,
        x_q,
        x_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        moe_buf,
        **routed,
    ):
        """The routed experts as fused_moe's reference computes them from the routes (clamped SwiGLU, bf16
        activations below 256 rows, weighted after stage 2), plus the shared expert on the same bf16 rows as aiter's
        a16w4 kernels compute a dense shared expert (vLLM's fused path): its MXFP8 weights decoded (exact), the
        clamped SwiGLU in float32 rounded to bf16, then the down projection; the two summed in float32 and rounded
        once. x_q / x_scale, the rows' MXFP8 copy that vLLM's separate shared expert reads, add nothing; nor do the
        sorted layout, which is the routes' (the contract draws them alike), and moe_buf (zeros)."""
        rows, limit = routed["hidden_states"], routed["swiglu_limit"]
        moe = FusedMoeReference().reference(
            activation="swiglu", doweight_stage1=False, gate_mode="separated", act_quant=4, **routed
        )["out"]
        gate, up = (rows.float() @ _mxfp8_weight(shared_w1, shared_w1_scale).mT).chunk(2, dim=-1)
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        gated = (gate * torch.sigmoid(1.702 * gate) * (up + 1)).to(rows.dtype).float()
        shared = gated @ _mxfp8_weight(shared_w2, shared_w2_scale).mT
        return {"out": (moe.float() + shared).to(rows.dtype)}
