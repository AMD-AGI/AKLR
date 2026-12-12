# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What SGLang 0.5.23 runs on gfx950 for an MXFP8 MoE on its Triton runner: ``fused_moe_mxfp8_native``."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["Mxfp8MoeSwigluOaiBaseline"]


class Mxfp8MoeSwigluOaiBaseline(OpBaseline):
    def baseline(
        self,
        *,
        hidden_states,
        w13,
        w13_scale,
        w2,
        w2_scale,
        topk_weights,
        topk_ids,
        ep_size=1,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
        out=None,
    ):
        """SGLang's fused_moe_mxfp8_native as its Triton runner calls it (moe_runner/triton.py): the ids
        sanitized under expert parallelism only (sanitize_topk_ids, when they may name another rank's
        experts), the routes combined, the scales as the uint8 bytes SGLang holds. Its signature there:

            fused_moe_mxfp8_native(hidden_states, w13, w13_scale, w2, w2_scale, topk_weights, topk_ids, *,
                                   alpha, beta, limit, no_combine=False, expert_map=None,
                                   sanitize_topk_ids=True)
        """
        from sglang.kernels.ops.moe.mxfp8_moe_amd_gfx95 import fused_moe_mxfp8_native

        result = fused_moe_mxfp8_native(
            hidden_states,
            w13,
            w13_scale.view(torch.uint8),
            w2,
            w2_scale.view(torch.uint8),
            topk_weights,
            topk_ids,
            alpha=swiglu_alpha,
            beta=swiglu_beta,
            limit=swiglu_limit,
            sanitize_topk_ids=ep_size > 1,
        )
        return {"out": result}
