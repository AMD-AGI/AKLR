# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's routed experts on MXFP8 (k3_a8w4_moe) baseline."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3RoutedMoeMxfp8Baseline"]


class KimiK3RoutedMoeMxfp8Baseline(OpBaseline):
    def baseline(
        self,
        *,
        a,
        a_scale,
        topk_ids,
        topk_weights,
        w1,
        w1_scale,
        w2,
        w2_scale,
        beta,
        linear_beta,
        out_dtype=None,
        out=None,
    ):
        """sglang's k3_a8w4_moe(..., a_mx=(a, a_scale)), as KimiK3MoEHipMixin._run_a8w4 calls it: aiter's
        moe_sorting into block_m-row blocks, gateup, down and the fp32 top-k reduce into out."""
        num_tokens, hidden = a.shape
        num_experts, top_k, inter_dim = w1.shape[0], topk_ids.shape[1], w1.shape[1] // 2
        # KimiK3MoEHipMixin._a8w4_moe_min_tokens: the experts are built for these; elsewhere aiter's fused_moe runs
        if hidden % 512 or inter_dim not in (384, 512) or top_k != 16 or num_experts > 1024:
            raise NotImplementedError(
                "sglang's k3_a8w4_moe: a hidden size a multiple of 512, inter 384 or 512, top-16, 1024 experts at most"
            )
        # the only layout k3_a8w4_moe reads is aiter's gate-up-interleaved preshuffle, its scales 2-D; the
        # row-major variant's are 3-D
        if w1_scale.dim() != 2 or w2_scale.dim() != 2:
            raise NotImplementedError(
                "sglang's k3_a8w4_moe: gate-up-interleaved weights and their 2-D scales, not row-major ones"
            )
        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import k3_a8w4_moe

        if out is None:
            out = torch.empty(num_tokens, w2.shape[1], dtype=torch.bfloat16, device=a.device)
        # with a_mx, hidden_states gives the shape alone; the kernels read the codes and scales as bytes, as
        # sglang's quant_mxfp8 hands them
        k3_a8w4_moe(
            a,
            topk_ids,
            topk_weights,
            w1,
            w1_scale,
            w2,
            w2_scale,
            beta=float(beta),
            linear_beta=float(linear_beta),
            out=out,
            a_mx=(a.view(torch.uint8), a_scale.view(torch.uint8)),
        )
        return {"out": out}
