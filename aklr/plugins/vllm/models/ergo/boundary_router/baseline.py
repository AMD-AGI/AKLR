# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs on ROCm for the same rows with its own kernels, at the rows its ``amd_kernels``
routes leave to the stock path: ``AllReduceBoundary``'s fallback after the all-reduce (the Triton
``residual_norm``), ``GateLinear`` (above its small-batch kernels' rows: hipBLASLt bf16 -> fp32)
and ``fused_topk_bias``'s AITER path (biased grouped top-k with every group kept, then the routed
scaling), then ``ErgoMoE._routing``'s padding mask. The MXFP8 rows are not in it: vLLM's experts
quantize the bf16 rows inside their sort launch, which stays theirs."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["ErgoBoundaryRouterBaseline"]


class ErgoBoundaryRouterBaseline(OpBaseline):
    def baseline(
        self,
        *,
        branch,
        residual,
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
        gate_weight,
        router_bias,
        is_padding,
        eps=1e-12,
        routed_scaling_factor=2.8284271247461903,
        topk_ids=None,
        **_,
    ):
        """vLLM's launches for these rows."""
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
            _aiter_get_num_expert_group,
        )
        from vllm.models.ergo.amd.ops.norm import residual_norm

        _, ffn_input = residual_norm(
            branch, residual, post_weight, branch_coef, residual_coef, next_weight, eps
        )
        logits = torch.mm(ffn_input, gate_weight.T, out_dtype=torch.float32)
        n_rows, n_experts = logits.shape
        topk = 8 if topk_ids is None else topk_ids.shape[1]
        weights = torch.empty((n_rows, topk), dtype=torch.float32, device=logits.device)
        ids = torch.empty((n_rows, topk), dtype=torch.int32, device=logits.device)
        groups = _aiter_get_num_expert_group(n_experts)
        rocm_aiter_ops.biased_grouped_topk(
            logits, router_bias, weights, ids, num_expert_group=groups, topk_group=groups, need_renorm=True
        )
        weights *= routed_scaling_factor
        ids.masked_fill(is_padding.unsqueeze(1), -1)
        return {}
