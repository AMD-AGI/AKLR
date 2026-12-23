# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import torch.nn.functional as functional

from aklr.core.operator import EqualCriterion, Reference, ToleranceCriterion

# vLLM v0.35.0 tests/kernels/moe/test_moe.py::test_fused_moe compares the Triton modular MoE with
# tests/kernels/utils.py::torch_experts at atol 2e-2, rtol 0. tests/kernels/moe/test_expert_substitution.py
# checks the rewritten routes and the constant output exactly.
MOE_OUTPUT_TOLERANCE = ToleranceCriterion(atol=2e-2, rtol=0)


class SubstitutedRoutedExpertsReference(Reference):
    """The route rewrite and constant experts as vLLM's tests compute them, then the routed MoE as
    torch_experts computes it for bf16 weights.
    """

    criteria = {
        "topk_weights": {torch.float32: EqualCriterion()},
        "topk_ids": {torch.int32: EqualCriterion(), torch.int64: EqualCriterion()},
        "output": {torch.bfloat16: MOE_OUTPUT_TOLERANCE},
    }

    def run(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        values: torch.Tensor,
        routes: torch.Tensor,
        tp_rank: int,
        activation: str,
    ) -> torch.Tensor:
        valid = (topk_ids >= 0) & (topk_ids < routes.shape[0])
        mapped = routes[torch.where(valid, topk_ids, torch.zeros_like(topk_ids)).long()].long()
        substituted = valid & (mapped < 0)
        value_rows, value_size = values.shape
        scales = topk_weights.new_zeros((topk_ids.shape[0], value_rows + 1), dtype=torch.float32)
        scales.scatter_add_(1, torch.where(substituted, -1 - mapped, value_rows), topk_weights.float())
        constant = torch.zeros_like(x)
        constant[..., :value_size] = scales[:, :value_rows] @ values.float()

        topk_weights.masked_fill_(~valid | substituted, 0.0)
        topk_ids.copy_(mapped.clamp_min(0).to(topk_ids.dtype))

        tokens, top_k = topk_ids.shape
        repeated = x.view(tokens, 1, -1).repeat(1, top_k, 1).reshape(-1, x.shape[-1])
        expert_output = torch.zeros(tokens * top_k, w2_weight.shape[1], dtype=x.dtype, device=x.device)
        physical_ids = topk_ids.reshape(-1)
        intermediate = w2_weight.shape[2]
        for expert in range(w13_weight.shape[0]):
            rows = physical_ids == expert
            if rows.any():
                gate_up = repeated[rows] @ w13_weight[expert].transpose(0, 1)
                activated = functional.silu(gate_up[..., :intermediate]) * gate_up[..., intermediate:]
                expert_output[rows] = activated @ w2_weight[expert].transpose(0, 1)
        output = (
            (expert_output.view(tokens, top_k, -1).float() * topk_weights.view(tokens, top_k, 1))
            .sum(dim=1)
            .to(x.dtype)
        )
        if tp_rank == 0:
            output.add_(constant[..., : output.shape[-1]])
        return output
