# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Baseline


class BiasedGroupedTopkBaseline(Baseline):
    """Route tokens with aiter's biased grouped top-k."""

    def run(
        self,
        gating_output: torch.Tensor,
        correction_bias: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_expert_group: int,
        topk_group: int,
        need_renorm: bool,
        routed_scaling_factor: float = 1.0,
        num_valid_rows: torch.Tensor | None = None,
    ) -> None:
        from aiter.ops.topk import biased_grouped_topk

        biased_grouped_topk(
            gating_output,
            correction_bias,
            topk_weights,
            topk_ids,
            num_expert_group,
            topk_group,
            need_renorm,
            routed_scaling_factor,
            num_valid_rows,
        )


class TopkGatingBaseline(Baseline):
    """Route tokens with aiter's fused top-k gating."""

    def run(
        self,
        topk_weights: torch.Tensor,
        topk_indices: torch.Tensor,
        gating_output: torch.Tensor,
        correction_bias: torch.Tensor | None = None,
        need_renorm: bool = True,
        routed_scaling_factor: float = 1.0,
        score_func: str = "sqrtsoftplus",
        num_shared_experts: int = 0,
        num_valid_rows: torch.Tensor | None = None,
    ) -> None:
        from aiter.ops.topk import topk_gating

        topk_gating(
            topk_weights,
            topk_indices,
            gating_output,
            correction_bias,
            need_renorm,
            routed_scaling_factor,
            score_func,
            num_shared_experts,
            num_valid_rows,
        )


class TopKPerRowDecodeBaseline(Baseline):
    """Run aiter's decode top-k with the caller's index and optional value buffers."""

    def run(
        self,
        logits: torch.Tensor,
        next_n: int,
        seqLens: torch.Tensor,
        indices: torch.Tensor,
        numRows: int,
        stride0: int,
        stride1: int,
        k: int = 2048,
        stable: bool = False,
        values: torch.Tensor | None = None,
        *,
        row_starts: torch.Tensor | None = None,
        plane_width: int | None = None,
    ) -> None:
        from aiter.ops.topk import top_k_per_row_decode

        top_k_per_row_decode(
            logits if row_starts is None else logits.view(-1),
            next_n,
            seqLens,
            indices,
            numRows,
            stride0,
            stride1,
            k,
            stable,
            values,
            row_starts=row_starts,
            plane_width=plane_width,
        )
