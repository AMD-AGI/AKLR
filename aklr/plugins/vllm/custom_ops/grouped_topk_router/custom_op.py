# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import GroupedTopk

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.grouped_topk_router import operator


@vllm_custom_op(
    target="vllm.model_executor.layers.fused_moe.router.grouped_topk_router.GroupedTopk", version="==0.35.0"
)
class AklrGroupedTopk(GroupedTopk):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's GroupedTopk with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.GroupedTopk,
            # forward's three arguments; the rest of the operator's call is read from this object
            fallback=lambda *call: GroupedTopk.forward(self, *call[:3]),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        e_score_correction_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Shared experts return wider buffer views than the dispatcher's fake outputs.
        # A missing bias cannot enter its required Tensor argument. AITER scores biased calls by sigmoid.
        if (
            self.num_fused_shared_experts != 0
            or e_score_correction_bias is None
            or (self.scoring_func == "softmax" and rocm_aiter_ops.is_fused_moe_enabled())
        ):
            return GroupedTopk.forward(self, hidden_states, gating_output, e_score_correction_bias)
        return self._dispatch(
            hidden_states,
            gating_output,
            e_score_correction_bias,
            self.topk,
            self.renormalize,
            self.num_expert_group,
            self.topk_group,
            self.scoring_func,
            self.routed_scaling_factor,
            self.num_fused_shared_experts,
        )
