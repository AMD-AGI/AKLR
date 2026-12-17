# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs for the call: amd_kernels' ``relu2_norm_experts`` on the bf16 rows (its routing launch quantizes
them), as ``AkrExperts`` calls it when the stock router routes the step."""

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.vllm.models.ergo.routed_experts.baseline import ErgoRoutedExpertsBaseline

__all__ = ["ErgoRoutedExpertsBf16Baseline"]


class ErgoRoutedExpertsBf16Baseline(OpBaseline):
    def baseline(
        self, *, x, w1, w1_scale, w2, w2_scale, topk_weights, topk_ids, norm_scale, eps, expert_offset, **_
    ):
        return ErgoRoutedExpertsBaseline().baseline(
            x_codes=x, x_scales=None, w1=w1, w1_scale=w1_scale, w2=w2, w2_scale=w2_scale, topk_weights=topk_weights,
            topk_ids=topk_ids, norm_scale=norm_scale, eps=eps, expert_offset=expert_offset,
        )  # fmt: skip
