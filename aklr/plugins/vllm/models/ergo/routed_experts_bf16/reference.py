# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts on bf16 rows from the contract's math: the rows rounded as MXFP8 per 1 x 32 and decoded,
then ``routed_experts``' reference."""

from aklr.core.contract.reference import OpReference
from aklr.plugins.vllm.models.ergo.routed_experts.reference import mxfp8, routed_rows

__all__ = ["ErgoRoutedExpertsBf16Reference"]


class ErgoRoutedExpertsBf16Reference(OpReference):
    def reference(
        self, *, x, w1, w1_scale, w2, w2_scale, topk_weights, topk_ids, norm_scale, eps, expert_offset, **_
    ):
        """out: the rank's routed rows."""
        return {
            "out": routed_rows(
                mxfp8(x.float()),
                w1,
                w1_scale,
                w2,
                w2_scale,
                topk_weights,
                topk_ids,
                norm_scale,
                eps,
                expert_offset,
            )
        }
