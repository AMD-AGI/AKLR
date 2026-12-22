# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.baseline import OpBaseline

__all__ = ["FusedMoeBf16Baseline"]


class FusedMoeBf16Baseline(OpBaseline):
    def baseline(self, *, hidden_states, w1, w2, topk_weights, topk_ids, out_dtype=None, out=None):
        """aiter's fused_moe as sglang calls it for unquantized experts: SiLU, no quantization, the routing
        weights applied after stage 2."""
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe

        return {
            "out": fused_moe(
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation=ActivationType.Silu,
                quant_type=QuantType.No,
                dtype=out_dtype,
            )
        }
