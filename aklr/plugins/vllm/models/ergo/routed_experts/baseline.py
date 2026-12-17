# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs for the call: amd_kernels' ``relu2_norm_experts`` (its sort launch and its experts launch) on the
experts as vLLM holds them, as ``AkrExperts`` does (``models/ergo/amd/ops/moe.py``)."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["ErgoRoutedExpertsBaseline"]

# amd_kernels' weights by the tensors' addresses: views of them, built once a layer in vLLM, not in a timed call; an
# entry keeps its tensors, so that no other tensor gets an address while it is kept
_WEIGHTS: dict = {}


class ErgoRoutedExpertsBaseline(OpBaseline):
    def baseline(
        self,
        *,
        x_codes,
        x_scales,
        w1,
        w1_scale,
        w2,
        w2_scale,
        topk_weights,
        topk_ids,
        norm_scale,
        eps,
        expert_offset,
        **_,
    ):
        try:
            from amd_kernels.moe import prepare_relu2_norm_expert_weights, relu2_norm_experts
        except ImportError as e:
            raise NotImplementedError("vLLM's Ergo experts need amd_kernels") from e
        key = tuple(t.data_ptr() for t in (w1, w1_scale, w2, w2_scale))
        if key not in _WEIGHTS:
            weights = prepare_relu2_norm_expert_weights(
                w1, w1_scale, w2, w2_scale, topk_ids.shape[1], shuffled=True
            )
            if isinstance(weights, str):
                raise NotImplementedError(weights)
            _WEIGHTS[key] = ((w1, w1_scale, w2, w2_scale), weights)
        weights = _WEIGHTS[key][1]
        return {
            "out": relu2_norm_experts(
                x_codes,
                x_scales,
                weights,
                topk_weights,
                topk_ids,
                norm_scale,
                eps,
                expert_offset=expert_offset,
            )
        }
