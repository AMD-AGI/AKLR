# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.34.0 runs without AKLR: muse_spark_moe's baseline (fused_rmsnorm_expand, then aiter's fused_moe on
the paired routes), whose per-route result, zeros on the other ranks' routes, vLLM hands to its finalize as the
route buffer. Nothing is copied into routed and no route slots are computed: vLLM does neither, so the timed call
does neither.

With ``rows`` 'mxfp4' it is what vLLM 0.35.0's experts run on rows that arrive pre-quantized
(``MuseSparkAiterExperts.apply`` after ``take_prequant``, its Ulysses step's): its native routes
(``decode_moe.prequant_routes_experts``) where aiter has their kernels for the call, else each row and its scales
written once per route into aiter's fused_moe."""

import functools
import os
from types import SimpleNamespace

import torch

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.vllm.models.muse_spark.baseline import MuseSparkMoeBaseline

__all__ = ["MuseSparkMoeOwnedBaseline"]


@functools.cache
def _unit_weights(device, n_routes):
    """MuseSparkAiterExperts._unit_weights: ones, built once per size."""
    return torch.ones((n_routes, 2), dtype=torch.float32, device=device)


def _prequant_experts(*, hidden_states, a1, a1_scale, topk_ids, expert_mask, w1, w1_scale, w2, w2_scale):
    """vLLM 0.35.0's experts on one pre-quantized MXFP4 row a token (``a1``, its scales ``a1_scale``)."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.moe_common import GateMode
    from vllm.models.muse_spark.amd.decode_moe import prequant_routes_experts
    from vllm.models.muse_spark.amd.ulysses_sp import expand_rows

    # the two scales are all its native routes read of the quant config
    quant_config = SimpleNamespace(w1_scale=w1_scale, w2_scale=w2_scale)
    if prequant_routes_experts(a1, a1_scale, topk_ids, w1, w2, quant_config, expert_mask) is not None:
        return
    n_tokens, topk = topk_ids.shape
    flat_ids = topk_ids.view(n_tokens * topk, 1)
    masked_slot = flat_ids.new_full((n_tokens * topk, 1), expert_mask.shape[0] - 1)
    fused_moe(
        expand_rows(a1.view(torch.uint8), topk).view(a1.dtype),
        w1,
        w2,
        _unit_weights(topk_ids.device, n_tokens * topk),
        torch.cat((flat_ids, masked_slot), dim=1),
        expert_mask=expert_mask,
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=expand_rows(a1_scale.view(torch.uint8), topk).view(a1_scale.dtype),
        # rocm_aiter_ops.get_moe_dispatch_policy(): vLLM's env, default 0
        moe_sorting_dispatch_policy=int(os.environ.get("VLLM_ROCM_AITER_MOE_DISPATCH_POLICY", "0")),
        dtype=hidden_states.dtype,
        gate_mode=GateMode.SEPARATED.value,
    )


class MuseSparkMoeOwnedBaseline(OpBaseline):
    def baseline(self, *, routed, route_slots=None, rows="pooled", a1=None, a1_scale=None, **call):
        """vLLM's experts on the call, timed as vLLM runs them; none of the op's outputs: vLLM has no route slots,
        and its route buffer is fused_moe's own result, not ``routed``."""
        if rows == "mxfp4":
            weights = {name: call[name] for name in ("w1", "w1_scale", "w2", "w2_scale")}
            _prequant_experts(
                hidden_states=call["hidden_states"],
                a1=a1,
                a1_scale=a1_scale,
                topk_ids=call["topk_ids"],
                expert_mask=call["expert_mask"],
                **weights,
            )
        else:
            MuseSparkMoeBaseline().baseline(**call)
        return {}
