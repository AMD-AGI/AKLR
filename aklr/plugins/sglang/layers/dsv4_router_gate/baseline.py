# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.baseline import OpBaseline

__all__ = ["DeepseekV4RouterGateBaseline"]


class DeepseekV4RouterGateBaseline(OpBaseline):
    def baseline(
        self,
        *,
        hidden_states,
        gate_weight,
        correction_bias,
        topk_weights,
        topk_ids,
        n_shared,
        renormalize,
        num_token_non_padded=None,
        routed_scaling_factor=1.0,
        shared_scale=1.0,
    ):
        """What sglang 1.0.0 runs on ROCm with aiter for this router with AKLR's plugin on, step by step as its
        routes take them: MoEGate.forward's aiter_dsv3_router_gemm (aiter's tgemm.mm to bf16 logits); then
        select_experts, served by AKLR's deepseek_v4_router where a kernel of it is served, else sglang's own (aiter's
        topk_gating and the shared-expert append), here writing the caller's outputs."""
        from sglang.srt.layers.rocm_linear_utils import aiter_dsv3_router_gemm

        from aklr.core.runtime.dispatch import FallbackReason
        from aklr.plugins.sglang.layers.moe_topk.api import deepseek_v4_router
        from aklr.plugins.sglang.layers.moe_topk.baseline import DeepseekV4RouterBaseline

        logits = aiter_dsv3_router_gemm(hidden_states, gate_weight)
        call = {
            "router_logits": logits,
            "correction_bias": correction_bias,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "n_shared": n_shared,
            "renormalize": renormalize,
            "num_token_non_padded": num_token_non_padded,
            "routed_scaling_factor": routed_scaling_factor,
            "shared_scale": shared_scale,
        }
        routing = deepseek_v4_router(**call)
        if isinstance(routing, FallbackReason):
            return DeepseekV4RouterBaseline().baseline(**call)
        weights, ids = routing
        return {"topk_weights": weights, "topk_ids": ids}
