# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace
from typing import Any

import torch

from aklr.plugins.vllm.models.muse_spark.layers.moe_front.baseline import MuseSparkMoEBaseline
from aklr.plugins.vllm.models.muse_spark.tp_baseline import aiter_on, rms_norm


class MuseSparkMoEBlockBaseline(MuseSparkMoEBaseline):
    """vLLM's MuseSparkMoE.forward on a module that holds what a server's reads for a step this small, which
    its MuseSparkDecodeMoE takes.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        router_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        pooler_weight: torch.Tensor,
        pre_norm_weight: torch.Tensor,
        expert_mask: torch.Tensor,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        post_norm_weight: torch.Tensor,
        unpooler_weight: torch.Tensor,
        top_k: int,
        division_eps: float,
        route_scale: float,
        pre_eps: float,
        pre_gain_center: float,
        post_eps: float,
        post_gain_center: float,
    ) -> torch.Tensor:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.models.muse_spark.amd.decode_moe import MuseSparkDecodeMoE
            from vllm.models.muse_spark.amd.model import MuseSparkMoE
            from vllm.models.muse_spark.amd.muse_moe_runner import MuseSparkAiterExperts
            from vllm.models.muse_spark.common.layers import MuseSparkRMSNorm, MuseSparkRMSNormWithInputScale

            moe = self.routing_moe(
                router_weight, expert_bias, pooler_weight, top_k, division_eps, route_scale
            )
            width = pre_norm_weight.shape[0]
            moe.unpooler = self.projection("unpooler", unpooler_weight)
            moe.pre_expert_norm = rms_norm(MuseSparkRMSNorm, pre_norm_weight, width, pre_eps, pre_gain_center)
            moe.post_expert_norm = rms_norm(
                MuseSparkRMSNormWithInputScale, post_norm_weight, width, post_eps, post_gain_center
            )
            experts = MuseSparkAiterExperts.__new__(MuseSparkAiterExperts)
            experts.quant_config = SimpleNamespace(w1_scale=w1_scale, w2_scale=w2_scale)
            held = expert_mask[:-1]
            moe.experts = SimpleNamespace(
                routed_experts=SimpleNamespace(
                    expert_map=expert_mask,
                    # the place of each expert on this rank, -1 for those of others
                    _expert_map=torch.where(held > 0, held.cumsum(0, dtype=torch.int32) - 1, -1),
                    w13_weight=w1,
                    w2_weight=w2,
                    moe_config=SimpleNamespace(hidden_dim=width),
                    quant_method=SimpleNamespace(moe_kernel=SimpleNamespace(fused_experts=experts)),
                )
            )
            moe.decode_moe = MuseSparkDecodeMoE()
            tokens = hidden_states.shape[0]
            if moe.decode_moe.kernels(moe, tokens) is None:
                raise RuntimeError(f"vLLM's MuseSparkDecodeMoE has no kernels for {tokens} tokens")
            out: torch.Tensor = MuseSparkMoE.forward(moe, hidden_states)
            return out

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the pooler, the router, the experts of every route and the unpooler, per rank."""
        names = ("router_weight", "pooler_weight", "unpooler_weight")
        an_expert = 2 * (inputs["w1"][0].numel() + inputs["w2"][0].numel())  # two columns a byte
        routes = inputs["top_k"] / torch.distributed.get_world_size()
        work = sum(inputs[name].numel() for name in names) + an_expert * routes
        return {"TFLOPS": 2 * inputs["hidden_states"].shape[0] * work / ms / 1e9}
