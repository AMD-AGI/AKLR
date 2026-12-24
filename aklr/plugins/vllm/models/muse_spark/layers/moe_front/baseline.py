# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable
from typing import Any, ClassVar

import torch

from aklr.core.operator import Performance
from aklr.plugins.vllm.models.muse_spark.tp_baseline import MuseSparkTpBaseline, aiter_on, hold


class MuseSparkMoEBaseline(MuseSparkTpBaseline):
    """The parts of a vLLM MuseSparkMoE its forward reads, holding a call's weights: what the baselines of the
    whole MoE and of its start share.
    """

    # the router's bf16x3 planes, which vLLM splits its weight into at loading, by the weight's address, and
    # the weight, kept so that no other gets the address
    planes: ClassVar[dict[int, tuple[torch.Tensor, Any]]] = {}

    @classmethod
    def teardown(cls) -> None:
        cls.planes.clear()
        super().teardown()

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        self.planes.clear()  # of the timing before, whose weights are used no more
        return super().profile(fn, inputs)

    def routing_moe(
        self,
        router_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        pooler_weight: torch.Tensor,
        top_k: int,
        division_eps: float,
        route_scale: float,
    ) -> Any:
        """A MuseSparkMoE with a router and a pooler, as they are after loading."""
        from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
        from vllm.models.muse_spark.amd.model import MuseSparkMoE
        from vllm.models.muse_spark.common.moe import MuseSparkRouter

        experts, hidden = router_weight.shape
        moe = MuseSparkMoE.__new__(MuseSparkMoE)  # its constructor takes a server's config
        torch.nn.Module.__init__(moe)
        moe.top_k, moe.num_experts, moe.is_sequence_parallel = top_k, experts, False
        moe.moe_router = MuseSparkRouter(
            top_k=top_k,
            num_experts=experts,
            expert_bias=expert_bias,
            route_scale=route_scale,
            router_output_multiplier=None,  # folded into the weight
            router_score_normalization="sigmoid",
            router_score_division_eps=division_eps,
        )
        moe.pooler = self.projection("pooler", pooler_weight)
        moe.router_output_multiplier, moe._router_multiplier_folded = None, True
        moe.router = hold(
            self.built(
                ("router", experts, hidden),
                lambda: GateLinear(
                    hidden, experts, bias=False, out_dtype=torch.float32, params_dtype=torch.float32
                ),
            ),
            router_weight,
        )
        address = router_weight.data_ptr()
        if address not in self.planes:
            MuseSparkMoE.fold_router_output_multiplier(moe)  # splits the weight, where vLLM does on this GPU
            self.planes[address] = (router_weight, getattr(moe, "_router_planes", None))
        moe._router_planes = self.planes[address][1]
        return moe


class MuseSparkMoEFrontBaseline(MuseSparkMoEBaseline):
    """What vLLM's MuseSparkMoE.forward runs before experts that take a row a route, but for the pre-expert
    norm: its _router_logits, the pooler and MuseSparkRouter's routing. Each rank computes all of it.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        router_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        pooler_weight: torch.Tensor,
        top_k: int,
        division_eps: float,
        route_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.models.muse_spark.amd.model import MuseSparkMoE

            moe = self.routing_moe(
                router_weight, expert_bias, pooler_weight, top_k, division_eps, route_scale
            )
            logits = MuseSparkMoE._router_logits(moe, hidden_states)
            pooled = moe.pooler(hidden_states)[0]
            weights, ids = moe.moe_router._compute_routing(pooled, logits, torch.int32)
            return pooled, weights, ids

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the router and the pooler."""
        weights = inputs["router_weight"].numel() + inputs["pooler_weight"].numel()
        return {"TFLOPS": 2 * inputs["hidden_states"].shape[0] * weights / ms / 1e9}
