# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, ClassVar

import torch

from aklr.core.operator import Performance
from aklr.plugins.vllm.models.muse_spark.tp_baseline import (
    MuseSparkTpBaseline,
    aiter_on,
    hold,
    rms_norm,
)


class MuseSparkMoEBlockBaseline(MuseSparkTpBaseline):
    """vLLM's MuseSparkMoE.forward on a module that holds what a server's reads for a step this small, which
    its MuseSparkDecodeMoE takes.
    """

    # the router's bf16x3 planes, which vLLM splits its weight into at loading, by the weight's address, and
    # the weight, kept so that no other gets the address
    planes: ClassVar[dict[int, tuple[torch.Tensor, Any]]] = {}
    # the place of each expert on this rank, -1 for those of others, which vLLM keeps from loading too: by the
    # address of the mask, and the mask
    places: ClassVar[dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}

    @classmethod
    def teardown(cls) -> None:
        cls.planes.clear()
        cls.places.clear()
        super().teardown()

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        self.planes.clear()  # of the timing before, whose weights are used no more
        self.places.clear()
        return super().profile(fn, inputs)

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.models.muse_spark.amd.decode_moe import MuseSparkDecodeMoE
            from vllm.models.muse_spark.amd.model import MuseSparkMoE
            from vllm.models.muse_spark.amd.muse_moe_runner import MuseSparkAiterExperts
            from vllm.models.muse_spark.common.layers import MuseSparkRMSNorm, MuseSparkRMSNormWithInputScale

            moe = self._routing_moe(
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
            address = expert_mask.data_ptr()
            if address not in self.places:
                held = expert_mask[:-1]
                place = torch.where(held > 0, held.cumsum(0, dtype=torch.int32) - 1, -1)
                self.places[address] = (expert_mask, place)
            moe.experts = SimpleNamespace(
                routed_experts=SimpleNamespace(
                    expert_map=expert_mask,
                    _expert_map=self.places[address][1],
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
            captured: list[torch.Tensor] = []
            moe.moe_router.capture_fn = captured.append  # what a server that returns the routed experts sets
            out = MuseSparkMoE.forward(moe, hidden_states)
            return out, captured[0]

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the pooler, the router, the experts of every route and the unpooler, per rank."""
        names = ("router_weight", "pooler_weight", "unpooler_weight")
        an_expert = 2 * (inputs["w1"][0].numel() + inputs["w2"][0].numel())  # two columns a byte
        routes = inputs["top_k"] / torch.distributed.get_world_size()
        work = sum(inputs[name].numel() for name in names) + an_expert * routes
        return {"TFLOPS": 2 * inputs["hidden_states"].shape[0] * work / ms / 1e9}

    def _routing_moe(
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
