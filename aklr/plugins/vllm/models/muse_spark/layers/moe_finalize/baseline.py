# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Baseline


class MuseSparkMoEFinalizeBaseline(Baseline):
    """The apply of vLLM's MuseSparkTopKWeightAndReduce given the experts of this GPU, as its token-sharded
    step gives them: it leaves out the routes to the others, whatever routed holds there.
    """

    def run(
        self,
        output: torch.Tensor,
        routed: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_mask: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        gain_center: float,
    ) -> None:
        # on use: AKLR also loads without vLLM
        from vllm.models.muse_spark.amd.muse_moe_runner import MuseSparkTopKWeightAndReduce
        from vllm.models.muse_spark.common.layers import MuseSparkRMSNormWithInputScale

        with torch.device("meta"):
            norm = MuseSparkRMSNormWithInputScale(routed.shape[-1], eps=eps, zero_centered_gamma=True)
        norm.weight = torch.nn.Parameter(norm_weight, requires_grad=False)
        norm.gain_center = gain_center
        # vLLM's map of the experts: negative for those of other GPUs
        expert_map = torch.where(expert_mask[:-1] > 0, 0, -1).to(torch.int32)
        reduce = MuseSparkTopKWeightAndReduce(
            norm.forward, pre_norm_all_reduce=False, take_route_expert_map=lambda: expert_map
        )
        reduce.apply(output, routed, topk_weights, topk_ids, False)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of every route in and a row a token out, though the routes of other GPUs are not read."""
        return {"GB/s": (inputs["routed"].nbytes + inputs["output"].nbytes) / ms / 1e6}
