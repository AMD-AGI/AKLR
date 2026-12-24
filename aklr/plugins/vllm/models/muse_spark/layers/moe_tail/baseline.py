# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.plugins.vllm.models.muse_spark.tp_baseline import MuseSparkTpBaseline, aiter_on, rms_norm


class MuseSparkMoETailBaseline(MuseSparkTpBaseline):
    """What vLLM's MuseSparkMoE.forward runs after experts that take a row a route: the apply of its
    MuseSparkTopKWeightAndReduce, the all-reduce of its TP group and the unpooler.
    """

    def run(
        self,
        routed: torch.Tensor,
        topk_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        unpooler_weight: torch.Tensor,
        eps: float,
        gain_center: float,
    ) -> torch.Tensor:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.distributed import tensor_model_parallel_all_reduce
            from vllm.models.muse_spark.amd.muse_moe_runner import MuseSparkTopKWeightAndReduce
            from vllm.models.muse_spark.common.layers import MuseSparkRMSNormWithInputScale

            m, r, d = routed.shape
            norm = rms_norm(MuseSparkRMSNormWithInputScale, norm_weight, d, eps, gain_center)
            reduce = MuseSparkTopKWeightAndReduce(norm.forward, pre_norm_all_reduce=False)
            # the finalize reads the ids' shape alone, where it is given no map of the experts
            ids = topk_weights.new_empty((), dtype=torch.int32).expand(m, r)
            pooled = tensor_model_parallel_all_reduce(reduce.apply(None, routed, topk_weights, ids, False))
            out: torch.Tensor = self.projection("unpooler", unpooler_weight)(pooled)[0]
            return out

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the unpooler."""
        return {"TFLOPS": 2 * inputs["routed"].shape[0] * inputs["unpooler_weight"].numel() / ms / 1e9}
