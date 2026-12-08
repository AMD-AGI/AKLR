# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs: its finalize kernel on this rank's routes (``fused_post_expert_finalize``, as
``MuseSparkTopKWeightAndReduce.apply`` calls it under expert parallelism), the all-reduce of the pooled rows on vLLM's
own TP group (its custom all-reduce, as the deployment's), and the unpooler as vLLM's unquantized GEMM
(``dispatch_unquantized_gemm``: from vLLM 0.35.0 the pooling projections' on gfx942 and gfx950) on the whole weight.
vLLM's TP group is set up over the caller's process group on the first call."""

from aklr.plugins.vllm.models.muse_spark.tp_baseline import VllmTpBaseline, vllm_tp

__all__ = ["MuseSparkMoeTailBaseline"]


class MuseSparkMoeTailBaseline(VllmTpBaseline):
    def baseline(
        self,
        *,
        routed,
        topk_weights,
        norm_weight,
        up_weight,
        tp_size=8,
        eps=1e-8,
        gain_center=1.0,
        out_dtype=None,
        out=None,
    ):
        """vLLM's out [n_tokens, hidden_size]."""
        import torch

        try:
            from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
            from vllm.models.muse_spark.common.ops.fused_finalize import fused_post_expert_finalize
        except ImportError as e:
            raise NotImplementedError("vLLM's MoE tail needs vLLM's Muse Spark") from e
        all_reduce, _ = vllm_tp(tp_size, routed.device, "vLLM's MoE tail")
        pooled = torch.empty(
            (routed.shape[0], routed.shape[2]), dtype=out_dtype or routed.dtype, device=routed.device
        )
        # the post-expert norm applies its weight before the norm (MuseSparkRMSNormWithInputScale)
        fused_post_expert_finalize(routed, norm_weight, topk_weights, eps, gain_center, True, pooled)
        result = dispatch_unquantized_gemm()(None, all_reduce(pooled), up_weight)
        return {"out": result if out is None else out.copy_(result)}
