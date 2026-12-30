# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs: its finalize kernel (``fused_post_expert_finalize``) as ``MuseSparkTopKWeightAndReduce.apply`` calls
it under expert parallelism, on rows of its chunk size, every route read: without AKLR the experts are aiter's, which
write zeros to the other ranks' routes and hand the finalize no expert map. It is for timing: on the validation's
draw, whose other routes are not zeros, its out is not the op's."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MuseSparkMoeFinalizeBaseline"]


class MuseSparkMoeFinalizeBaseline(OpBaseline):
    def baseline(
        self,
        *,
        routed,
        topk_weights,
        topk_ids,
        expert_mask,
        norm_weight,
        ep_size=8,
        eps=1e-8,
        gain_center=1.0,
        out_dtype=None,
        out=None,
    ):
        """vLLM's out [n_tokens, model_dim]."""
        import torch

        try:
            from vllm.model_executor.layers.fused_moe.post_expert_norm import fused_post_expert_finalize
            from vllm.models.muse_spark.amd.muse_moe_runner import MuseSparkTopKWeightAndReduce
        except ImportError as e:
            raise NotImplementedError("vLLM's MoE finalize needs vLLM's Muse Spark") from e
        n, topk, model_dim = routed.shape
        if out is None:
            out = torch.empty((n, model_dim), dtype=out_dtype or routed.dtype, device=routed.device)
        chunk = MuseSparkTopKWeightAndReduce._chunk_size(topk, model_dim)
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            # the post-expert norm applies its weight before the norm (MuseSparkRMSNormWithInputScale)
            fused_post_expert_finalize(
                routed[start:end],
                norm_weight,
                topk_weights[start:end],
                eps,
                gain_center,
                True,
                out[start:end],
            )
        return {"out": out}
