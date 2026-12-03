# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs for ``MuseSparkMoE.forward`` on every rank: the router's logits as ``_router_logits`` computes
them (below 16 rows the fp32 router GEMM, from 16 rows the bf16x3 GEMM on the router's planes), the pooler
(``F.linear``), ``MuseSparkRouter``'s routing kernel, the pre-expert norm and the rank's experts on aiter
(``muse_spark_moe``'s baseline), its finalize kernel, the all-reduce of the pooled rows on vLLM's own TP group and
the unpooler (``F.linear``). vLLM's TP group is set up over the caller's process group on the first call."""

from aklr.plugins.vllm.models.muse_spark.baseline import MuseSparkMoeBaseline
from aklr.plugins.vllm.models.muse_spark.tp_baseline import VllmTpBaseline, vllm_tp

__all__ = ["MuseSparkMoeBlockBaseline"]

# vLLM's _ROUTER_BF16X3_MIN_TOKENS: below it the fp32 Triton router GEMM
_BF16X3_MIN_TOKENS = 16
# the router's bf16x3 planes by the weight's address, split once after loading in vLLM, not in a timed call; an
# entry keeps its weight, so that no other tensor gets the address while the planes are kept
_PLANES: dict = {}


class MuseSparkMoeBlockBaseline(VllmTpBaseline):
    def baseline(
        self,
        *,
        x,
        router_weight,
        expert_bias,
        pool_weight,
        pre_norm_weight,
        expert_mask,
        w1,
        w1_scale,
        w2,
        w2_scale,
        post_norm_weight,
        up_weight,
        tp_size=8,
        topk=8,
        division_eps=1e-15,
        route_scale=1.0,
        pre_eps=1e-5,
        pre_gain_center=1.0,
        post_eps=1e-8,
        post_gain_center=1.0,
        out_dtype=None,
        out=None,
    ):
        """vLLM's out [n_tokens, hidden_size]."""
        import torch
        import torch.nn.functional as F

        try:
            from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (
                rocm_fp32_router_gemm,
            )
            from vllm.models.muse_spark.amd.ops.router_bf16x3 import router_bf16x3_gemm, split_fp32_to_bf16x3
            from vllm.models.muse_spark.common.ops.fused_finalize import fused_post_expert_finalize
            from vllm.models.muse_spark.common.ops.fused_routing import fused_muse_spark_routing
        except ImportError as e:
            raise NotImplementedError("vLLM's MoE block needs vLLM's Muse Spark") from e
        all_reduce, _ = vllm_tp(tp_size, x.device, "vLLM's MoE block")
        n = x.shape[0]
        if n >= _BF16X3_MIN_TOKENS:
            key = (router_weight.data_ptr(), router_weight.shape)
            if key not in _PLANES:
                _PLANES[key] = (router_weight, split_fp32_to_bf16x3(router_weight))
            logits = router_bf16x3_gemm(x, _PLANES[key][1])
        else:
            logits = rocm_fp32_router_gemm(x, router_weight)
        pooled = F.linear(x, pool_weight)
        weights, ids = fused_muse_spark_routing(
            logits,
            expert_bias,
            topk,
            route_scale,
            router_score_normalization="sigmoid",
            router_score_division_eps=division_eps,
            topk_weights=torch.empty((n, topk), dtype=torch.float32, device=x.device),
            topk_ids=torch.empty((n, topk), dtype=torch.int32, device=x.device),
        )
        routed = MuseSparkMoeBaseline().baseline(
            hidden_states=pooled,
            norm_weight=pre_norm_weight,
            topk_ids=ids,
            expert_mask=expert_mask,
            w1=w1,
            w1_scale=w1_scale,
            w2=w2,
            w2_scale=w2_scale,
            eps=pre_eps,
            gain_center=pre_gain_center,
        )["out"]
        finalized = torch.empty((n, pooled.shape[1]), dtype=out_dtype or x.dtype, device=x.device)
        # the post-expert norm applies its weight before the norm (MuseSparkRMSNormWithInputScale)
        fused_post_expert_finalize(
            routed, post_norm_weight, weights, post_eps, post_gain_center, True, finalized
        )
        result = F.linear(all_reduce(finalized), up_weight)
        return {"out": result if out is None else out.copy_(result)}
