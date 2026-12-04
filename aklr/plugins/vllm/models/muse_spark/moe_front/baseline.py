# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs on every rank: the router's logits as ``MuseSparkMoE._router_logits`` computes them (below 16
rows the fp32 router GEMM that ``GateLinear`` picks on gfx950, from 16 rows the bf16x3 GEMM on the router's planes),
the pooler as ``MuseSparkTorchLinearMethod.apply`` runs it (``F.linear``), and ``MuseSparkRouter``'s routing kernel
(``fused_muse_spark_routing``). No collective: every rank computes all of it."""

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["MuseSparkMoeFrontBaseline"]

# vLLM's _ROUTER_BF16X3_MIN_TOKENS: below it the fp32 Triton router GEMM
_BF16X3_MIN_TOKENS = 16
# the router's bf16x3 planes by the weight's address, split once after loading in vLLM, not in a timed call; an
# entry keeps its weight, so that no other tensor gets the address while the planes are kept
_PLANES: dict = {}


class MuseSparkMoeFrontBaseline(DistOpBaseline):
    def baseline(
        self,
        *,
        x,
        router_weight,
        expert_bias,
        pool_weight,
        tp_size=8,
        division_eps=1e-15,
        route_scale=1.0,
        pooled=None,
        topk_weights=None,
        topk_ids=None,
    ):
        """vLLM's pooled rows, route weights and routed experts."""
        import torch.nn.functional as F

        try:
            from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (
                rocm_fp32_router_gemm,
            )
            from vllm.models.muse_spark.amd.ops.router_bf16x3 import router_bf16x3_gemm, split_fp32_to_bf16x3
            from vllm.models.muse_spark.common.ops.fused_routing import fused_muse_spark_routing
        except ImportError as e:
            raise NotImplementedError("vLLM's MoE front needs vLLM's Muse Spark") from e
        if x.shape[0] >= _BF16X3_MIN_TOKENS:
            key = (router_weight.data_ptr(), router_weight.shape)
            if key not in _PLANES:
                _PLANES[key] = (router_weight, split_fp32_to_bf16x3(router_weight))
            logits = router_bf16x3_gemm(x, _PLANES[key][1])
        else:
            logits = rocm_fp32_router_gemm(x, router_weight)
        result = F.linear(x, pool_weight)
        weights, ids = fused_muse_spark_routing(
            logits,
            expert_bias,
            topk_ids.shape[-1],
            route_scale,
            router_score_normalization="sigmoid",
            router_score_division_eps=division_eps,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
        )
        return {
            "pooled": result if pooled is None else pooled.copy_(result),
            "topk_weights": weights,
            "topk_ids": ids,
        }
