# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs for ``MuseSparkMoE.forward`` on every rank: the router's logits as ``_router_logits`` computes
them (from 16 rows the bf16x3 GEMM on the router's planes where vLLM splits them, else ``GateLinear``'s: the fp32
router GEMM where it takes the call, else ``F.linear`` in float32), the pooler (vLLM's unquantized GEMM,
``dispatch_unquantized_gemm``: from vLLM 0.35.0 the pooling projections' on gfx942 and gfx950), ``MuseSparkRouter``'s
routing kernel, the pre-expert norm and the rank's experts on aiter (``muse_spark_moe``'s baseline), its finalize
kernel, the all-reduce of the pooled rows on vLLM's own TP group and the unpooler (the same GEMM). vLLM's TP group is set up over the caller's process group on the first call."""

from aklr.plugins.vllm.models.muse_spark.baseline import MuseSparkMoeBaseline
from aklr.plugins.vllm.models.muse_spark.tp_baseline import VllmTpBaseline, vllm_tp

__all__ = ["MuseSparkMoeBlockBaseline"]

# vLLM's _ROUTER_BF16X3_MIN_TOKENS: below it the fp32 Triton router GEMM
_BF16X3_MIN_TOKENS = 16
# the router's bf16x3 planes by the weight's address, split once after loading in vLLM, not in a timed call; an
# entry keeps its weight, so that no other tensor gets the address while the planes are kept
_PLANES: dict = {}


def _router_logits(x, router_weight):
    """The router's logits [n, routed_experts] in float32, as vLLM 0.34 picks the kernel: ``MuseSparkMoE``'s bf16x3
    GEMM from 16 rows where it split the planes (gfx950, an fp32 weight of a shape its tiles divide) and the rows are
    contiguous bf16, else ``GateLinear``'s fp32 router GEMM where that takes the call, else ``F.linear`` in
    float32."""
    import torch
    import torch.nn.functional as F

    try:
        from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (
            can_use_rocm_fp32_router_gemm,
            rocm_fp32_router_gemm,
        )
        from vllm.models.muse_spark.amd.ops.router_bf16x3 import (
            router_bf16x3_gemm,
            split_fp32_to_bf16x3,
            supports_router_bf16x3,
        )
        from vllm.platforms import current_platform
    except ImportError as e:
        raise NotImplementedError("vLLM's MoE block needs vLLM's Muse Spark") from e
    planes = (
        x.shape[0] >= _BF16X3_MIN_TOKENS
        and current_platform.is_rocm()
        and _on_gfx950()
        and router_weight.dtype == torch.float32
        and supports_router_bf16x3(*router_weight.shape)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    )
    if planes:
        key = (router_weight.data_ptr(), router_weight.shape)
        if key not in _PLANES:
            _PLANES[key] = (router_weight, split_fp32_to_bf16x3(router_weight))
        return router_bf16x3_gemm(x, _PLANES[key][1])
    x = x.contiguous()
    if can_use_rocm_fp32_router_gemm(x, router_weight):
        return rocm_fp32_router_gemm(x, router_weight)
    return F.linear(x.float(), router_weight)


def _on_gfx950() -> bool:
    """Whether the device is gfx950; asked on ROCm alone, as vLLM does: importing another platform's module can
    reload torch's extension libraries."""
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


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

        try:
            from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
            from vllm.models.muse_spark.common.ops.fused_finalize import fused_post_expert_finalize
            from vllm.models.muse_spark.common.ops.fused_routing import fused_muse_spark_routing
        except ImportError as e:
            raise NotImplementedError("vLLM's MoE block needs vLLM's Muse Spark") from e
        all_reduce, _ = vllm_tp(tp_size, x.device, "vLLM's MoE block")
        n = x.shape[0]
        logits = _router_logits(x, router_weight)
        gemm = dispatch_unquantized_gemm()
        pooled = gemm(None, x, pool_weight)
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
        result = gemm(None, all_reduce(finalized), up_weight)
        return {"out": result if out is None else out.copy_(result)}
