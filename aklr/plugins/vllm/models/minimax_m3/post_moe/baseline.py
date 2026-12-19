# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs: the all-reduce of the MoE's partial output on vLLM's own TP group (its custom all-reduce, as the
deployment's), then the next layer's ``gemma_fused_add_rmsnorm_mxfp8`` (``models/minimax_m3/amd/ops``). vLLM's TP
group is set up over the caller's process group on the first call."""

from aklr.plugins.vllm.models.minimax_m3.tp_store import vllm_tp
from aklr.plugins.vllm.models.muse_spark.tp_baseline import VllmTpBaseline

__all__ = ["MinimaxM3PostMoeNormBaseline"]


class MinimaxM3PostMoeNormBaseline(VllmTpBaseline):
    def baseline(
        self,
        *,
        moe_out,
        residual,
        norm_weight,
        tp_size=4,
        eps=1e-6,
        x_q=None,
        x_scale=None,
        residual_out=None,
    ):
        """vLLM's x_q, x_scale and residual_out."""
        try:
            from vllm.models.minimax_m3.amd.ops import gemma_fused_add_rmsnorm_mxfp8
        except ImportError as e:
            raise NotImplementedError("vLLM's post-MoE norm needs vLLM's MiniMax-M3") from e
        all_reduce, _ = vllm_tp(tp_size, moe_out.device, "vLLM's post-MoE all-reduce and norm")
        q, s, r = gemma_fused_add_rmsnorm_mxfp8(all_reduce(moe_out), residual, norm_weight, eps)
        result = {"x_q": q, "x_scale": s, "residual_out": r}
        for name, given in (("x_q", x_q), ("x_scale", x_scale), ("residual_out", residual_out)):
            if given is not None:
                result[name] = given.copy_(result[name])
        return result
