# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs: the all-reduce of the attention's partial output on vLLM's own TP group (its custom all-reduce,
as the deployment's), then ``gemma_fused_add_rmsnorm_mxfp8_and_bf16`` (``models/minimax_m3/amd/ops``), as
``allreduce_gemma_rms_norm_mxfp8`` with ``return_normed`` does. vLLM's TP group is set up over the caller's process
group on the first call."""

from aklr.plugins.vllm.models.minimax_m3.tp_store import vllm_tp
from aklr.plugins.vllm.models.muse_spark.tp_baseline import VllmTpBaseline

__all__ = ["MinimaxM3AttnArNormBaseline"]


class MinimaxM3AttnArNormBaseline(VllmTpBaseline):
    def baseline(
        self,
        *,
        hidden_states,
        residual,
        norm_weight,
        tp_size=4,
        eps=1e-6,
        x_q=None,
        x_scale=None,
        normed=None,
        residual_out=None,
    ):
        """vLLM's x_q, x_scale, normed and residual_out."""
        try:
            from vllm.models.minimax_m3.amd.ops import gemma_fused_add_rmsnorm_mxfp8_and_bf16
        except ImportError as e:
            raise NotImplementedError("vLLM's post-attention norm needs vLLM's MiniMax-M3") from e
        all_reduce, _ = vllm_tp(tp_size, hidden_states.device, "vLLM's attention all-reduce and norm")
        q, s, n, r = gemma_fused_add_rmsnorm_mxfp8_and_bf16(
            all_reduce(hidden_states), residual, norm_weight, eps
        )
        result = {"x_q": q, "x_scale": s, "normed": n, "residual_out": r}
        given = {"x_q": x_q, "x_scale": x_scale, "normed": normed, "residual_out": residual_out}
        for name, out in given.items():
            if out is not None:
                result[name] = out.copy_(result[name])
        return result
