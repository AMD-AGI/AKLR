# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs: ``MuseSparkAttention.back`` (its gated o-norm kernel ``rms_norm_gated``, the output projection as
its row-parallel linear runs it on ROCm, the all-reduce on vLLM's own TP group, its custom all-reduce, as the
deployment's) and the attention boundary of ``MuseSparkDecoderLayer.after_attention`` (``norm_residual_then_norm``'s
kernel, ``fused_norm_residual_norm_fwd``; for rows wider than its one tile, the post norm with the blend and the
pre-FFN norm as two ``fused_rmsnorm_fwd``, as it does): four launches (five for such rows), one of them a collective.
vLLM's TP group is set up over the caller's process group on the first call."""

from aklr.plugins.vllm.models.muse_spark.tp_baseline import VllmTpBaseline, vllm_tp

__all__ = ["MuseSparkAttnTailBaseline"]


class MuseSparkAttnTailBaseline(VllmTpBaseline):
    def baseline(
        self,
        *,
        attn,
        gate,
        o_weight,
        stream,
        alpha,
        beta,
        norm_weight,
        tp_size=8,
        o_eps=1e-5,
        post_eps=1e-8,
        pre_eps=1e-5,
        gain_center=1.0,
        ffn_in=None,
        new_stream=None,
        storage="row_major",
    ):
        """vLLM's ffn_in [n_tokens, hidden_size] and new_stream [n_tokens, hidden_size]; attn is written in place,
        as in vLLM."""
        import torch

        try:
            import vllm.model_executor.layers.utils  # noqa: F401 - registers vllm::rocm_unquantized_gemm
            from vllm.models.muse_spark.common.ops.fused_rmsnorm import (
                fused_norm_residual_norm_fwd,
                fused_rmsnorm_fwd,
                supports_norm_residual_norm,
            )
            from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated
        except ImportError as e:
            raise NotImplementedError("vLLM's attention tail needs vLLM's Muse Spark") from e
        all_reduce, _ = vllm_tp(tp_size, attn.device, "vLLM's attention tail")
        gated = rms_norm_gated(attn, gate, None, None, "sigmoid", eps=o_eps)
        partial = torch.ops.vllm.rocm_unquantized_gemm(gated.view(attn.shape[0], -1), o_weight, None)
        reduced = all_reduce(partial)
        # the post-attention norm has no weight; the pre-FFN norm's gain is zero-centered
        if supports_norm_residual_norm(reduced, stream):
            normed, blended = fused_norm_residual_norm_fwd(
                reduced,
                stream,
                None,
                norm_weight,
                post_eps,
                pre_eps,
                alpha=alpha,
                beta=beta,
                pre_gain_center=gain_center,
                out_dtype=attn.dtype,
            )
        else:
            # rows wider than the boundary kernel's one tile: norm_residual_then_norm's two kernels
            blended = fused_rmsnorm_fwd(
                reduced, None, post_eps, residual_stream=stream, alpha=alpha, beta=beta
            )
            normed = fused_rmsnorm_fwd(
                blended, norm_weight, pre_eps, gain_center=gain_center, out_dtype=attn.dtype
            )
        return {
            "ffn_in": normed if ffn_in is None else ffn_in.copy_(normed),
            "new_stream": blended if new_stream is None else new_stream.copy_(blended),
        }
