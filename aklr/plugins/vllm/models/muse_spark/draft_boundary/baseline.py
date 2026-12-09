# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.34.0 and 0.35.0 run on ROCm for the same work, with its own functions: the calls of
``MuseSparkDSparkDecoderLayer.forward`` between a sublayer's output and the next sublayer's input. The post-norm
and the input norm are ``MuseSparkRMSNorm.forward``'s call of ``fused_rmsnorm_fwd``, the add is
``MuseSparkNormPreservingResidualConnection.forward`` with its materialized coefficients (the branch to the
stream's dtype, two products, their sum), and the stream is rounded to the draft's dtype before its norm."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MuseSparkDraftBoundaryBaseline"]


class MuseSparkDraftBoundaryBaseline(OpBaseline):
    def baseline(
        self,
        *,
        branch,
        stream,
        alpha,
        beta,
        pre_weight,
        post_weight=None,
        post_eps=1e-8,
        post_gain=0.0,
        pre_eps=1e-5,
        pre_gain=0.0,
        out=None,
    ):
        from vllm.models.muse_spark.common.ops.fused_rmsnorm import fused_rmsnorm_fwd

        normed = fused_rmsnorm_fwd(
            branch,
            post_weight,
            post_eps,
            gain_center=post_gain,
            input_scale=post_weight is not None,
            use_kahan_summation=True,
        )
        # vLLM binds the sum to a new tensor; the op's stream is written in place, so the sum is stored there
        torch.add(alpha * stream, beta * normed.to(stream.dtype), out=stream)
        return {
            "out": fused_rmsnorm_fwd(
                stream.to(branch.dtype),
                pre_weight,
                pre_eps,
                gain_center=pre_gain,
                use_kahan_summation=True,
                out_dtype=branch.dtype,
            )
        }
