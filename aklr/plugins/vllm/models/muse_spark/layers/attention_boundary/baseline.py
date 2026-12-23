# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Baseline


class MuseSparkAttentionBoundaryBaseline(Baseline):
    """vLLM's fused_norm_residual_norm_fwd as norm_residual_then_norm calls it for the boundary after the
    attention, once the gate's coefficients are materialized: no post-norm weight, a pre-norm weight that
    scales the norm's output, the output in the branch's dtype (the layer's default dtype).
    """

    def run(
        self,
        branch: torch.Tensor,
        stream: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        pre_weight: torch.Tensor,
        post_eps: float,
        pre_eps: float,
        pre_gain_center: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without vLLM
        from vllm.models.muse_spark.common.ops.fused_rmsnorm import fused_norm_residual_norm_fwd

        return fused_norm_residual_norm_fwd(
            branch,
            stream,
            None,
            pre_weight,
            post_eps,
            pre_eps,
            alpha=alpha,
            beta=beta,
            post_gain_center=0.0,
            pre_gain_center=pre_gain_center,
            post_input_scale=False,
            pre_input_scale=False,
            out_dtype=branch.dtype,
        )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of the bytes the boundary must move: branch and stream in, out and the new stream out."""
        branch, stream = inputs["branch"], inputs["stream"]
        moved = 2 * (branch.nbytes + stream.nbytes)
        return {"GB/s": moved / ms / 1e6}
