# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Baseline

GROUP = 32  # the columns an MXFP4 scale covers


class MuseSparkRowQuantBaseline(Baseline):
    """What vLLM's MuseSparkMoE._gather_mxfp4 runs before its gathers: the forward of the layer's
    pre_expert_norm and aiter's per_1x32_f4_quant_hip.
    """

    def run(
        self, hidden_states: torch.Tensor, norm_weight: torch.Tensor, eps: float, gain_center: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without vLLM and aiter
        from aiter.ops.quant import per_1x32_f4_quant_hip
        from vllm.models.muse_spark.common.layers import MuseSparkRMSNorm

        with torch.device("meta"):
            norm = MuseSparkRMSNorm(hidden_states.shape[1], eps=eps, zero_centered_gamma=True)
        norm.weight = torch.nn.Parameter(norm_weight, requires_grad=False)
        norm.gain_center = gain_center
        normed = norm(hidden_states, out_dtype=hidden_states.dtype).contiguous()
        a1, a1_scale = per_1x32_f4_quant_hip(normed, shuffle=False)
        return a1.view(torch.uint8), a1_scale.view(torch.uint8)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of the bytes the call must move: the bf16 rows in, a byte a pair and one a 32-group out."""
        rows = inputs["hidden_states"]
        return {"GB/s": (rows.nbytes + rows.numel() // 2 + rows.numel() // GROUP) / ms / 1e6}
