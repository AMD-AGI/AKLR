# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.plugins.vllm.models.minimax_m3.tp_baseline import MiniMaxM3TpBaseline, aiter_on


class MiniMaxM3MoETailBaseline(MiniMaxM3TpBaseline):
    """vLLM's all-reduce of the MoE's output, then the next layer's fused residual add, norm and MXFP8
    quantization.
    """

    def run(
        self,
        moe_out: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, ...]:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.distributed import tensor_model_parallel_all_reduce
            from vllm.models.minimax_m3.amd.ops import gemma_fused_add_rmsnorm_mxfp8

            return tuple(
                gemma_fused_add_rmsnorm_mxfp8(
                    tensor_model_parallel_all_reduce(moe_out), residual, norm_weight, eps
                )
            )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of a rank's rows summed."""
        return {"GB/s": inputs["moe_out"].nbytes / ms / 1e6}
