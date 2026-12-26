# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import Baseline
from aklr.plugins.vllm.models.kimi_k3.tp_baseline import KimiK3TpBaseline, aiter_on, rms_norm


class KimiK3LatentMoETailBaseline(KimiK3TpBaseline):
    """What vLLM's ROCmLatentMoERunner._shard_up_proj_tail runs: its all-reduce of the latent rows, its norm,
    its addmm_ and its all-reduce of the hidden rows.
    """

    def run(
        self,
        fused_output: torch.Tensor,
        shared_output: torch.Tensor,
        up_weight: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.distributed import tensor_model_parallel_all_reduce

            latent = rms_norm(tensor_model_parallel_all_reduce(fused_output), norm_weight, eps)
            columns = len(up_weight)
            shared_output.narrow(-1, dist.get_rank() * columns, columns).addmm_(latent, up_weight.t())
            return tensor_model_parallel_all_reduce(shared_output)  # type: ignore[no-any-return]  # vLLM's

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of a rank's up projection."""
        return {"TFLOPS": 2 * len(inputs["fused_output"]) * inputs["up_weight"].numel() / ms / 1e9}


class KimiK3LatentUpProjBaseline(Baseline):
    """vLLM's norm and addmm_ of the tail, between its all-reduces."""

    def run(
        self,
        latent: torch.Tensor,
        hidden_shard: torch.Tensor,
        up_weight: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        with aiter_on():
            normed = rms_norm(latent, norm_weight, eps)
            hidden_shard.addmm_(normed, up_weight.t())
            return normed

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the up projection."""
        return {"TFLOPS": 2 * len(inputs["latent"]) * inputs["up_weight"].numel() / ms / 1e9}
