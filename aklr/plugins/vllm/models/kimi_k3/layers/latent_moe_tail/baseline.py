# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import Baseline
from aklr.plugins.vllm.models.kimi_k3.tp_baseline import KimiK3TpBaseline, aiter_on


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

            latent = _norm(tensor_model_parallel_all_reduce(fused_output), norm_weight, eps)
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
            normed = _norm(latent, norm_weight, eps)
            hidden_shard.addmm_(normed, up_weight.t())
            return normed

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the up projection."""
        return {"TFLOPS": 2 * len(inputs["latent"]) * inputs["up_weight"].numel() / ms / 1e9}


def _norm(latent: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """vLLM's RMSNorm of the routed experts' output, routed_expert_norm, by the implementation a server's
    config picks: AITER's.
    """
    # on use: AKLR also loads without vLLM
    from vllm import ir

    norm, config = _built(len(weight), eps)
    norm.weight.data = weight
    with (
        config.kernel_config.ir_op_priority.set_priority(),
        ir.enable_torch_wrap(config.compilation_config.ir_enable_torch_wrap),
    ):
        return norm(latent)  # type: ignore[no-any-return]  # vLLM's


@functools.cache
def _built(size: int, eps: float) -> tuple[Any, Any]:
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm

    config = VllmConfig()
    with torch.device("cpu"), set_current_vllm_config(config):
        return RMSNorm(size, eps=eps), config
