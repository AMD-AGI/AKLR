# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The runner of Kimi-K3's latent MoE, whose last step is AKLR's where it has a kernel: the routed experts'
output summed over the GPUs, normed, projected into the shared experts' output, and that summed.
"""

from typing import Any

import torch
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_rank, tensor_model_parallel_all_reduce
from vllm.models.kimi_k3.amd.latent_moe_runner import ROCmLatentMoERunner

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.kimi_k3.choose import choose_kernel, tp_disable_reasons
from aklr.plugins.vllm.models.kimi_k3.layers.latent_moe_tail.operator import (
    KimiK3LatentMoETail,
    KimiK3LatentUpProj,
)


class AklrLatentMoERunner(ROCmLatentMoERunner):  # type: ignore[misc]  # vLLM's class
    """vLLM's runner. Its tail is one kernel of every GPU, else vLLM's two all-reduces about the kernel of
    one GPU, else vLLM's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._is_whole = not (
            tp_disable_reasons(get_current_vllm_config())
            or self.moe_config.is_sequence_parallel
            or self.moe_config.skip_final_all_reduce
        )
        self._up_proj = dispatcher(KimiK3LatentUpProj, fallback=self._vllm_up_proj)

    def _shard_up_proj_tail(
        self, fused_output: torch.Tensor, shared_output: torch.Tensor, trunc_size: int | None
    ) -> torch.Tensor:
        transform = self.routed_output_transform
        norm, weight = transform.norm, transform.up_proj.weight
        if norm is None:
            return super()._shard_up_proj_tail(  # type: ignore[no-any-return]  # vLLM's
                fused_output, shared_output, trunc_size
            )
        size = self._up_proj_shard_size
        start = get_tensor_model_parallel_rank() * size
        if not self._up_proj_preshard:
            weight = weight.narrow(0, start, size)
        held = (weight, norm.weight, norm.variance_epsilon)
        if self._is_whole:
            # WORKAROUND: select, not a dispatcher: every GPU must pick alike, and vLLM's tail takes other
            # arguments. To go once select picks for all the GPUs of a DistOperator.
            call = (fused_output.contiguous(), shared_output.contiguous(), *held)
            choice = choose_kernel(KimiK3LatentMoETail, call)
            if choice is not None:
                out = choice.run(*call)
                return out if trunc_size is None else out[..., :trunc_size]  # type: ignore[no-any-return]  # Any
        latent = tensor_model_parallel_all_reduce(fused_output)
        self._up_proj(latent, shared_output.narrow(-1, start, size), *held)
        return self._maybe_reduce_final_output(  # type: ignore[no-any-return]  # vLLM's
            shared_output, trunc_size, output_is_reduced=False
        )

    def _vllm_up_proj(
        self, latent: torch.Tensor, hidden_shard: torch.Tensor, up_weight: torch.Tensor, *held: Any
    ) -> torch.Tensor:
        normed = self.routed_output_transform.norm(latent)
        hidden_shard.addmm_(normed, up_weight.t())
        return normed  # type: ignore[no-any-return]  # vLLM's
