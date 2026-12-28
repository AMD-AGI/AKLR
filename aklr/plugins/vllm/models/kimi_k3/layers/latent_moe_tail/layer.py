# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The runner of Kimi-K3's latent MoE, whose last step is AKLR's where it has a kernel: the routed experts'
output summed over the GPUs, normed, projected into the shared experts' output, and that summed.
"""

from typing import Any

import torch
from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder
from vllm.models.kimi_k3.amd.latent_moe_runner import ROCmLatentMoERunner

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.kimi_k3.choose import choose_kernel, tp_disable_reasons
from aklr.plugins.vllm.models.kimi_k3.layers.all_reduce.layer import all_reduce
from aklr.plugins.vllm.models.kimi_k3.layers.latent_moe_tail.operator import (
    KimiK3LatentMoETail,
    KimiK3LatentUpProj,
)


class AklrLatentMoERunner(ROCmLatentMoERunner):  # type: ignore[misc]  # vLLM's class
    """vLLM's runner. Its tail is one kernel of every GPU, else two all-reduces about the kernel of one GPU,
    each AKLR's or vLLM's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.is_summed_over_the_ranks = not (
            tp_disable_reasons(get_current_vllm_config())
            or self.moe_config.is_sequence_parallel
            or self.moe_config.skip_final_all_reduce
        )
        self._up_proj = dispatcher(KimiK3LatentUpProj, fallback=self._vllm_up_proj)

    def can_forward_routed(self) -> bool:
        """Whether _fused_forward is what forward_routed does for rows already projected and routed."""
        method = self._quant_method
        return (
            self._tail_shardable
            and not self._fused_output_is_reduced
            and self.gate is None
            and not self.do_naive_dispatch_combine
            and not method.is_monolithic
            and not method.has_unpadded_output
            and method.topk_indices_dtype in (None, torch.int32)
        )

    def forward_routed(
        self, latent_rows: torch.Tensor, hidden_states: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor
    ) -> torch.Tensor:
        """_fused_forward past the routed experts' input projection and the router: latent_rows are the routed
        experts' input, hidden_states the shared experts', weights and ids each token's routes.
        """
        # what the router's select_experts tells of its choice
        if self.router.capture_fn is not None:
            self.router.capture_fn(ids)
        if self.router._routing_replay_out is not None:
            self.router._routing_replay_out[: len(ids)].copy_(ids.to(torch.int16))
        # _forward_impl and _apply_quant_method
        self.routed_experts._ensure_moe_quant_config_init()
        shared = self._shared_experts
        is_overlapping = shared.maybe_forward_async(hidden_states)
        self._maybe_apply_shared_experts(hidden_states, SharedExpertsOrder.NO_OVERLAP)
        fused_output = self.routed_experts.forward_modular(
            x=latent_rows,
            topk_weights=weights,
            topk_ids=ids,
            shared_experts=shared,
            shared_experts_input=hidden_states,
        )
        if is_overlapping:
            shared.wait()
        return self._shard_up_proj_tail(fused_output, shared.output, None)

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
        if self.is_summed_over_the_ranks:
            # WORKAROUND: select, not a dispatcher: every GPU must pick alike, and vLLM's tail takes other
            # arguments. To go once select picks for all the GPUs of a DistOperator.
            call = (fused_output.contiguous(), shared_output.contiguous(), *held)
            choice = choose_kernel(KimiK3LatentMoETail, call)
            if choice is not None:
                out = choice.run(*call)
                return out if trunc_size is None else out[..., :trunc_size]  # type: ignore[no-any-return]  # Any
        latent = all_reduce(fused_output)
        up_proj = self._vllm_up_proj if envs.VLLM_BATCH_INVARIANT else self._up_proj
        up_proj(latent, shared_output.narrow(-1, start, size), *held)
        if self.is_summed_over_the_ranks:
            out = all_reduce(shared_output)
            return out if trunc_size is None else out[..., :trunc_size]
        return self._maybe_reduce_final_output(  # type: ignore[no-any-return]  # vLLM's
            shared_output, trunc_size, output_is_reduced=False
        )

    def _vllm_up_proj(
        self, latent: torch.Tensor, hidden_shard: torch.Tensor, up_weight: torch.Tensor, *held: Any
    ) -> torch.Tensor:
        normed = self.routed_output_transform.norm(latent)
        hidden_shard.addmm_(normed, up_weight.t())
        return normed  # type: ignore[no-any-return]  # vLLM's
