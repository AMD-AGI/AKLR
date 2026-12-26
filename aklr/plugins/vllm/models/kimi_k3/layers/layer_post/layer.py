# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A latent MoE layer of Kimi-K3 from its attention's output on, one launch on every GPU where AKLR has a
kernel: the attention's output projection, the attention residual and the MoE.
"""

from typing import Any

import torch
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.activation import SituAndMul
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import AiterMxfp4Experts
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from aklr.plugins.vllm.models.kimi_k3.choose import choose_kernel, tp_disable_reasons
from aklr.plugins.vllm.models.kimi_k3.layers.layer_post.operator import KimiK3LayerPost


class AklrLayerPost:
    """What a decoder layer with a latent MoE runs after its attention."""

    def __init__(self, layer: Any, vllm_config: Any) -> None:
        self._layer = layer
        self._is_whole = not tp_disable_reasons(vllm_config)

    def run(
        self, core: torch.Tensor, prefix: torch.Tensor, blocks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The stream after the attention and the MoE's output, from o_proj's input; None where vLLM computes
        them, before anything is launched. The stream is prefix, written in place, but in a layer that starts
        a block, whose stream starts anew.
        """
        if not self._is_the_operators():
            return None
        layer, moe = self._layer, self._layer.mlp
        experts, transform = moe.experts.routed_experts, moe.experts.routed_output_transform
        up_weight = transform.up_proj.weight
        if not moe.experts._up_proj_preshard:
            size = moe.experts._up_proj_shard_size
            up_weight = up_weight.narrow(0, torch.distributed.get_rank() * size, size)
        starts_block = layer.is_block_write_layer
        stream = torch.empty_like(prefix) if starts_block else prefix
        call = (
            core,
            stream,
            blocks,
            layer.self_attn.o_proj.weight,
            layer.mlp_res_norm.weight,
            layer.mlp_res_proj.weight.squeeze(0),
            layer.post_attention_layernorm.weight,
            moe.gate.weight,
            moe.gate.e_score_correction_bias,
            moe.routed_expert_down_proj.weight,
            moe.shared_experts.gate_up_proj.weight,
            moe.shared_experts.down_proj.weight,
            experts.w13_weight,
            experts.w13_weight_scale,
            experts.w2_weight,
            experts.w2_weight_scale,
            transform.norm.weight,
            up_weight,
            moe.experts.router.top_k,
            moe.shared_experts.act_fn.beta,
            moe.shared_experts.act_fn.linear_beta,
            layer.prev_valid_blocks + starts_block,
            starts_block,
            layer.mlp_res_norm.variance_epsilon,
        )
        # WORKAROUND: select, not a dispatcher: every GPU must pick alike, and vLLM's own is part of its
        # layer's forward. To go once select picks for all the GPUs of a DistOperator.
        choice = choose_kernel(KimiK3LayerPost, call)
        return None if choice is None else (stream, choice.run(*call))

    def _is_the_operators(self) -> bool:
        """Whether what vLLM computes for this layer is what the operator does. Read at the call: the experts'
        kernel is picked after the weights are loaded.
        """
        layer, moe = self._layer, self._layer.mlp
        if not self._is_whole or not moe.is_routed_as_the_operators():
            return False
        runner, shared, o_proj = moe.experts, moe.shared_experts, layer.self_attn.o_proj
        norms = (layer.mlp_res_norm, layer.post_attention_layernorm, runner.routed_output_transform.norm)
        config = runner.moe_config
        return bool(
            None not in norms
            and len({norm.variance_epsilon for norm in norms}) == 1
            and runner.is_summed_over_the_ranks
            and runner.router.capture_fn is None
            and runner.router._routing_replay_out is None
            and all(
                isinstance(projection.quant_method, UnquantizedLinearMethod) and projection.bias is None
                for projection in (o_proj, shared.gate_up_proj, shared.down_proj)
            )
            and o_proj.reduce_results
            and not shared.down_proj.reduce_results
            and isinstance(shared.act_fn, SituAndMul)
            and shared.act_fn.linear_beta is not None
            and _is_aiters(runner)
            and (config.activation_situ_beta, config.activation_situ_linear_beta)
            == (shared.act_fn.beta, shared.act_fn.linear_beta)
        )


def _is_aiters(runner: Any) -> bool:
    """Whether the routed experts are AITER's with MXFP4 weights and activations, not padded."""
    config = runner.moe_config
    kernel = getattr(runner._quant_method, "moe_kernel", None)
    return bool(
        kernel is not None
        and isinstance(kernel.fused_experts, AiterMxfp4Experts)
        and rocm_aiter_ops.is_fused_moe_situv2_enabled()
        and rocm_aiter_ops.get_fused_moe_situv2_activation() == "a4w4"
        and not config.is_lora_enabled
        and config.hidden_dim == config.hidden_dim_unpadded
        and config.intermediate_size_per_partition == config.intermediate_size_per_partition_unpadded
    )
