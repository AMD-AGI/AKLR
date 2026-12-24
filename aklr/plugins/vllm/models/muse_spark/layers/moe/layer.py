# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE of a Muse Spark decoder layer, with the parts AKLR has kernels for its own."""

from typing import Any

import torch
from aiter.ops.quant import per_1x32_f4_quant_hip
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.models.muse_spark.amd import ulysses_sp as usp
from vllm.models.muse_spark.amd.model import MuseSparkMoE, TokenShard, UlyssesShard

from aklr.core.runtime import Choice, dispatcher, select
from aklr.plugins.vllm.models.muse_spark.choose import choose_kernel, tp_disable_reasons
from aklr.plugins.vllm.models.muse_spark.layers.moe.operator import MuseSparkMoEBlock
from aklr.plugins.vllm.models.muse_spark.layers.moe_experts.layer import (
    AklrMuseSparkAiterExperts,
    AklrMuseSparkRoutedExperts,
)
from aklr.plugins.vllm.models.muse_spark.layers.moe_experts.operator import MuseSparkExperts
from aklr.plugins.vllm.models.muse_spark.layers.moe_front.operator import MuseSparkMoEFront
from aklr.plugins.vllm.models.muse_spark.layers.moe_tail.operator import MuseSparkMoETail
from aklr.plugins.vllm.models.muse_spark.layers.row_quant.operator import MuseSparkRowQuant


class AklrMuseSparkMoE(MuseSparkMoE):  # type: ignore[misc]  # vLLM's class
    """vLLM's MoE of the Muse Spark text model, with the routed experts, their finalize and the quantization
    of a token-sharded step's rows served by AKLR: the kernel picked for a call, else vLLM's own code. vLLM's
    decode MoE, which takes the steps of up to 2048 tokens it has kernels for, comes before all of them.
    """

    post_norm_routed_experts_cls = AklrMuseSparkRoutedExperts

    def __init__(self, vllm_config: Any, layer_idx: int, prefix: str = "") -> None:
        super().__init__(vllm_config, layer_idx, prefix)
        self._row_quant = dispatcher(
            MuseSparkRowQuant, fallback=lambda pooled, *held: self._vllm_row_quant(pooled)
        )

    def _pool(self, hidden_states: torch.Tensor, shard: TokenShard | None = None) -> torch.Tensor:
        """vLLM's MuseSparkMoE._pool, with the pre-expert norm left to AKLR's experts: their kernels hold it,
        and they run vLLM's where they have no kernel.
        """
        experts = self._aklr_experts()
        if experts is None or isinstance(shard, UlyssesShard) or not self._can_leave_norm():
            return super()._pool(hidden_states, shard)  # type: ignore[no-any-return]  # vLLM's
        pooled, _ = self.pooler(hidden_states)
        if shard is not None:
            pooled = shard.gather(pooled)
        if not pooled.is_contiguous():
            return self.pre_expert_norm(pooled)  # type: ignore[no-any-return]  # vLLM's
        experts.defer_norm(pooled, self.pre_expert_norm)
        return pooled  # type: ignore[no-any-return]  # vLLM's

    def _can_leave_norm(self) -> bool:
        """Whether the pre-expert norm is the one the experts' kernels hold."""
        norm = self.pre_expert_norm
        return (
            self.pooler is not None
            and self._experts_take_expanded_input
            and norm.has_weight
            and not norm.applies_weight_before_norm
        )

    def _gather_mxfp4(self, pooled: torch.Tensor, shard: UlyssesShard) -> torch.Tensor:
        """vLLM's MuseSparkMoE._gather_mxfp4, with the norm and the quantization as one call. The GPUs gather
        the same tensors whichever ran it, so they need not agree on it.
        """
        norm = self.pre_expert_norm
        a1, a1_scale = self._row_quant(pooled, norm.weight, norm.variance_epsilon, norm.fused_gain_center)
        placeholder = pooled.new_empty((shard.num_tokens, pooled.shape[1]))
        usp.attach_prequant(
            placeholder,
            usp.gather_bytes(a1, shard).view(torch.float4_e2m1fn_x2),
            usp.gather_bytes(a1_scale, shard).view(torch.float8_e8m0fnu),
        )
        return placeholder

    def _vllm_row_quant(self, pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normed = self.pre_expert_norm(pooled, out_dtype=pooled.dtype).contiguous()
        return per_1x32_f4_quant_hip(normed, shuffle=False)  # type: ignore[no-any-return]  # aiter's

    def _aklr_experts(self) -> AklrMuseSparkAiterExperts | None:
        """What runs this layer's experts, None where it is vLLM's or, before the weights are loaded, not
        built.
        """
        kernel = getattr(self.experts.routed_experts.quant_method, "moe_kernel", None)
        experts = None if kernel is None else kernel.fused_experts
        return experts if isinstance(experts, AklrMuseSparkAiterExperts) else None

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config, such as "expert parallel is off".
        With any, the decoder layers are built with vLLM's MuseSparkMoE.
        """
        parallel = vllm_config.parallel_config
        reasons = []
        if not parallel.enable_expert_parallel:
            reasons.append("expert parallel is off")
        if parallel.use_sequence_parallel_moe:
            reasons.append("the MoE is sequence-parallel")
        if vllm_config.lora_config is not None:
            reasons.append("LoRA is on")
        if vllm_config.model_config.dtype != torch.bfloat16:
            reasons.append(f"the model's dtype is {vllm_config.model_config.dtype}, not bf16")
        return reasons


class AklrMuseSparkTpMoE(AklrMuseSparkMoE):
    """AklrMuseSparkMoE in a server of several GPUs, where the GPUs also compute together: a step's whole MoE
    where it has a kernel, else its start and its end, each where it has one, around the experts; else as
    AklrMuseSparkMoE. Each kernel is picked on every GPU alike, before anything of the step is launched.
    """

    def __init__(self, vllm_config: Any, layer_idx: int, prefix: str = "") -> None:
        super().__init__(vllm_config, layer_idx, prefix)
        # the kernels of the MoE's start and end by the step's tokens
        self._ends: dict[int, tuple[Choice | None, Choice | None]] = {}

    def forward(self, hidden_states: torch.Tensor, shard: TokenShard | None = None) -> torch.Tensor:
        """vLLM's MuseSparkMoE.forward."""
        experts = self._aklr_experts()
        if (
            shard is not None
            or experts is None
            or not self._can_leave_norm()
            or self.moe_router.router_output_multiplier is not None  # not folded into the weight yet
        ):
            return super().forward(hidden_states, shard)  # type: ignore[no-any-return]  # vLLM's
        inputs = self._inputs(hidden_states, experts)
        whole = choose_kernel(MuseSparkMoEBlock, inputs)
        if whole is not None:
            out, topk_ids = whole.run(*inputs)
            if self.moe_router.capture_fn is not None:  # the server returns the routed experts
                self.moe_router.capture_fn(topk_ids)
            return out  # type: ignore[no-any-return]  # a kernel's
        front, tail = self._pick_ends(hidden_states, experts)
        if front is None and tail is None:
            return super().forward(hidden_states)  # type: ignore[no-any-return]  # vLLM's
        return self._run_parts(hidden_states, experts, front, tail)

    def _run_parts(
        self,
        hidden_states: torch.Tensor,
        experts: AklrMuseSparkAiterExperts,
        front: Choice | None,
        tail: Choice | None,
    ) -> torch.Tensor:
        """vLLM's forward for experts that take a row a route, with the start and the end a kernel each."""
        if front is None:
            router_logits = self._router_logits(hidden_states)
            rows = self._pool(hidden_states)
        else:
            rows, topk_weights, topk_ids = front.run(*self._front_inputs(hidden_states))
            # as vLLM's _gather_routes hands the experts the routes it has: the logits then are not read
            self.moe_router.set_precomputed_routes(topk_weights, topk_ids)
            router_logits = topk_weights.new_empty(()).expand(rows.shape[0], self.num_experts)
            experts.defer_norm(rows, self.pre_expert_norm)
        experts.leave_finalize = tail is not None
        try:
            experts_out = self.experts(hidden_states=rows, router_logits=router_logits)
        finally:
            experts.leave_finalize = False
        left, experts.unfinalized = experts.unfinalized, None
        if tail is not None and left is not None:
            return tail.run(*self._tail_inputs(*left))  # type: ignore[no-any-return]  # a kernel's
        if self.defer_reduce:
            experts_out = tensor_model_parallel_all_reduce(experts_out)
        return self.unpooler(experts_out)[0]  # type: ignore[no-any-return]  # vLLM's

    def _pick_ends(
        self, hidden_states: torch.Tensor, experts: AklrMuseSparkAiterExperts
    ) -> tuple[Choice | None, Choice | None]:
        """The kernels of the MoE's start and end for a step of this size, None where vLLM is to run them.

        A step vLLM's decode MoE takes is left to it unless the experts and the end have a kernel: vLLM's
        experts of a row a route are slower than its decode MoE.
        """
        tokens = hidden_states.shape[0]
        if tokens in self._ends:
            return self._ends[tokens]
        if torch.cuda.is_current_stream_capturing():  # a kernel not run before is not compiled
            return None, None
        front = choose_kernel(MuseSparkMoEFront, self._front_inputs(hidden_states))
        # The end's inputs and the experts' are not there yet: tensors of their shapes, without the memory
        one, id_ = hidden_states.new_empty(()), hidden_states.new_empty((), dtype=torch.int32)
        weight = hidden_states.new_empty((), dtype=torch.float32)
        width = self.pre_expert_norm.hidden_size
        routes = (tokens, self.top_k)
        tail = None
        if self.defer_reduce:  # else vLLM's runner reduces, after the finalize
            tail = choose_kernel(
                MuseSparkMoETail, self._tail_inputs(one.expand(*routes, width), weight.expand(routes))
            )
        if self.decode_moe is not None and self.decode_moe.kernels(self, tokens) is not None:
            norm = self.pre_expert_norm
            held = (
                one.expand(tokens, width),
                norm.weight,
                id_.expand(routes),
                *self._experts_held(experts),
                norm.variance_epsilon,
                norm.fused_gain_center,
            )
            if tail is None or select(MuseSparkExperts, held, {}) is None:
                front = tail = None
        self._ends[tokens] = (front, tail)
        return front, tail

    def _inputs(self, hidden_states: torch.Tensor, experts: AklrMuseSparkAiterExperts) -> tuple[Any, ...]:
        """The inputs of the operator of the whole MoE."""
        router, before, after = self.moe_router, self.pre_expert_norm, self.post_expert_norm
        return (
            hidden_states,
            self.router.weight,
            router.expert_bias,
            self.pooler.weight,
            before.weight,
            *self._experts_held(experts),
            after.weight,
            self.unpooler.weight,
            router.top_k,
            router.router_score_division_eps,
            router.route_scale,
            before.variance_epsilon,
            before.fused_gain_center,
            after.variance_epsilon,
            after.fused_gain_center,
        )

    def _experts_held(self, experts: AklrMuseSparkAiterExperts) -> tuple[Any, ...]:
        """The mask of this GPU's experts and their weights."""
        routed, quant = self.experts.routed_experts, experts.quant_config
        return routed.expert_map, routed.w13_weight, quant.w1_scale, routed.w2_weight, quant.w2_scale

    def _front_inputs(self, hidden_states: torch.Tensor) -> tuple[Any, ...]:
        router = self.moe_router
        return (
            hidden_states,
            self.router.weight,
            router.expert_bias,
            self.pooler.weight,
            router.top_k,
            router.router_score_division_eps,
            router.route_scale,
        )

    def _tail_inputs(self, routed: torch.Tensor, topk_weights: torch.Tensor) -> tuple[Any, ...]:
        norm = self.post_expert_norm
        return (
            routed,
            topk_weights,
            norm.weight,
            self.unpooler.weight,
            norm.variance_epsilon,
            norm.fused_gain_center,
        )

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """As AklrMuseSparkMoE's, and those the GPUs cannot compute together for."""
        config = vllm_config.model_config.hf_text_config
        reasons = super().config_disable_reasons(vllm_config) + tp_disable_reasons(vllm_config)
        if config.routed_scaling_factor != 1.0:
            reasons.append(f"the experts' output is scaled by {config.routed_scaling_factor}")
        return reasons
