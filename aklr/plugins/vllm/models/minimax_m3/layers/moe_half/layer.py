# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What follows the attention in a MoE layer of a MiniMax-M3 decode step, on several GPUs."""

from typing import Any

import torch
from aiter import ActivationType
from vllm.config import CUDAGraphMode
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.minimax_m3.amd.glue.aiter_moe import AiterMoe
from vllm.models.minimax_m3.amd.glue.carry import Mxfp8Carry
from vllm.models.minimax_m3.amd.glue.decode import SIDE_STREAM_MAX_ROWS
from vllm.models.minimax_m3.amd.glue.runtime import M3Glue
from vllm.models.minimax_m3.amd.glue.shared import FUSED_SWIGLU, SharedWeights, shared_decode, swiglu_params
from vllm.models.minimax_m3.amd.model import MiniMaxM3MoE
from vllm.v1.worker.ubatching import dbo_enabled

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.minimax_m3.choose import choose_kernel, tp_disable_reasons
from aklr.plugins.vllm.models.minimax_m3.layers.attention_norm.operator import MiniMaxM3AttentionNorm
from aklr.plugins.vllm.models.minimax_m3.layers.moe_front.operator import MiniMaxM3MoEFront
from aklr.plugins.vllm.models.minimax_m3.layers.moe_half.operator import MiniMaxM3MoEHalf
from aklr.plugins.vllm.models.minimax_m3.layers.moe_tail.operator import MiniMaxM3MoETail

GLUE_ROWS = 256  # the most rows vLLM's decode glue and its experts on bf16 rows are for


class AklrMiniMaxM3MoE(MiniMaxM3MoE):  # type: ignore[misc]  # vLLM's class
    """vLLM's MoE of MiniMax-M3, whose output can also be had before the sum over the GPUs."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.experts.moe_config.skip_final_all_reduce = True

    def partial(
        self, hidden_states: torch.Tensor, shared_prequant: QuantizedActivation | None = None
    ) -> torch.Tensor:
        """This GPU's part of forward's output."""
        return super().forward(hidden_states, shared_prequant)  # type: ignore[no-any-return]  # vLLM's

    def forward(
        self, hidden_states: torch.Tensor, shared_prequant: QuantizedActivation | None = None
    ) -> torch.Tensor:
        """vLLM's MiniMaxM3MoE.forward."""
        return tensor_model_parallel_all_reduce(self.partial(hidden_states, shared_prequant))  # type: ignore[no-any-return]  # vLLM's

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config."""
        parallel = vllm_config.parallel_config
        reasons = tp_disable_reasons(vllm_config)
        if parallel.enable_expert_parallel or parallel.enable_eplb:
            reasons.append("expert parallel is on")
        if parallel.use_sequence_parallel_moe:
            reasons.append("the MoE is sequence-parallel")
        return reasons


class AklrMiniMaxM3DecodeMoEHalf:
    """A MoE layer from the attention's output projection to the next layer's input, in a decode step of a
    server vLLM's decode glue supports. Up to 256 rows: the front, the experts and the tail; past them: the
    norm, vLLM's MoE and the tail. The front or the norm is AKLR's or the step is vLLM's; the parts after it
    are AKLR's where they have a kernel, else vLLM's code.
    """

    def __init__(self, layer: Any) -> None:
        self._layer = layer
        self._experts = dispatcher(MiniMaxM3MoEHalf, fallback=self._vllm_experts)

    def run(
        self, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor | Mxfp8Carry, torch.Tensor] | None:
        """What M3Glue.moe_half returns; None where the step is vLLM's, before anything is launched."""
        glue, rows = self._layer._m3_glue, hidden_states.shape[0]
        if glue is None or not self._layer.is_moe_layer or not _is_decode(glue, rows):
            return None
        if rows > GLUE_ROWS:
            return self._past_the_glue(glue, hidden_states, residual)
        return self._within_the_glue(glue, hidden_states, residual)

    def _within_the_glue(
        self, glue: M3Glue, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor | Mxfp8Carry, torch.Tensor] | None:
        layer = self._layer
        moe, norm = layer.block_sparse_moe, layer.post_attention_layernorm
        shared = glue.shared.get(layer.layer_id)  # made at the server's first step
        if shared is None or shared.gu is None or glue._decode_row(hidden_states.shape[0]) is None:
            return None
        inputs = (
            hidden_states.contiguous(),
            residual.contiguous(),
            norm.weight,
            moe.gate.weight,
            moe.e_score_correction_bias,
            norm.variance_epsilon,
            moe.experts.moe_config.experts_per_token,
            moe.routed_scaling_factor,
        )
        front = choose_kernel(MiniMaxM3MoEFront, inputs)
        if front is None:
            return None
        residual, normed, x_q, x_scale, ids, weights, *entries, moe_buf = front.run(*inputs)
        rows = (normed, x_q, x_scale, ids, weights, *entries, moe_buf)
        routed = glue.aiter_moe(layer)
        if _are_the_operators(routed, moe.shared_experts):
            out = self._experts(*rows, *_held(routed, shared), routed.swiglu_limit)
        else:
            out = self._vllm_experts(*rows)
        return self._tail(glue, out, residual)

    def _past_the_glue(
        self, glue: M3Glue, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor | Mxfp8Carry, torch.Tensor] | None:
        layer = self._layer
        norm = layer.post_attention_layernorm
        if not layer.fuse_post_norm_mxfp8 or not isinstance(layer.block_sparse_moe, AklrMiniMaxM3MoE):
            return None
        inputs = (hidden_states.contiguous(), residual.contiguous(), norm.weight, norm.variance_epsilon)
        choice = choose_kernel(MiniMaxM3AttentionNorm, inputs)
        if choice is None:
            return None
        x_q, x_scale, normed, residual = choice.run(*inputs)
        quantized = QuantizedActivation(x_q, x_scale, normed.dtype, x_q.shape, kMxfp8Dynamic)
        out = layer.block_sparse_moe.partial(normed, shared_prequant=quantized)
        return self._tail(glue, out, residual)

    def _tail(
        self, glue: M3Glue, out: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor | Mxfp8Carry, torch.Tensor]:
        """The sum over the GPUs, with the next layer's input norm where that layer takes its output."""
        # a specialized decode in the next layer's place reads the summed rows
        special = getattr(glue.model, "specialized_decode", None) is not None
        norm = None if special else glue._next_norm(self._layer)
        if norm is not None:
            inputs = (out.contiguous(), residual, norm.weight, norm.variance_epsilon)
            choice = choose_kernel(MiniMaxM3MoETail, inputs)
            if choice is not None:
                x_q, x_scale, residual = choice.run(*inputs)
                return Mxfp8Carry(x_q, x_scale, residual, out.shape[0]), residual
        return tensor_model_parallel_all_reduce(out), residual

    def _vllm_experts(
        self,
        normed: torch.Tensor,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        sorted_ids: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        num_valid_ids: torch.Tensor,
        moe_buf: torch.Tensor,
        *held: Any,
    ) -> torch.Tensor:
        """What DecodeGlue.run runs between its launch and its all-reduce."""
        layer = self._layer
        glue, mlp = layer._m3_glue, layer.block_sparse_moe.shared_experts
        shared, rows = glue.shared[layer.layer_id], normed.shape[0]
        entries = (sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf, None, None)
        routed_call = (*glue._decode_row(rows), normed, entries, ids, weights)
        side = glue.decode.stream if glue.decode is not None and rows <= SIDE_STREAM_MAX_ROWS else None
        if side is None:
            shared_out = shared_decode(shared, mlp, x_q, x_scale)
            return glue.aiter_moe(layer).run_sorted(*routed_call) + shared_out  # type: ignore[no-any-return]  # vLLM's
        main = torch.cuda.current_stream()
        fork, join = glue.decode.ev_fork, glue.decode.ev_join
        fork.record(main)
        with torch.cuda.stream(side):
            fork.wait(side)
            shared_out = shared_decode(shared, mlp, x_q, x_scale)
            join.record(side)
        routed = glue.aiter_moe(layer).run_sorted(*routed_call)
        join.wait(main)
        return routed + shared_out  # type: ignore[no-any-return]  # vLLM's


def _is_decode(glue: M3Glue, rows: int) -> bool:
    """Whether the step is of decoding requests alone, alike on every GPU, as M3Glue's own decision goes. A
    piecewise graph is replayed for steps with a prefill too.
    """
    if not is_forward_context_available() or dbo_enabled():
        return False
    context = get_forward_context()
    return (
        context.ubatch_slices is None
        and context.cudagraph_runtime_mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)
        and glue._pure_decode(context, rows)
    )


def _are_the_operators(routed: AiterMoe, mlp: Any) -> bool:
    """Whether both kinds of experts compute the operator's SwiGLU, without padding."""
    return (
        routed.activation == ActivationType.Swiglu
        and not routed.hidden_pad
        and not routed.intermediate_pad
        and swiglu_params(mlp) == (*FUSED_SWIGLU, routed.swiglu_limit)
    )


def _held(routed: AiterMoe, shared: SharedWeights) -> tuple[torch.Tensor, ...]:
    """The experts' weights in the operator's order."""
    e4m3, u8 = torch.float8_e4m3fn, torch.uint8
    return (
        routed.w1,
        routed.w1_scale.view(u8).view(*routed.w1.shape[:2], -1),
        routed.w2,
        routed.w2_scale.view(u8).view(*routed.w2.shape[:2], -1),
        shared.gu.view(e4m3),
        shared.gu_s.view(u8),
        shared.dn.view(e4m3),
        shared.dn_s.view(u8),
    )
