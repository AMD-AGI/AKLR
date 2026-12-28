# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's KDA attention on AMD GPUs: its step that verifies drafts one launch, with the attention residual
before it where AKLR has a kernel for both, and its recurrences in a step with prefills a launch or a few
each, where AKLR has a kernel.
"""

from typing import Any

import torch
from vllm import envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.model_executor.kernels.linear.scaled_mm.aiter import (
    AiterPreshuffledPerTokenFp8ScaledMMLinearKernel,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.amd.kda_metadata import PREFILL_CONV_BLOCK_M
from vllm.models.kimi_k3.amd.ops.kda_prefill import chunk_kda_prefill
from vllm.models.kimi_k3.amd.ops.third_party.kda import fused_recurrent_kda
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from aklr.core.operator import Operator
from aklr.core.runtime import dispatcher, select
from aklr.plugins.vllm.models.kimi_k3.layers.kda.operator import (
    KimiK3KDACore,
    KimiK3KDAPre,
    KimiK3KDAPrefill,
    KimiK3KDAPreFp8,
    KimiK3KDAVerify,
    KimiK3KDAWindows,
)


class AklrKimiK3DeltaAttention(KimiK3DeltaAttention):  # type: ignore[misc]  # vLLM's class
    """vLLM's KimiK3DeltaAttention, but for a step that verifies drafts alone, windows of one length: AKLR's
    from f_b_proj on where vLLM would run AITER's fused kernel, else its _forward. In a step with prefills
    the convolutions are vLLM's and the recurrences AKLR's. Plain decode steps are vLLM's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        # by the operator's names: the dispatcher may pass the inputs by name. The step's are dropped: vLLM's
        # method reads them again from the same forward context
        def original(
            mixed_qkv: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            output_gate: torch.Tensor,
            core_attn_out: torch.Tensor,
            *step: Any,
            **named: Any,
        ) -> None:
            rows, heads, d = len(g), self.local_num_heads, self.head_dim
            KimiK3DeltaAttention._forward(
                self,
                mixed_qkv,
                g.view(1, rows, heads, d),
                output_gate.view(rows, heads, d),
                beta[None],
                core_attn_out.view(1, rows, heads, d),
            )

        self._verify = dispatcher(KimiK3KDAVerify, fallback=original)

    def run_from_residual(
        self, layer: Any, prefix: torch.Tensor, blocks: torch.Tensor, delta: torch.Tensor | None
    ) -> torch.Tensor | None:
        """o_proj's input from what the decoder layer's attention residual reads, which writes prefix and
        blocks; None where the step is not the operators' or no kernel is picked, before anything is written.
        """
        projection = self.in_proj_qkvgfab
        norms = (layer.self_attention_res_norm, layer.input_layernorm)
        if (
            delta is None
            or envs.VLLM_USE_BREAKABLE_CUDAGRAPH  # as in _run_core
            or envs.VLLM_BATCH_INVARIANT
            or norms[0].variance_epsilon != norms[1].variance_epsilon
            or projection.bias is not None
            or not isinstance(self.f_b_proj.quant_method, UnquantizedLinearMethod)
        ):
            return None
        held = self._held(len(prefix))
        if held is None:
            return None
        residual = (prefix, delta, blocks, norms[0].weight, layer.self_attention_res_proj.weight.squeeze(0))
        scalars = (layer.prev_valid_blocks, layer.is_block_write_layer, norms[0].variance_epsilon)
        rest = (self.f_b_proj.weight, *held, *scalars)
        if isinstance(projection.quant_method, UnquantizedLinearMethod):
            return _run_picked(KimiK3KDAPre, *residual, norms[1].weight, projection.weight, *rest)
        kernel = getattr(projection.quant_method, "fp8_linear", None)
        if isinstance(kernel, AiterPreshuffledPerTokenFp8ScaledMMLinearKernel):
            weights = (projection.weight, projection.weight_scale)
            return _run_picked(KimiK3KDAPreFp8, *residual, norms[1].weight, *weights, *rest)
        return None

    def forward(self, hidden_states: Any, positions: torch.Tensor) -> torch.Tensor:
        # vLLM's, but for the first two lines after the projection
        projected = self.in_proj_qkvgfab(hidden_states)[0]
        if (out := self._run_core(projected)) is not None:
            return self.o_proj(out)[0]  # type: ignore[no-any-return]  # untyped here
        rows, heads, d = len(projected), self.local_num_heads, self.head_dim
        projection = self.local_projection_size
        mixed_qkv, output_gate, f_a, beta = projected[:, : 4 * projection + d + heads].split(
            (3 * projection, projection, d, heads), dim=-1
        )
        core_attn_out = projected.new_empty((1, rows, heads, d))
        self._forward(
            mixed_qkv=mixed_qkv,
            g1=self.f_b_proj(f_a)[0].view(1, rows, heads, d),
            g2=output_gate.view(rows, heads, d),
            beta=beta[None],
            core_attn_out=core_attn_out,
        )
        return self.o_proj(core_attn_out.view(rows, projection))[0]  # type: ignore[no-any-return]  # untyped

    @eager_break_during_capture
    def _forward(
        self,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        if envs.VLLM_BATCH_INVARIANT:
            return KimiK3DeltaAttention._forward(self, mixed_qkv, g1, g2, beta, core_attn_out)
        metadata = get_forward_context().attn_metadata
        step = metadata.get(self.prefix) if isinstance(metadata, dict) else None
        if isinstance(step, GDNAttentionMetadata) and step.num_prefills and self.gate_lower_bound is not None:
            return self._forward_prefills(step, mixed_qkv, g1, g2, beta, core_attn_out)
        held = self._held(len(mixed_qkv))
        if held is None or self._is_aiter_fused(held[0]):
            return KimiK3DeltaAttention._forward(self, mixed_qkv, g1, g2, beta, core_attn_out)
        self._verify(mixed_qkv, g1[0].flatten(1), beta[0], g2.flatten(1), core_attn_out[0].flatten(1), *held)
        return None

    def _forward_prefills(
        self,
        step: GDNAttentionMetadata,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        # vLLM's _forward for a step with prefills, but for the calls of _recur_windows and _recur_prefills
        rows, heads, d = step.num_actual_tokens, self.local_num_heads, self.head_dim
        mixed_qkv, g1, beta = mixed_qkv[:rows], g1[:, :rows], beta[:, :rows]
        conv_state, recurrent = self.kv_cache
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        weight = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
        out = core_attn_out[:, :rows]

        drafts_out = None
        if step.spec_sequence_masks is not None:
            drafts, others = step.spec_token_indx, step.non_spec_token_indx
            drafts_qkv = mixed_qkv.index_select(0, drafts)
            windows = step.spec_state_indices_tensor
            convolved = causal_conv1d_update(
                drafts_qkv,
                conv_state,
                weight,
                self.conv1d.bias,
                activation="silu",
                conv_state_indices=windows[:, 0][: step.num_spec_decodes],
                num_accepted_tokens=step.num_accepted_tokens,
                query_start_loc=step.spec_query_start_loc,
                max_query_len=windows.size(-1),
                validate_data=False,
                out=torch.empty_like(drafts_qkv),
            )
            drafts_out = self._recur_windows(
                step, convolved, g1.index_select(1, drafts), beta.index_select(1, drafts), recurrent
            )
            mixed_qkv = mixed_qkv.index_select(0, others)
            g1, beta = g1.index_select(1, others), beta.index_select(1, others)

        q, k, v = (
            x.reshape(1, len(x), heads, d) for x in self._convolve(step, mixed_qkv, conv_state, weight)
        )
        starts, slots, resumes = (
            step.non_spec_query_start_loc,
            step.non_spec_state_indices_tensor,
            step.has_initial_state,
        )
        others_out = out if drafts_out is None else torch.empty_like(q)
        decoded = 0  # the rows of the plain decodes, which come first; among drafts they count as prefills
        if drafts_out is None and step.num_decodes > 0:
            decoded = step.num_decode_tokens
            fused_recurrent_kda(
                q=q[:, :decoded],
                k=k[:, :decoded],
                v=v[:, :decoded],
                raw_g=g1[:, :decoded],
                raw_beta=beta[:, :decoded],
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                lower_bound=self.gate_lower_bound,
                initial_state=recurrent,
                cu_seqlens=starts[: step.num_decodes + 1],
                ssm_state_indices=slots[: step.num_decodes],
                out=others_out[:, :decoded],
            )
            starts, slots, resumes = (
                step.prefill_query_start_loc,
                step.prefill_state_indices,
                step.prefill_has_initial_state,
            )
        checkpoint = getattr(step, "checkpoint", None)
        if checkpoint is not None:
            self._checkpoint_exporter.export(
                checkpoint, raw_qkv=mixed_qkv[decoded:], conv_state=conv_state, cu_seqlens=starts
            )
        self._recur_prefills(
            step,
            [x[:, decoded:] for x in (q, k, v, g1, beta)],
            recurrent,
            (slots, resumes, starts),
            others_out[:, decoded:],
            checkpoint,
        )
        if drafts_out is not None:
            out.index_copy_(1, drafts, drafts_out)
            out.index_copy_(1, others, others_out)
        core_attn_out.copy_(self.o_norm(core_attn_out, g2))

    def _convolve(
        self, step: GDNAttentionMetadata, rows: torch.Tensor, state: torch.Tensor, weight: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """The short convolution of the rows that verify no draft: their q, k and v."""
        size = self.local_projection_size
        if self._fused_qkv_conv_fn is not None:
            return self._fused_qkv_conv_fn(  # type: ignore[no-any-return]  # vLLM's
                rows.transpose(0, 1),
                weight,
                None,
                state,
                step.non_spec_query_start_loc,
                size,
                size,
                cache_indices=step.non_spec_state_indices_tensor,
                has_initial_state=step.has_initial_state,
                activation="silu",
                block_m=PREFILL_CONV_BLOCK_M,
                metadata=step,
                preserve_input_dtype=True,
            )
        parts = zip(rows.split(size, dim=-1), weight.split(size), state.split(size, dim=-2), strict=True)
        return tuple(
            causal_conv1d_fn(
                part.transpose(0, 1),
                taps,
                None,
                activation="silu",
                conv_states=held,
                has_initial_state=step.has_initial_state,
                cache_indices=step.non_spec_state_indices_tensor,
                query_start_loc=step.non_spec_query_start_loc,
                metadata=step,
            ).transpose(0, 1)
            for part, taps, held in parts
        )

    def _recur_windows(
        self,
        step: GDNAttentionMetadata,
        convolved: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        recurrent: torch.Tensor,
    ) -> torch.Tensor:
        """The recurrence over the drafts to verify: its output, as vLLM's fused_recurrent_kda returns it."""
        rows, requests, length = len(convolved), step.num_spec_decodes, step.uniform_spec_sequence_length
        # token padding can make the rows more than the windows
        if length is not None and rows != requests * length:
            length = None
        windows, accepted = step.spec_state_indices_tensor, step.num_accepted_tokens
        if length is not None:
            call = (
                convolved,
                g[0].flatten(1),
                beta[0],
                recurrent.flatten(1, 2),
                self.A_log,
                self.dt_bias,
                windows[:requests, :length].reshape(-1),
                accepted[:requests],
                self.gate_lower_bound,
            )
            # select, not a dispatcher: vLLM's fused_recurrent_kda, which runs else, takes other arguments
            choice = select(KimiK3KDAWindows, call, {})
            if choice is not None:
                return choice.run(*call).view(g.shape)  # type: ignore[no-any-return]  # Any
        q, k, v = (x.view(g.shape) for x in convolved.split(self.local_projection_size, dim=-1))
        return fused_recurrent_kda(  # type: ignore[no-any-return]  # vLLM's
            q=q,
            k=k,
            v=v,
            raw_g=g,
            raw_beta=beta,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=self.gate_lower_bound,
            initial_state=recurrent,
            cu_seqlens=step.spec_query_start_loc[: requests + 1],
            ssm_state_indices=windows,
            num_accepted_tokens=accepted,
            uniform_sequence_length=length,
        )[0]

    def _recur_prefills(
        self,
        step: GDNAttentionMetadata,
        parts: list[torch.Tensor],
        recurrent: torch.Tensor,
        requests: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        out: torch.Tensor,
        checkpoint: Any,
    ) -> None:
        """The recurrence over the prompts, into out. parts are q, k, v, the raw gate and the raw beta;
        requests are each one's slot, whether it has a state there, and where its tokens start.
        """
        q, k, v, g, beta = parts
        slots, resumes, starts = requests
        kept = (
            (None, None) if checkpoint is None else (checkpoint.checkpoint_offsets, checkpoint.state_indices)
        )
        call = (
            *(x[0] for x in parts),
            recurrent.flatten(1, 2),
            self.A_log,
            self.dt_bias,
            slots,
            resumes,
            starts,
            self.gate_lower_bound,
            out[0],
            *kept,
        )
        # select, not a dispatcher: vLLM's chunk_kda_prefill, which runs else, takes other arguments
        choice = select(KimiK3KDAPrefill, call, {})
        if choice is not None:
            choice.run(*call)
            return
        chunk_kda_prefill(
            q=q,
            k=k,
            v=v,
            raw_g=g,
            raw_beta=beta,
            A_log=self.A_log,
            g_bias=self.dt_bias,
            lower_bound=self.gate_lower_bound,
            state_cache=recurrent,
            state_indices=slots,
            has_initial_state=resumes,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=starts,
            chunk_indices=step.chunk_indices,
            chunk_offsets=step.chunk_offsets,
            backend="fused" if checkpoint is not None else self.kda_prefill_backend,
            out=out,
            checkpoint_state=None if checkpoint is None else recurrent,
            checkpoint_offsets=kept[0],
            checkpoint_state_indices=kept[1],
        )

    def _run_core(self, projected: torch.Tensor) -> torch.Tensor | None:
        """o_proj's input; None where the step is not the operator's or no kernel is picked. A breakable graph
        chooses again at each replay, which only _forward does.
        """
        if envs.VLLM_USE_BREAKABLE_CUDAGRAPH or envs.VLLM_BATCH_INVARIANT:
            return None
        if not isinstance(self.f_b_proj.quant_method, UnquantizedLinearMethod):
            return None
        held = self._held(len(projected))
        if held is None or not self._is_aiter_fused(held[0]):
            return None
        return _run_picked(KimiK3KDACore, projected, self.f_b_proj.weight, *held)

    def _is_aiter_fused(self, states: torch.Tensor) -> bool:
        """Whether vLLM's _forward runs AITER's fused kernel in a step that verifies drafts alone. states are
        _held's: vLLM binds the layer's cache after it has measured its memory in a step without metadata.
        """
        pitch = states.stride(0) // 2  # in float32, the recurrent states' dtype
        return bool(
            self.use_aiter_decode and (self.aiter_supports_strided_state or pitch % states.shape[-1] == 0)
        )

    def _held(self, rows: int) -> tuple[Any, ...] | None:
        """The operators' inputs from states on; None for a step that does not verify drafts alone, windows of
        one length, rows tokens in all, or a layer other than they state.
        """
        metadata = get_forward_context().attn_metadata
        step = metadata.get(self.prefix) if isinstance(metadata, dict) else None
        if not (
            isinstance(step, GDNAttentionMetadata)
            and step.spec_sequence_masks is not None
            and step.num_prefills == step.num_decodes == 0
            and step.uniform_spec_sequence_length is not None
            and rows == step.num_actual_tokens == step.num_spec_decodes * step.uniform_spec_sequence_length
            and self.gate_lower_bound is not None
            and self.conv1d.bias is None
        ):
            return None
        states = _pooled(*self.kv_cache)
        indices = step.spec_state_indices_tensor[: step.num_spec_decodes, : step.uniform_spec_sequence_length]
        accepted = step.num_accepted_tokens[: step.num_spec_decodes]
        if states is None or not indices.is_contiguous():
            return None
        weight = self.conv1d.weight
        return (
            states,
            weight.view(weight.size(0), weight.size(2)),
            self.A_log,
            self.dt_bias,
            self.o_norm.weight,
            indices.view(-1),
            accepted,
            self.gate_lower_bound,
            self.o_norm.eps,
        )


def _run_picked(operator: type[Operator], *call: Any) -> torch.Tensor | None:
    """What the kernel picked for the call returns; None where none is, and the caller runs vLLM's."""
    # select, not a dispatcher: compiled code would take the None of a dispatcher's fallback for a tensor
    choice = select(operator, call, {})
    return None if choice is None else choice.run(*call)


def _pooled(conv_state: torch.Tensor, recurrent: torch.Tensor) -> torch.Tensor | None:
    """vLLM's two views of the layer's states as one of their pool: a slot's convolution inputs, a row a
    token, then its recurrent states. None where they do not lie so.
    """
    if is_conv_state_dim_first() or conv_state.dtype != torch.bfloat16 or recurrent.dtype != torch.float32:
        return None
    (slots, inputs, channels), (heads, d) = conv_state.shape, recurrent.shape[1:3]
    pitch = conv_state.stride(0)
    if (
        conv_state.stride()[1:] != (channels, 1)
        or recurrent.stride() != (pitch / 2, d * d, d, 1)
        or recurrent.data_ptr() - conv_state.data_ptr() != inputs * channels * conv_state.itemsize
    ):
        return None
    rows = inputs * channels // d + 2 * heads * d
    return conv_state.as_strided((slots, rows, d), (pitch, d, 1), conv_state.storage_offset())
