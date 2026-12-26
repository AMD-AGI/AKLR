# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's KDA attention on AMD GPUs, its step that verifies drafts one launch where AKLR has a kernel."""

from typing import Any

import torch
from vllm import envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.kimi_k3.layers.kda.operator import KimiK3KDACore, KimiK3KDAVerify


class AklrKimiK3DeltaAttention(KimiK3DeltaAttention):  # type: ignore[misc]  # vLLM's class
    """vLLM's KimiK3DeltaAttention, but for a step that verifies drafts alone, windows of one length: AKLR's
    from f_b_proj on where vLLM would run AITER's fused kernel, else its _forward. Prefill, mixed and plain
    decode steps are vLLM's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._core = dispatcher(KimiK3KDACore, fallback=lambda *inputs: None)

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
        held = None if self._is_aiter_fused() else self._held(len(mixed_qkv))
        if held is None:
            return KimiK3DeltaAttention._forward(self, mixed_qkv, g1, g2, beta, core_attn_out)
        self._verify(mixed_qkv, g1[0].flatten(1), beta[0], g2.flatten(1), core_attn_out[0].flatten(1), *held)
        return None

    def _run_core(self, projected: torch.Tensor) -> torch.Tensor | None:
        """o_proj's input; None where the step is not the operator's or no kernel is picked. A breakable graph
        chooses again at each replay, which only _forward does.
        """
        if envs.VLLM_USE_BREAKABLE_CUDAGRAPH or not self._is_aiter_fused():
            return None
        if not isinstance(self.f_b_proj.quant_method, UnquantizedLinearMethod):
            return None
        held = self._held(len(projected))
        return None if held is None else self._core(projected, self.f_b_proj.weight, *held)

    def _is_aiter_fused(self) -> bool:
        """Whether vLLM's _forward runs AITER's fused kernel in a step that verifies drafts alone."""
        recurrent = self.kv_cache[1]
        return bool(
            self.use_aiter_decode
            and (self.aiter_supports_strided_state or recurrent.stride(0) % recurrent.shape[-1] == 0)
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
