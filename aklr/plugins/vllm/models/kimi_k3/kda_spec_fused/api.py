# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_kda_spec_fused, and the vLLM 0.35.0 route that serves KimiK3DeltaAttention._forward's speculative-only
steps with it.

vLLM's _forward reads the step's metadata from its forward context and the layer's caches from ``self.kv_cache``,
then runs the speculative branch as three launches when its AITER spec decode is off (the recurrent states' slots are
apart by a fractional row: ``use_aiter_decode`` false), the convolution, the recurrence and the output's gated norm.
The route takes a step whose every token is a speculative window's (no prefill, no plain decode) of uniform length,
with the convolution state stored positions by channel (vLLM's state-dim-last layout), the layer's two states rows
of one pool (``pooled_states``, as ``kimi_k3_kda_pre`` takes them), no convolution bias and a gate lower bound (the
safe gate, the op's); the op writes the normed output into ``core_attn_out`` and updates both states in place. Any
other step is vLLM's, ``_forward`` as it is.

``_forward`` is one of vLLM's eager breaks inside a breakable CUDA graph capture (``eager_break_during_capture``): it
runs eagerly at the capture and again at each replay. The route keeps that: its served call is wrapped the same way,
and the decision to serve reads only what a replay of the same step size shares (the step's metadata buffers, the
layer's caches)."""

from __future__ import annotations

import functools
import logging

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.kda_spec_fused.contract import KIMI_K3_KDA_SPEC_FUSED
from aklr.plugins.vllm.models.kimi_k3.layer_post.api import pooled_states

__all__ = ["kimi_k3_kda_spec_fused"]

_LOGGER = logging.getLogger(__name__)
_MODULE = "vllm.models.kimi_k3.amd.kda.KimiK3DeltaAttention"
_CALLER = "vllm.models.kimi_k3.amd.kda.KimiK3DeltaAttention.forward"
_VERSIONS = ("0.35.0",)
_SEEN: set[str] = set()


def _once(reason: str) -> None:
    """Log each distinct reason the route hands a step back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.warning("aklr kda_spec_fused route falls back: %s", reason)


@api(KIMI_K3_KDA_SPEC_FUSED)
def kimi_k3_kda_spec_fused(
    mixed_qkv,
    conv_weight,
    states,
    raw_g,
    raw_beta,
    a_log,
    g_bias,
    out_gate,
    norm_weight,
    state_indices,
    num_accepted_tokens,
    *,
    storage="row_major",
    lower_bound=-5.0,
    norm_eps=1e-5,
    out=None,
): ...


def _step_operands(layer, mixed_qkv, g1, g2, beta, core_attn_out):
    """The op's operands for this step of ``layer``, or the reason (a str) the step is vLLM's."""
    from vllm.forward_context import get_forward_context

    metadata = get_forward_context().attn_metadata
    m = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
    if m is None:
        return "no metadata for the layer"
    if m.spec_sequence_masks is None or m.num_prefills or m.num_decodes:
        return "not a speculative-only step"
    n_seqs, window = m.num_spec_decodes, m.uniform_spec_sequence_length
    n = m.num_actual_tokens
    if window is None or n_seqs < 1 or n != n_seqs * window:
        return f"windows not uniform ({n_seqs} sequences, window {window}, {n} tokens)"
    if layer.conv1d.bias is not None:
        return "convolution bias"
    if layer.gate_lower_bound is None:
        return "no gate lower bound (the op is the safe gate's)"
    states = pooled_states(*layer.kv_cache)
    if isinstance(states, str):
        return states
    heads, dim = layer.local_num_heads, layer.head_dim
    slots = m.spec_state_indices_tensor[:n_seqs, :window]
    accepted = m.num_accepted_tokens[:n_seqs]
    if not slots.is_contiguous() or not accepted.is_contiguous():
        return "slot rows or accepted counts not dense"
    weight = layer.conv1d.weight
    return dict(
        mixed_qkv=mixed_qkv[:n],
        conv_weight=weight.view(weight.size(0), weight.size(2)),
        states=states,
        raw_g=g1[0, :n],
        raw_beta=beta[0, :n],
        a_log=layer.A_log,
        g_bias=layer.dt_bias.view(heads, dim),
        out_gate=g2[:n],
        norm_weight=layer.o_norm.weight,
        state_indices=slots.view(-1),
        num_accepted_tokens=accepted,
        storage="strided_rows",
        lower_bound=layer.gate_lower_bound,
        norm_eps=layer.o_norm.eps,
        out=core_attn_out[0, :n],
    )


def _serve(operands):
    """The op on a step's operands: None served, else the dispatcher's reason."""
    served = kimi_k3_kda_spec_fused(**operands)
    return served if isinstance(served, FallbackReason) else None


@functools.cache
def _eager_serve():
    """``_serve`` as vLLM's ``_forward`` is wrapped: an eager break inside a breakable CUDA graph capture."""
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture

    return eager_break_during_capture(_serve)


@vllm_route(_CALLER, f"{_MODULE}._forward", versions=_VERSIONS)
def _forward(self, mixed_qkv, g1, g2, beta, core_attn_out):
    """A speculative-only step through kimi_k3_kda_spec_fused into core_attn_out; any other step, and a step the
    dispatcher declines, is vLLM's _forward."""
    operands = _step_operands(self, mixed_qkv, g1, g2, beta, core_attn_out)
    if isinstance(operands, str):
        _once(operands)
        return original(_forward)(self, mixed_qkv, g1, g2, beta, core_attn_out)
    reason = _eager_serve()(operands)
    if reason is not None:
        _once(f"the dispatcher's verdict: {reason.value}")
        return original(_forward)(self, mixed_qkv, g1, g2, beta, core_attn_out)
    return None
