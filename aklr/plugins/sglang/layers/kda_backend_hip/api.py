# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.kda_backend_hip.contract import KDA_CHAIN_VERIFY_GATED, KDA_CHAIN_VERIFY_RING
from aklr.plugins.sglang.layers.kda_backend_hip.reference import HEAD_DIM

__all__ = ["kda_chain_verify_gated", "kda_chain_verify_ring"]


@api(KDA_CHAIN_VERIFY_RING)
def kda_chain_verify_ring(
    mixed_qkv,
    conv_weight,
    conv_state,
    cache_indices,
    conv_window,
    window_indices,
    a,
    b,
    a_log,
    dt_bias,
    ssm_state,
    ring_v,
    ring_k,
    ring_g,
    ring_beta,
    scale=128**-0.5,
    lower_bound=None,
    softplus_beta=None,
    softplus_threshold=None,
    output=None,
): ...


@sglang_route(
    "sglang.kernels.ops.attention.linear.kda_verify_gfx950.kda_verify_gfx950",
    versions=("0.5.24.dev809",),
)
def _kda_verify_gfx950(
    mixed_qkv,
    conv_weight,
    conv_state,
    intermediate_conv_window,
    intermediate_state_indices,
    a,
    b,
    A_log,  # noqa: N803 -- sglang's name
    dt_bias,
    ssm_states,
    cache_indices,
    intermediate_states_buffer,
    scale,
    T,  # noqa: N803 -- sglang's name
    num_q_heads,
    num_v_heads,
    head_k_dim,
    head_v_dim,
    lower_bound=None,
    softplus_beta=1.0,
    softplus_threshold=20.0,
    use_qk_l2norm_in_kernel=True,
    cache_ring=False,
    replayssm_rawv=None,
    replayssm_rawk=None,
    replayssm_g=None,
    replayssm_beta=None,
):
    """The ring mode, as kda_chain_verify_gfx950 calls it once sglang's own checks pass: the op on
    the pools' storage (conv_state and the windows as sglang allocates them, [.., 3, dim]); the
    target's [1, seq_len, heads, head_v_dim] output. The per-step snapshot mode, and a call the
    target would refuse, stay on sglang."""
    seq_len, heads = mixed_qkv.shape[0], num_v_heads
    if (
        not cache_ring
        or intermediate_states_buffer is not None
        or not use_qk_l2norm_in_kernel
        or num_q_heads != num_v_heads
        or head_k_dim != head_v_dim
        or a.numel() != seq_len * heads * head_k_dim
        or b.numel() != seq_len * heads
        or A_log.numel() != heads
        or dt_bias.numel() != heads * head_k_dim
    ):
        return FallbackReason.OUT_OF_CONTRACT
    arguments = {
        "mixed_qkv": mixed_qkv,
        "conv_weight": conv_weight,
        "conv_state": conv_state.transpose(-1, -2),
        "cache_indices": cache_indices,
        "conv_window": intermediate_conv_window.transpose(-1, -2),
        "window_indices": intermediate_state_indices,
        "a": a.reshape(seq_len, heads, head_k_dim),
        "b": b.reshape(seq_len, heads),
        "a_log": A_log.reshape(heads),
        "dt_bias": dt_bias.reshape(heads, head_k_dim),
        "ssm_state": ssm_states,
        "ring_v": replayssm_rawv,
        "ring_k": replayssm_rawk,
        "ring_g": replayssm_g,
        "ring_beta": replayssm_beta,
        "scale": scale,
        **(
            {"lower_bound": lower_bound}
            if lower_bound is not None
            else {"softplus_beta": softplus_beta, "softplus_threshold": softplus_threshold}
        ),
    }
    # sglang's projections are often rows of a wider output (the split of its fused in-proj),
    # which the op takes dense: ask it with dense stand-ins before copying them
    strided = [n for n in ("mixed_qkv", "a", "b") if not arguments[n].is_contiguous()]
    if strided:
        reason = kda_chain_verify_ring.fallback_reason(
            **arguments
            | {n: torch.empty_like(arguments[n], memory_format=torch.contiguous_format) for n in strided}
        )
        if reason is not None:
            return reason
        arguments |= {n: arguments[n].contiguous() for n in strided}
    output = kda_chain_verify_ring(**arguments)
    if isinstance(output, FallbackReason):
        return output
    return output.view(1, seq_len, heads, head_v_dim)


@api(KDA_CHAIN_VERIFY_GATED)
def kda_chain_verify_gated(
    projected,
    conv_weight,
    conv_state,
    cache_indices,
    conv_window,
    window_indices,
    f_b_weight,
    a_log,
    dt_bias,
    ssm_state,
    ring_v,
    ring_k,
    ring_g,
    ring_beta,
    norm_weight,
    scale=128**-0.5,
    lower_bound=None,
    eps=1e-5,
    output=None,
): ...


@sglang_route(
    "sglang.srt.models.kimi_k3.KimiK3DeltaAttention.forward_pre_o_proj", versions=("0.5.24.dev809",)
)
def _kda_forward_pre_o_proj(self, *, hidden_states, positions, forward_batch, zero_allocator):
    """A Kimi-K3.1 KDA layer's chain target verify on gfx950, as sglang runs it with --enable-linear-replayssm-spec:
    the fused in-projection forward_qkvbfg_fused takes up to SGLANG_ROCM_K3_FUSE_KDA_INPROJ_MAX_TOKENS rows, then
    kda_chain_verify_gated for the f_b GEMM, kda_chain_verify_gfx950's ring verify and o_norm. Any other batch, or
    one the op would not take, stays on sglang before the in-projection runs."""
    arguments = _verify_arguments(self, hidden_states, forward_batch)
    if isinstance(arguments, FallbackReason):
        return arguments
    rows, n_tokens = hidden_states.shape[0], arguments.pop("n_tokens")
    width = sum(self._qkvgbfa_sizes)
    reason = kda_chain_verify_gated.fallback_reason(
        projected=hidden_states.new_empty((n_tokens, width)), **arguments
    )
    if reason is not None:
        return reason
    projected = self.fused_qkvg_proj.quant_method.apply(self._qkvgbfa_layer, hidden_states, None)
    heads = arguments["a_log"].shape[0]
    output = hidden_states.new_empty((rows, heads, HEAD_DIM))
    result = kda_chain_verify_gated(projected=projected[:n_tokens], **arguments, output=output[:n_tokens])
    if isinstance(result, FallbackReason):
        return result
    if n_tokens < rows:  # MoE's token padding, past the requests' chains: sglang zero-fills it too
        output[n_tokens:].zero_()
    return output.view(rows, heads * HEAD_DIM)


def _verify_arguments(layer, hidden_states, forward_batch):
    """The op's arguments but the in-projection, and n_tokens: the requests' chains (the batch's leading rows); or
    why the batch stays on sglang."""
    from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
    from sglang.srt.layers.attention.linear.utils import select_verify_intermediate_state_indices
    from sglang.srt.layers.cp.interleave import is_interleave_extend
    from sglang.srt.model_executor.forward_context import get_attn_backend

    mode = forward_batch.forward_mode
    sizes = getattr(layer, "_qkvgbfa_sizes", None)
    attn, norm = layer.attn, layer.o_norm
    heads = attn.num_v_heads
    if (
        not mode.is_target_verify()
        or getattr(forward_batch, "logical_forward_mode", mode) != mode
        or getattr(forward_batch, "ragged_verify_layout", None) is not None
        or is_interleave_extend(forward_batch)
        or sizes is None
        or not 0 < hidden_states.shape[0] <= layer._qkvgbfa_bs_limit
        or sizes[:4] != [3 * heads * HEAD_DIM, heads * HEAD_DIM, HEAD_DIM, heads]
        or attn.num_q_heads != heads
        or attn.head_k_dim != HEAD_DIM
        or attn.head_v_dim != HEAD_DIM
        or attn.bias is not None
        or attn.lower_bound is None
        or not isinstance(attn.conv_weights, torch.Tensor)
        or type(norm) is not FusedRMSNormGated
        or norm.activation != "sigmoid"
        or norm.weight is None
    ):
        return FallbackReason.OUT_OF_CONTRACT
    backend = getattr(get_attn_backend(), "linear_attn_backend", None)
    if backend is None or getattr(backend, "_hip_chain_verify_fn", None) is None:
        return FallbackReason.OUT_OF_CONTRACT  # sglang's own verify would not be the gfx950 kernel either
    metadata = backend.forward_metadata
    cache = backend.state_layer_cache(attn.layer_id)
    pool = backend.state_pool
    if (
        metadata.retrieve_next_token is not None
        or metadata.retrieve_next_sibling is not None
        or metadata.retrieve_parent_token is not None
        or getattr(cache, "intermediate_ssm", None) is not None
        or getattr(cache, "replayssm_rawv", None) is None
        or (
            pool is not None
            and pool.replayssm_request_ring
            and getattr(metadata, "replayssm_ring_indices", None) is not None
        )
    ):
        return FallbackReason.OUT_OF_CONTRACT
    n_requests = metadata.query_start_loc.shape[0] - 1
    n_tokens = n_requests * forward_batch.spec_info.draft_token_num
    if n_tokens > hidden_states.shape[0]:
        return FallbackReason.OUT_OF_CONTRACT
    cache_indices = metadata.mamba_cache_indices
    window_indices = select_verify_intermediate_state_indices(
        backend.verify_intermediate_state_indices,
        forward_batch.req_pool_indices,
        lambda: cache_indices[:n_requests] >= 0,
        backend.req_to_token_pool.size,
    )
    return {
        "n_tokens": n_tokens,
        "conv_weight": attn.conv_weights,
        "conv_state": cache.conv[0],
        "cache_indices": cache_indices[:n_requests],
        "conv_window": cache.intermediate_conv_window[0],
        "window_indices": window_indices[:n_requests],
        "f_b_weight": layer._bfa_f_b_w.view(heads, HEAD_DIM, HEAD_DIM),
        "a_log": attn.A_log.reshape(heads),
        "dt_bias": attn.dt_bias.reshape(heads, HEAD_DIM),
        "ssm_state": cache.temporal,
        "ring_v": cache.replayssm_rawv,
        "ring_k": cache.replayssm_rawk,
        "ring_g": cache.replayssm_g,
        "ring_beta": cache.replayssm_beta,
        "norm_weight": norm.weight,
        "scale": attn.head_k_dim**-0.5,
        "lower_bound": attn.lower_bound,
        "eps": norm.eps,
    }
